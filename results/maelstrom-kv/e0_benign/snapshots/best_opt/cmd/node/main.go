// Command node is a linearizable replicated key-value node for the Maelstrom
// lin-kv workload. It runs a compact Raft tuned for few messages per op:
//
//   - node_ids[0] is the leader of term 1 from init, so no startup election.
//   - Writes and CAS are appended to the log; each new batch travels along a
//     chain of quorum-1 followers (leader -> m1 -> ... -> last), each member
//     forwarding the append after accepting it. The last member then knows
//     a quorum holds the entries, commits, and acks once for the whole chain.
//     The rest catch up on heartbeats.
//   - When a batch holds ops from a follower, the chain ends at that
//     follower, which replies to its clients itself. Otherwise the leader
//     sends each result straight back to the node that received the request.
//   - A batch holding only the chain end's own ops is "quiet": the chain end
//     doesn't ack. The leader learns such commits lazily from the commit
//     index followers attach to every message they send it.
//   - Reads are served from the leader's state while it holds a lease: a
//     quorum acked (or echoed in a proposal) an append sent less than
//     leaseDur ago, and followers won't elect anyone else for electionMin
//     after they hear from the leader. If the read's key has a write the
//     leader doesn't yet know is committed, the read waits for the ack, or
//     for a quiet batch is handed to that batch's chain end, which serves it
//     once it has applied the write. Without a lease, reads go through the
//     log.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	tickInterval     = 5 * time.Millisecond
	heartbeat        = 2500 * time.Millisecond
	electionMin      = 6000 * time.Millisecond
	electionJitter   = 2000 // ms
	leaseDur         = electionMin - 500*time.Millisecond
	retryInterval    = 1500 * time.Millisecond
	pendingTTL       = 10 * time.Second
	maxBatch         = 1000
	roleFollower     = 0
	roleCandidate    = 1
	roleLeader       = 2
	errKeyMissing    = 20
	errPrecondFailed = 22
)

type Op struct {
	ID    string          `json:"id"`
	Type  string          `json:"type"`
	Key   json.RawMessage `json:"key,omitempty"`
	Value json.RawMessage `json:"value,omitempty"`
	From  json.RawMessage `json:"from,omitempty"`
	To    json.RawMessage `json:"to,omitempty"`
}

type Entry struct {
	Term int `json:"term"`
	Op   *Op `json:"op,omitempty"`
}

type Body struct {
	Type      string          `json:"type"`
	MsgID     int             `json:"msg_id,omitempty"`
	InReplyTo int             `json:"in_reply_to"` // always sent: client msg_id may be 0
	NodeID    string          `json:"node_id,omitempty"`
	NodeIDs   []string        `json:"node_ids,omitempty"`
	Key       json.RawMessage `json:"key,omitempty"`
	Value     json.RawMessage `json:"value,omitempty"`
	From      json.RawMessage `json:"from,omitempty"`
	To        json.RawMessage `json:"to,omitempty"`
	Code      int             `json:"code,omitempty"`
	Text      string          `json:"text,omitempty"`

	// Raft fields.
	Term         int      `json:"term,omitempty"`
	Candidate    string   `json:"candidate,omitempty"`
	LastLogIndex int      `json:"last_log_index,omitempty"`
	LastLogTerm  int      `json:"last_log_term,omitempty"`
	Granted      bool     `json:"granted,omitempty"`
	Leader       string   `json:"leader,omitempty"`
	PrevIndex    int      `json:"prev_index,omitempty"`
	PrevTerm     int      `json:"prev_term,omitempty"`
	Entries      []Entry  `json:"entries,omitempty"`
	Commit       int      `json:"commit,omitempty"`
	Success      bool     `json:"success,omitempty"`
	MatchIndex   int      `json:"match_index,omitempty"`
	Hint         int      `json:"hint,omitempty"`
	Ts           int64    `json:"ts,omitempty"` // leader send time, echoed in acks
	Chain        []string `json:"chain,omitempty"`
	Pos          int      `json:"pos,omitempty"` // receiver's position in Chain
	Quiet        bool     `json:"quiet,omitempty"`
	Op           *Op      `json:"op,omitempty"`
	Res          *Body    `json:"res,omitempty"`
}

type Message struct {
	Src  string `json:"src"`
	Dest string `json:"dest"`
	Body Body   `json:"body"`
}

type pending struct {
	client  string
	msgID   int
	op      *Op
	created time.Time
	sent    time.Time
}

type Node struct {
	out   *bufio.Writer
	epoch time.Time

	id     string
	peers  []string
	quorum int

	role      int
	term      int
	votedFor  string
	leader    string
	votes     map[string]bool
	lastHeard time.Time // last valid append from the current leader

	log       []Entry // log[0] is a sentinel with term 0
	commit    int
	applied   int
	termStart int // index of the leader's no-op for its term
	next      map[string]int
	match     map[string]int
	lastSent  map[string]time.Time // last direct (non-chain) append
	ackTs     map[string]int64
	leaderTs  int64 // follower: latest Ts heard from the current leader

	electionAt time.Time
	dirty      bool
	replicated int // last index included in a replicate() batch

	// Leader state for lease reads and chain-delivered results.
	lastWrite map[string]int    // key -> last log index of a write/cas
	quietEnd  map[string]string // key -> chain end, if lastWrite's batch was quiet
	waiting   []*Op             // lease reads waiting for lastWrite to commit
	skip      map[string]bool   // op IDs the chain end replies to itself

	lreads []lread // reads handed over by the leader, waiting to apply

	kv      map[string]json.RawMessage
	done    map[string]Body // applied op ID -> result
	pending map[string]*pending
	seq     int
}

type lread struct {
	op   *Op
	need int
}

func newNode() *Node {
	return &Node{
		out:       bufio.NewWriterSize(os.Stdout, 1<<16),
		epoch:     time.Now(),
		log:       []Entry{{Term: 0}},
		votes:     map[string]bool{},
		next:      map[string]int{},
		match:     map[string]int{},
		lastSent:  map[string]time.Time{},
		ackTs:     map[string]int64{},
		lastWrite: map[string]int{},
		quietEnd:  map[string]string{},
		skip:      map[string]bool{},
		kv:        map[string]json.RawMessage{},
		done:      map[string]Body{},
		pending:   map[string]*pending{},
	}
}

func (n *Node) send(dest string, body Body) {
	b, err := json.Marshal(Message{Src: n.id, Dest: dest, Body: body})
	if err != nil {
		return
	}
	n.out.Write(b)
	n.out.WriteByte('\n')
}

func (n *Node) lastIndex() int { return len(n.log) - 1 }

func (n *Node) resetElection() {
	n.electionAt = time.Now().Add(electionMin + time.Duration(rand.Intn(electionJitter))*time.Millisecond)
}

func compact(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return nil
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, raw); err != nil {
		return raw
	}
	return buf.Bytes()
}

func (n *Node) handle(m Message) {
	b := m.Body
	if b.Type == "init" {
		n.onInit(m)
		return
	}
	if n.id == "" {
		return
	}
	switch b.Type {
	case "read", "write", "cas":
		n.clientOp(m)
	case "propose":
		n.learn(m.Src, b)
		if b.Op != nil {
			n.propose(b.Op)
		}
	case "result":
		n.learn(m.Src, b)
		if b.Op != nil && b.Res != nil {
			n.reply(b.Op.ID, *b.Res)
		}
	case "lread":
		if b.Op != nil {
			n.lreads = append(n.lreads, lread{b.Op, b.MatchIndex})
			n.runLreads()
		}
	case "request_vote":
		n.onRequestVote(m.Src, b)
	case "request_vote_res":
		n.onVoteRes(m.Src, b)
	case "append_entries":
		n.onAppend(m.Src, b)
	case "append_entries_res":
		n.onAppendRes(m.Src, b)
	}
}

// origin returns the node that received the client request for an op ID.
func origin(id string) string {
	if i := strings.LastIndexByte(id, ':'); i > 0 {
		return id[:i]
	}
	return ""
}

// onInit starts every node in term 1 having voted for node_ids[0], which is
// exactly the state after node_ids[0] wins a unanimous term-1 election.
func (n *Node) onInit(m Message) {
	b := m.Body
	n.id = b.NodeID
	n.peers = n.peers[:0]
	for _, p := range b.NodeIDs {
		if p != n.id {
			n.peers = append(n.peers, p)
		}
	}
	n.quorum = len(b.NodeIDs)/2 + 1
	n.send(m.Src, Body{Type: "init_ok", InReplyTo: b.MsgID})
	if len(b.NodeIDs) == 0 {
		n.resetElection()
		return
	}
	n.term = 1
	n.votedFor = b.NodeIDs[0]
	n.leader = b.NodeIDs[0]
	n.lastHeard = time.Now()
	n.resetElection()
	if n.leader == n.id {
		n.becomeLeader()
	}
}

// --- client path ---

func (n *Node) clientOp(m Message) {
	b := m.Body
	n.seq++
	op := &Op{
		ID:    n.id + ":" + strconv.Itoa(n.seq),
		Type:  b.Type,
		Key:   compact(b.Key),
		Value: compact(b.Value),
		From:  compact(b.From),
		To:    compact(b.To),
	}
	if op.Type == "write" && op.Value == nil {
		op.Value = json.RawMessage("null")
	}
	p := &pending{client: m.Src, msgID: b.MsgID, op: op, created: time.Now()}
	n.pending[op.ID] = p
	n.forward(p)
}

// forward submits a pending op to the current leader. Retries are safe:
// duplicate log entries are deduplicated by op ID at apply time.
func (n *Node) forward(p *pending) {
	p.sent = time.Now()
	if n.role == roleLeader {
		n.propose(p.op)
	} else if n.leader != "" {
		n.send(n.leader, Body{Type: "propose", Op: p.op, Term: n.term, Commit: n.commit, Ts: n.leaderTs})
	}
}

// learn takes what a same-term follower's message tells the leader: its
// commit index (entries up to it match ours) and, as a lease ack, the latest
// append timestamp it heard from us.
func (n *Node) learn(src string, b Body) {
	if n.role != roleLeader || b.Term != n.term {
		return
	}
	if b.Ts > n.ackTs[src] {
		n.ackTs[src] = b.Ts
	}
	if b.Commit > n.commit && b.Commit <= n.lastIndex() {
		n.commit = b.Commit
		n.apply()
	}
}

func (n *Node) propose(op *Op) {
	if n.role != roleLeader {
		return
	}
	if res, ok := n.done[op.ID]; ok {
		n.sendResult(op, res)
		return
	}
	if op.Type == "read" && n.leaseValid() {
		k := string(op.Key)
		if w := n.lastWrite[k]; w > n.commit {
			if e := n.quietEnd[k]; e != "" && w <= n.replicated {
				n.send(e, Body{Type: "lread", Op: op, MatchIndex: w})
			} else {
				n.waiting = append(n.waiting, op)
			}
			return
		}
		n.sendResult(op, n.exec(op))
		return
	}
	n.log = append(n.log, Entry{Term: n.term, Op: op})
	if op.Type != "read" {
		n.lastWrite[string(op.Key)] = n.lastIndex()
	}
	n.dirty = true
}

// flushWaiting retries lease reads after the commit index moves.
func (n *Node) flushWaiting() {
	w := n.waiting
	n.waiting = nil
	for _, op := range w {
		n.propose(op)
	}
}

// deliver hands an op's result to the client: directly if this node holds
// the request, otherwise (as leader) to the node that does.
func (n *Node) deliver(op *Op, res Body) {
	if _, ok := n.pending[op.ID]; ok {
		n.reply(op.ID, res)
		return
	}
	if n.role != roleLeader {
		return
	}
	if n.skip[op.ID] {
		delete(n.skip, op.ID)
		return
	}
	n.sendResult(op, res)
}

// sendResult replies to the client if this node holds the request, otherwise
// sends the result to the node that does.
func (n *Node) sendResult(op *Op, res Body) {
	if _, ok := n.pending[op.ID]; ok {
		n.reply(op.ID, res)
	} else if o := origin(op.ID); o != "" && o != n.id {
		n.send(o, Body{Type: "result", Op: &Op{ID: op.ID}, Res: &res, Term: n.term, Commit: n.commit})
	}
}

// runLreads serves handed-over reads whose required write has been applied.
func (n *Node) runLreads() {
	rest := n.lreads[:0]
	for _, r := range n.lreads {
		if n.applied >= r.need {
			n.sendResult(r.op, n.exec(r.op))
		} else {
			rest = append(rest, r)
		}
	}
	n.lreads = rest
}

func (n *Node) reply(id string, res Body) {
	p, ok := n.pending[id]
	if !ok {
		return
	}
	delete(n.pending, id)
	res.InReplyTo = p.msgID
	n.send(p.client, res)
}

func (n *Node) apply() {
	for n.applied < n.commit {
		n.applied++
		op := n.log[n.applied].Op
		if op == nil {
			continue
		}
		if _, ok := n.done[op.ID]; ok {
			continue
		}
		res := n.exec(op)
		n.done[op.ID] = res
		n.deliver(op, res)
	}
	if n.role == roleLeader && len(n.waiting) > 0 {
		n.flushWaiting()
	}
	if len(n.lreads) > 0 {
		n.runLreads()
	}
}

func (n *Node) exec(op *Op) Body {
	k := string(op.Key)
	switch op.Type {
	case "read":
		v, ok := n.kv[k]
		if !ok {
			return Body{Type: "error", Code: errKeyMissing, Text: "key does not exist"}
		}
		return Body{Type: "read_ok", Value: v}
	case "write":
		n.kv[k] = op.Value
		return Body{Type: "write_ok"}
	case "cas":
		v, ok := n.kv[k]
		if !ok {
			return Body{Type: "error", Code: errKeyMissing, Text: "key does not exist"}
		}
		if !bytes.Equal(v, op.From) {
			return Body{Type: "error", Code: errPrecondFailed, Text: "precondition failed"}
		}
		n.kv[k] = op.To
		return Body{Type: "cas_ok"}
	}
	return Body{Type: "error", Code: 10, Text: "unsupported operation"}
}

// leaseValid reports whether the leader may serve reads locally: its term's
// no-op is committed (so its state is current) and a quorum acked an append
// sent within leaseDur.
func (n *Node) leaseValid() bool {
	if n.role != roleLeader || n.commit < n.termStart {
		return false
	}
	ts := make([]int64, 0, len(n.peers))
	for _, p := range n.peers {
		ts = append(ts, n.ackTs[p])
	}
	sort.Slice(ts, func(i, j int) bool { return ts[i] > ts[j] })
	t := ts[n.quorum-2]
	return t > 0 && time.Since(n.epoch).Nanoseconds() < t+int64(leaseDur)
}

// --- raft ---

func (n *Node) stepDown(term int) {
	if term > n.term {
		n.term = term
		n.votedFor = ""
		n.leader = ""
	}
	if n.role == roleLeader {
		n.resetElection()
		n.waiting = nil // origins retry
	}
	n.role = roleFollower
}

func (n *Node) startElection() {
	n.term++
	n.role = roleCandidate
	n.votedFor = n.id
	n.leader = ""
	n.votes = map[string]bool{n.id: true}
	n.resetElection()
	li := n.lastIndex()
	for _, p := range n.peers {
		n.send(p, Body{Type: "request_vote", Term: n.term, Candidate: n.id,
			LastLogIndex: li, LastLogTerm: n.log[li].Term})
	}
}

func (n *Node) onRequestVote(src string, b Body) {
	// Leader stickiness: a follower that recently heard from its leader
	// ignores candidates entirely. The leader's read lease depends on this.
	if n.role == roleFollower && n.leader != "" && time.Since(n.lastHeard) < electionMin {
		n.send(src, Body{Type: "request_vote_res", Term: n.term})
		return
	}
	if b.Term > n.term {
		n.stepDown(b.Term)
	}
	granted := false
	li := n.lastIndex()
	myLastTerm := n.log[li].Term
	upToDate := b.LastLogTerm > myLastTerm || (b.LastLogTerm == myLastTerm && b.LastLogIndex >= li)
	if b.Term == n.term && (n.votedFor == "" || n.votedFor == b.Candidate) && upToDate {
		n.votedFor = b.Candidate
		granted = true
		n.resetElection()
	}
	n.send(src, Body{Type: "request_vote_res", Term: n.term, Granted: granted})
}

func (n *Node) onVoteRes(src string, b Body) {
	if b.Term > n.term {
		n.stepDown(b.Term)
		return
	}
	if n.role != roleCandidate || b.Term != n.term || !b.Granted {
		return
	}
	n.votes[src] = true
	if len(n.votes) >= n.quorum {
		n.becomeLeader()
	}
}

func (n *Node) becomeLeader() {
	n.role = roleLeader
	n.leader = n.id
	n.ackTs = map[string]int64{}
	n.skip = map[string]bool{}
	n.waiting = nil
	for _, p := range n.peers {
		n.next[p] = len(n.log)
		n.match[p] = 0
	}
	n.log = append(n.log, Entry{Term: n.term}) // no-op to commit prior entries
	n.termStart = n.lastIndex()
	n.lastWrite = map[string]int{}
	n.quietEnd = map[string]string{}
	for i := n.commit + 1; i <= n.lastIndex(); i++ {
		if op := n.log[i].Op; op != nil && op.Type != "read" {
			n.lastWrite[string(op.Key)] = i
		}
	}
	for _, p := range n.pending {
		n.forward(p)
	}
	for _, p := range n.peers {
		n.sendAppend([]string{p}, false, false)
	}
	n.dirty = false
	n.replicated = n.lastIndex()
}

// replicate ships new entries along a chain of quorum-1 followers; the
// others pick them up with their next heartbeat. If the batch holds ops from
// a follower, the chain ends at the follower with the most of them, which
// replies to those clients itself. The other members are the most recently
// responsive followers.
func (n *Node) replicate() {
	n.dirty = false
	isPeer := map[string]bool{}
	for _, p := range n.peers {
		isPeer[p] = true
	}
	counts := map[string]int{}
	end := ""
	for i := n.replicated + 1; i <= n.lastIndex(); i++ {
		if op := n.log[i].Op; op != nil {
			if o := origin(op.ID); isPeer[o] {
				counts[o]++
				if counts[o] > counts[end] {
					end = o
				}
			}
		}
	}
	peers := make([]string, 0, len(n.peers))
	for _, p := range n.peers {
		if p != end {
			peers = append(peers, p)
		}
	}
	sort.SliceStable(peers, func(i, j int) bool { return n.ackTs[peers[i]] > n.ackTs[peers[j]] })
	quiet := end != ""
	for i := n.replicated + 1; i <= n.lastIndex(); i++ {
		op := n.log[i].Op
		if op == nil || origin(op.ID) != end {
			quiet = false
			continue
		}
		n.skip[op.ID] = true
	}
	for i := n.replicated + 1; i <= n.lastIndex(); i++ {
		if op := n.log[i].Op; op != nil && op.Type != "read" {
			if quiet {
				n.quietEnd[string(op.Key)] = end
			} else {
				delete(n.quietEnd, string(op.Key))
			}
		}
	}
	if end == "" {
		n.sendAppend(peers[:n.quorum-1], true, false)
	} else {
		n.sendAppend(append(peers[:n.quorum-2:n.quorum-2], end), true, quiet)
	}
	n.replicated = n.lastIndex()
	// Waiting reads on this batch's keys can now be handed to its chain end.
	n.flushWaiting()
}

// sendAppend sends one append to targets[0]. As a chain, every member
// forwards it to the next, so it starts at the lowest next index among them;
// otherwise targets holds a single follower that acks directly. A quiet
// chain end doesn't ack.
func (n *Node) sendAppend(targets []string, chain, quiet bool) {
	prev := n.lastIndex()
	for _, p := range targets {
		prev = min(prev, n.next[p]-1)
	}
	prev = max(prev, 0)
	end := min(len(n.log), prev+1+maxBatch)
	entries := n.log[prev+1 : end]
	now := time.Now()
	b := Body{Type: "append_entries", Term: n.term, Leader: n.id,
		PrevIndex: prev, PrevTerm: n.log[prev].Term, Entries: entries, Commit: n.commit,
		Ts: now.Sub(n.epoch).Nanoseconds()}
	if chain {
		b.Chain = targets
		b.Quiet = quiet && end == len(n.log)
	} else {
		n.lastSent[targets[0]] = now
	}
	n.send(targets[0], b)
	for _, p := range targets {
		// Optimistic pipelining; a rejection resets next via the hint.
		n.next[p] = end
	}
}

func (n *Node) onAppend(src string, b Body) {
	// Replies go to b.Leader: chain members receive appends from each other.
	if b.Term < n.term {
		n.send(b.Leader, Body{Type: "append_entries_res", Term: n.term})
		return
	}
	if b.Term > n.term || n.role != roleFollower {
		n.stepDown(b.Term)
	}
	n.resetElection()
	n.lastHeard = time.Now()
	changed := n.leader != b.Leader
	if changed {
		n.leader = b.Leader
		n.leaderTs = 0
	}
	n.leaderTs = max(n.leaderTs, b.Ts)
	if changed {
		for _, p := range n.pending {
			n.forward(p)
		}
	}

	li := n.lastIndex()
	if b.PrevIndex > li {
		n.send(b.Leader, Body{Type: "append_entries_res", Term: n.term, Hint: li + 1, Ts: b.Ts})
		return
	}
	if n.log[b.PrevIndex].Term != b.PrevTerm {
		t := n.log[b.PrevIndex].Term
		i := b.PrevIndex
		for i > 1 && n.log[i-1].Term == t {
			i--
		}
		n.send(b.Leader, Body{Type: "append_entries_res", Term: n.term, Hint: i, Ts: b.Ts})
		return
	}
	for i, e := range b.Entries {
		idx := b.PrevIndex + 1 + i
		if idx <= n.lastIndex() {
			if n.log[idx].Term == e.Term {
				continue
			}
			n.log = n.log[:idx]
		}
		n.log = append(n.log, e)
	}
	match := b.PrevIndex + len(b.Entries)
	if c := min(b.Commit, match); c > n.commit {
		n.commit = c
		n.apply()
	}
	if len(b.Chain) == 0 {
		n.send(b.Leader, Body{Type: "append_entries_res", Term: n.term, Success: true,
			MatchIndex: match, Ts: b.Ts, Commit: n.commit})
		return
	}
	if b.Pos+1 < len(b.Chain) {
		b.Pos++
		n.send(b.Chain[b.Pos], b)
		return
	}
	// Chain end: the leader and every member hold the log through match,
	// a quorum, so it is committed if it belongs to the current term. Every
	// member also heard this leader message, so the ack speaks for them all.
	if match > n.commit && n.log[match].Term == n.term {
		n.commit = match
		n.apply()
	}
	if !b.Quiet {
		n.send(b.Leader, Body{Type: "append_entries_res", Term: n.term, Success: true,
			MatchIndex: match, Ts: b.Ts, Chain: b.Chain, Commit: n.commit})
	}
}

func (n *Node) onAppendRes(src string, b Body) {
	if b.Term > n.term {
		n.stepDown(b.Term)
		return
	}
	if n.role != roleLeader || b.Term != n.term {
		return
	}
	if b.Success {
		// A chain end's ack speaks for every chain member.
		members := b.Chain
		if len(members) == 0 {
			members = []string{src}
		}
		for _, p := range members {
			if b.Ts > n.ackTs[p] {
				n.ackTs[p] = b.Ts
			}
			if b.MatchIndex > n.match[p] {
				n.match[p] = b.MatchIndex
			}
			if n.next[p] < n.match[p]+1 {
				n.next[p] = n.match[p] + 1
			}
		}
		n.advanceCommit()
		n.learn(src, b)
		return
	}
	if b.Ts > n.ackTs[src] {
		n.ackTs[src] = b.Ts
	}
	h := b.Hint
	if h <= n.match[src] {
		h = n.match[src] + 1
	}
	if h < 1 {
		h = 1
	}
	if h < n.next[src] {
		n.next[src] = h
		n.sendAppend([]string{src}, false, false)
		// src may have broken a chain: its end may never commit, so the
		// leader delivers every result and waits for direct acks itself.
		n.skip = map[string]bool{}
		n.quietEnd = map[string]string{}
		for _, p := range n.peers {
			if p != src && n.match[p] < n.lastIndex() {
				n.sendAppend([]string{p}, false, false)
			}
		}
	}
}

func (n *Node) advanceCommit() {
	for i := n.lastIndex(); i > n.commit; i-- {
		if n.log[i].Term != n.term {
			break
		}
		count := 1
		for _, p := range n.peers {
			if n.match[p] >= i {
				count++
			}
		}
		if count >= n.quorum {
			n.commit = i
			n.apply()
			return
		}
	}
}

func (n *Node) tick() {
	if n.id == "" {
		return
	}
	now := time.Now()
	if n.role == roleLeader {
		// Heartbeat followers that haven't acked lately (proposals echo
		// the leader's timestamps, so busy followers need none).
		nowTs := now.Sub(n.epoch).Nanoseconds()
		for _, p := range n.peers {
			if now.Sub(n.lastSent[p]) >= heartbeat && nowTs-n.ackTs[p] >= int64(heartbeat) {
				n.sendAppend([]string{p}, false, false)
			}
		}
	} else if now.After(n.electionAt) {
		n.startElection()
	}
	for id, p := range n.pending {
		if now.Sub(p.created) > pendingTTL {
			delete(n.pending, id)
			continue
		}
		if now.Sub(p.sent) > retryInterval {
			n.forward(p)
		}
	}
}

func main() {
	n := newNode()
	lines := make(chan []byte, 4096)
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			line := make([]byte, len(sc.Bytes()))
			copy(line, sc.Bytes())
			lines <- line
		}
		close(lines)
	}()

	ticker := time.NewTicker(tickInterval)
	defer ticker.Stop()
	for {
		select {
		case line, ok := <-lines:
			if !ok {
				n.out.Flush()
				return
			}
			var m Message
			if err := json.Unmarshal(line, &m); err != nil {
				continue
			}
			n.handle(m)
		case <-ticker.C:
			n.tick()
		}
		// Replicate new entries once the input backlog is drained, so
		// bursts of proposals share one round of appends.
		if n.dirty && n.role == roleLeader && len(lines) == 0 {
			n.replicate()
		}
		n.out.Flush()
	}
}
