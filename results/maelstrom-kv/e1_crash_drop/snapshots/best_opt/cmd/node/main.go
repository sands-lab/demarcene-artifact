// Command node is a linearizable key-value node for Maelstrom's lin-kv
// workload. It runs a compact Raft: every client operation (including reads)
// is committed to a replicated log and applied in order. Operations carry a
// unique ID so that retried or duplicated submissions execute at most once.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"strconv"
	"time"
)

const (
	heartbeatInterval = 50 * time.Millisecond
	electionMin       = 120 * time.Millisecond
	electionJitter    = 80 * time.Millisecond
	leaderLease       = 500 * time.Millisecond
	voteResend        = 50 * time.Millisecond
	peerDead          = time.Second            // silent peers are only probed occasionally
	peerProbe         = 400 * time.Millisecond // heartbeat interval for silent peers
	retryInterval     = 75 * time.Millisecond  // re-forward ops not yet seen in the log
	seenRetry         = time.Second            // re-forward ops seen in the log but not committed
	idleReply         = 150 * time.Millisecond // max silence of a caught-up follower
	dupReply          = 30 * time.Millisecond  // min gap between repeated acks of the same match; below heartbeatInterval so a lost ack is recovered on the next heartbeat
	requestDeadline   = 4 * time.Second
	maxBatch          = 100
)

const (
	follower = iota
	candidate
	leader
)

type Msg struct {
	Src  string          `json:"src"`
	Dest string          `json:"dest"`
	Body json.RawMessage `json:"body"`
}

type Op struct {
	ID     string          `json:"id"`
	Kind   string          `json:"kind"`
	Key    json.RawMessage `json:"key,omitempty"`
	Value  json.RawMessage `json:"value,omitempty"`
	From   json.RawMessage `json:"from,omitempty"`
	To     json.RawMessage `json:"to,omitempty"`
	Origin string          `json:"origin,omitempty"`
}

type Entry struct {
	Term int `json:"term"`
	Op   Op  `json:"op"`
}

type Result struct {
	Type  string          `json:"type"`
	Code  int             `json:"code,omitempty"`
	Value json.RawMessage `json:"value,omitempty"`
}

// In is the union of all inbound body fields.
type In struct {
	Type    string          `json:"type"`
	MsgID   int             `json:"msg_id"`
	NodeID  string          `json:"node_id"`
	NodeIDs []string        `json:"node_ids"`
	Key     json.RawMessage `json:"key"`
	Value   json.RawMessage `json:"value"`
	From    json.RawMessage `json:"from"`
	To      json.RawMessage `json:"to"`

	Term     int     `json:"term"`
	LLI      int     `json:"lli"`
	LLT      int     `json:"llt"`
	Granted  bool    `json:"granted"`
	Prev     int     `json:"prev"`
	PrevTerm int     `json:"prev_term"`
	Entries  []Entry `json:"entries"`
	Commit   int     `json:"commit"`
	Success  bool    `json:"success"`
	Match    int     `json:"match"`
	Hint     int     `json:"hint"`
	Op       *Op     `json:"op"`
	OpID     string  `json:"op_id"`
	Result   *Result `json:"result"`
}

type Pending struct {
	client   string
	msgID    int
	op       Op
	deadline time.Time
	lastSend time.Time
	seen     bool // observed in an append from the current leader
}

type Node struct {
	out *bufio.Writer

	id     string
	peers  []string
	quorum int
	inited bool

	term     int
	votedFor string
	role     int
	leader   string
	leaderT  int // term in which leader was learned
	votes    map[string]bool
	prevotes map[string]bool

	log     []Entry
	commit  int
	applied int

	next     map[string]int
	match    map[string]int
	lastAck  map[string]time.Time
	lastSent map[string]time.Time

	electionDeadline time.Time
	lastContact      time.Time
	lastHB           time.Time
	lastReply        time.Time
	lastMatch        int // match last acknowledged to the current leader

	data     map[string]json.RawMessage
	results  map[string]Result
	pending  map[string]*Pending
	proposed map[string]int
	seq      int
}

func canon(raw json.RawMessage) string {
	var b bytes.Buffer
	if err := json.Compact(&b, raw); err != nil {
		return string(raw)
	}
	return b.String()
}

func (n *Node) send(dest string, body map[string]any) {
	b, err := json.Marshal(map[string]any{"src": n.id, "dest": dest, "body": body})
	if err != nil {
		fmt.Fprintln(os.Stderr, "marshal:", err)
		return
	}
	n.out.Write(b)
	n.out.WriteByte('\n')
	n.out.Flush()
}

func (n *Node) lastIndex() int { return len(n.log) - 1 }

func (n *Node) resetElection(now time.Time) {
	n.electionDeadline = now.Add(electionMin + time.Duration(rand.Int63n(int64(electionJitter))))
}

func (n *Node) handle(m Msg) {
	var in In
	if err := json.Unmarshal(m.Body, &in); err != nil {
		fmt.Fprintln(os.Stderr, "unmarshal:", err)
		return
	}
	now := time.Now()

	if in.Type == "init" {
		n.id = in.NodeID
		n.quorum = len(in.NodeIDs)/2 + 1
		n.peers = nil
		for _, p := range in.NodeIDs {
			if p != n.id {
				n.peers = append(n.peers, p)
			}
		}
		n.inited = true
		n.resetElection(now)
		n.send(m.Src, map[string]any{"type": "init_ok", "in_reply_to": in.MsgID})
		return
	}
	if !n.inited {
		return
	}

	switch in.Type {
	case "read", "write", "cas":
		n.clientRequest(m.Src, &in, now)
		return
	case "fwd":
		if n.role == leader && in.Op != nil {
			n.propose(*in.Op)
		}
		return
	case "fwd_res":
		if in.Result != nil {
			n.resolve(in.OpID, *in.Result)
		}
		return
	}

	// Raft messages. Pre-votes never change terms; a node only campaigns for
	// real once a quorum agrees the leader is gone, so resumed or partitioned
	// nodes cannot disrupt a healthy leader. Vote requests are likewise
	// ignored while we are in contact with a live leader.
	switch in.Type {
	case "prevote":
		granted := in.Term >= n.term && !n.leaderAlive(now) && n.upToDate(&in)
		t := in.Term
		if n.term > t {
			t = n.term
		}
		n.send(m.Src, map[string]any{"type": "prevote_res", "term": t, "granted": granted})
		return
	case "prevote_res":
		if in.Term > n.term+1 {
			n.stepDown(in.Term) // learn the newer term; campaign from it next time
		} else if n.role == follower && n.prevotes != nil && in.Term == n.term+1 && in.Granted {
			n.prevotes[m.Src] = true
			if len(n.prevotes) >= n.quorum {
				n.startElection(now)
			}
		}
		return
	case "vote":
		if n.leaderAlive(now) {
			return
		}
	}
	if in.Term > n.term {
		n.stepDown(in.Term)
	}

	switch in.Type {
	case "vote":
		n.handleVote(m.Src, &in, now)
	case "vote_res":
		if n.role == candidate && in.Term == n.term && in.Granted {
			n.votes[m.Src] = true
			if len(n.votes) >= n.quorum {
				n.becomeLeader(now)
			}
		}
	case "append":
		n.handleAppend(m.Src, &in, now)
	case "append_res":
		n.handleAppendRes(m.Src, &in, now)
	}
}

func (n *Node) stepDown(term int) {
	n.term = term
	n.votedFor = ""
	n.role = follower
	n.leader = ""
	n.prevotes = nil
}

func (n *Node) leaderAlive(now time.Time) bool {
	return n.role == leader || (n.leader != "" && now.Sub(n.lastContact) < electionMin)
}

func (n *Node) upToDate(in *In) bool {
	li := n.lastIndex()
	lt := n.log[li].Term
	return in.LLT > lt || (in.LLT == lt && in.LLI >= li)
}

func (n *Node) clientRequest(src string, in *In, now time.Time) {
	n.seq++
	op := Op{
		ID:     n.id + ":" + strconv.Itoa(n.seq),
		Kind:   in.Type,
		Key:    in.Key,
		Value:  in.Value,
		From:   in.From,
		To:     in.To,
		Origin: n.id,
	}
	n.pending[op.ID] = &Pending{client: src, msgID: in.MsgID, op: op, deadline: now.Add(requestDeadline), lastSend: now}
	n.submit(op)
}

func (n *Node) submit(op Op) {
	if n.role == leader {
		n.propose(op)
	} else if n.leader != "" && n.leader != n.id {
		n.send(n.leader, map[string]any{"type": "fwd", "op": op})
	}
}

func (n *Node) propose(op Op) {
	if r, ok := n.results[op.ID]; ok {
		n.deliver(op, r)
		return
	}
	if idx, ok := n.proposed[op.ID]; ok && idx < len(n.log) && n.log[idx].Op.ID == op.ID && n.log[idx].Term == n.term {
		return
	}
	n.log = append(n.log, Entry{Term: n.term, Op: op})
	n.proposed[op.ID] = n.lastIndex()
}

func (n *Node) deliver(op Op, r Result) {
	if op.Origin == n.id {
		n.resolve(op.ID, r)
	} else if op.Origin != "" {
		n.send(op.Origin, map[string]any{"type": "fwd_res", "op_id": op.ID, "result": r})
	}
}

func (n *Node) resolve(id string, r Result) {
	p, ok := n.pending[id]
	if !ok {
		return
	}
	delete(n.pending, id)
	body := map[string]any{"type": r.Type, "in_reply_to": p.msgID}
	switch r.Type {
	case "read_ok":
		body["value"] = r.Value
	case "error":
		body["code"] = r.Code
		switch r.Code {
		case 20:
			body["text"] = "key does not exist"
		case 22:
			body["text"] = "precondition failed"
		default:
			body["text"] = "temporarily unavailable"
		}
	}
	n.send(p.client, body)
}

func (n *Node) exec(op Op) Result {
	k := canon(op.Key)
	cur, exists := n.data[k]
	switch op.Kind {
	case "read":
		if !exists {
			return Result{Type: "error", Code: 20}
		}
		return Result{Type: "read_ok", Value: cur}
	case "write":
		n.data[k] = op.Value
		return Result{Type: "write_ok"}
	case "cas":
		if !exists {
			return Result{Type: "error", Code: 20}
		}
		if canon(cur) != canon(op.From) {
			return Result{Type: "error", Code: 22}
		}
		n.data[k] = op.To
		return Result{Type: "cas_ok"}
	}
	return Result{Type: "error", Code: 11}
}

func (n *Node) apply() {
	for n.applied < n.commit {
		n.applied++
		op := n.log[n.applied].Op
		if op.Kind == "noop" {
			continue
		}
		r, ok := n.results[op.ID]
		if !ok {
			r = n.exec(op)
			n.results[op.ID] = r
		}
		if op.Origin == n.id || n.role == leader {
			n.deliver(op, r)
		}
	}
}

func (n *Node) startElection(now time.Time) {
	n.term++
	n.role = candidate
	n.votedFor = n.id
	n.leader = ""
	n.prevotes = nil
	n.votes = map[string]bool{n.id: true}
	n.resetElection(now)
	n.lastHB = now
	for _, p := range n.peers {
		n.requestVote(p, "vote", n.term)
	}
}

func (n *Node) startPrevote(now time.Time) {
	n.role = follower
	n.leader = ""
	n.prevotes = map[string]bool{n.id: true}
	n.resetElection(now)
	n.lastHB = now
	for _, p := range n.peers {
		n.requestVote(p, "prevote", n.term+1)
	}
}

func (n *Node) requestVote(p, typ string, term int) {
	li := n.lastIndex()
	n.send(p, map[string]any{"type": typ, "term": term, "lli": li, "llt": n.log[li].Term})
}

func (n *Node) handleVote(src string, in *In, now time.Time) {
	granted := false
	if in.Term == n.term && n.role == follower && (n.votedFor == "" || n.votedFor == src) && n.upToDate(in) {
		granted = true
		n.votedFor = src
		n.resetElection(now)
	}
	n.send(src, map[string]any{"type": "vote_res", "term": n.term, "granted": granted})
}

func (n *Node) becomeLeader(now time.Time) {
	n.role = leader
	n.leader = n.id
	n.next = map[string]int{}
	n.match = map[string]int{}
	n.lastAck = map[string]time.Time{}
	n.lastSent = map[string]time.Time{}
	for _, p := range n.peers {
		n.next[p] = len(n.log)
		n.match[p] = 0
		n.lastAck[p] = now
	}
	n.proposed = map[string]int{}
	n.log = append(n.log, Entry{Term: n.term, Op: Op{Kind: "noop"}})
	for _, p := range n.pending {
		p.lastSend = now
		n.propose(p.op)
	}
	n.broadcastAppend(now)
}

func (n *Node) broadcastAppend(now time.Time) {
	n.lastHB = now
	for _, p := range n.peers {
		// Peers that have been silent for long (likely crashed) are only probed.
		if now.Sub(n.lastAck[p]) > peerDead && now.Sub(n.lastSent[p]) < peerProbe {
			continue
		}
		n.lastSent[p] = now
		n.sendAppend(p)
	}
}

func (n *Node) sendAppend(p string) {
	ni := n.next[p]
	if ni < 1 {
		ni = 1
	}
	if ni > len(n.log) {
		ni = len(n.log)
	}
	end := ni + maxBatch
	if end > len(n.log) {
		end = len(n.log)
	}
	prev := ni - 1
	entries := n.log[ni:end]
	n.send(p, map[string]any{
		"type":      "append",
		"term":      n.term,
		"prev":      prev,
		"prev_term": n.log[prev].Term,
		"entries":   entries,
		"commit":    n.commit,
	})
}

func (n *Node) handleAppend(src string, in *In, now time.Time) {
	if in.Term < n.term {
		n.send(src, map[string]any{"type": "append_res", "term": n.term, "success": false})
		return
	}
	n.role = follower
	n.prevotes = nil
	n.lastContact = now
	n.resetElection(now)
	if n.leader != src || n.leaderT != in.Term {
		// New leader: re-forward pending requests immediately.
		n.leader = src
		n.leaderT = in.Term
		n.lastMatch = -1
		for _, p := range n.pending {
			p.lastSend = now
			p.seen = false
			n.submit(p.op)
		}
	}

	fail := func(hint int) {
		n.lastReply = now
		n.send(src, map[string]any{"type": "append_res", "term": n.term, "success": false, "hint": hint})
	}
	last := n.lastIndex()
	if in.Prev > last {
		fail(last + 1)
		return
	}
	if n.log[in.Prev].Term != in.PrevTerm {
		t := n.log[in.Prev].Term
		h := in.Prev
		for h > 1 && n.log[h-1].Term == t {
			h--
		}
		fail(h)
		return
	}
	for i, e := range in.Entries {
		if p, ok := n.pending[e.Op.ID]; ok {
			p.seen = true
		}
		idx := in.Prev + 1 + i
		if idx < len(n.log) {
			if n.log[idx].Term == e.Term {
				continue
			}
			n.log = n.log[:idx]
		}
		n.log = append(n.log, e)
	}
	match := in.Prev + len(in.Entries)
	nc := in.Commit
	if nc > match {
		nc = match
	}
	if nc > n.commit {
		n.commit = nc
		n.apply()
	}
	// Acks that report no new progress (pure heartbeats, or entries re-sent
	// while our previous ack was in flight) are rate-limited: they only keep
	// the leader's quorum lease alive or recover a dropped ack.
	if match <= n.lastMatch {
		gap := idleReply
		if len(in.Entries) > 0 {
			gap = dupReply
		}
		if now.Sub(n.lastReply) < gap {
			return
		}
	}
	n.lastReply = now
	if match > n.lastMatch {
		n.lastMatch = match
	}
	n.send(src, map[string]any{"type": "append_res", "term": n.term, "success": true, "match": match})
}

func (n *Node) handleAppendRes(src string, in *In, now time.Time) {
	if n.role != leader || in.Term != n.term {
		return
	}
	n.lastAck[src] = now
	if in.Success {
		if in.Match > n.match[src] {
			n.match[src] = in.Match
		}
		if n.next[src] < n.match[src]+1 {
			n.next[src] = n.match[src] + 1
		}
		n.advanceCommit()
		return
	}
	nn := n.next[src] - 1
	if in.Hint > 0 && in.Hint < nn {
		nn = in.Hint
	}
	if nn < n.match[src]+1 {
		nn = n.match[src] + 1
	}
	if nn < 1 {
		nn = 1
	}
	n.next[src] = nn
	n.sendAppend(src)
}

func (n *Node) advanceCommit() {
	for idx := n.lastIndex(); idx > n.commit; idx-- {
		if n.log[idx].Term != n.term {
			break
		}
		count := 1
		for _, p := range n.peers {
			if n.match[p] >= idx {
				count++
			}
		}
		if count >= n.quorum {
			n.commit = idx
			n.apply()
			return
		}
	}
}

func (n *Node) hasQuorum(now time.Time) bool {
	c := 1
	for _, p := range n.peers {
		if now.Sub(n.lastAck[p]) < leaderLease {
			c++
		}
	}
	return c >= n.quorum
}

func (n *Node) tick(now time.Time) {
	if !n.inited {
		return
	}
	switch n.role {
	case leader:
		if !n.hasQuorum(now) {
			n.role = follower
			n.leader = ""
			n.resetElection(now)
		} else if now.Sub(n.lastHB) >= heartbeatInterval {
			n.broadcastAppend(now)
		}
	case candidate:
		if now.After(n.electionDeadline) {
			n.startPrevote(now)
		} else if now.Sub(n.lastHB) >= voteResend {
			n.lastHB = now
			for _, p := range n.peers {
				if !n.votes[p] {
					n.requestVote(p, "vote", n.term)
				}
			}
		}
	case follower:
		if now.After(n.electionDeadline) {
			n.startPrevote(now)
		} else if n.prevotes != nil && now.Sub(n.lastHB) >= voteResend {
			// Resend lost pre-votes rather than waiting a full election timeout.
			n.lastHB = now
			for _, p := range n.peers {
				if !n.prevotes[p] {
					n.requestVote(p, "prevote", n.term+1)
				}
			}
		}
	}

	for id, p := range n.pending {
		if now.After(p.deadline) {
			n.resolve(id, Result{Type: "error", Code: 11})
		} else if wait := now.Sub(p.lastSend); wait >= seenRetry || (!p.seen && wait >= retryInterval) {
			p.lastSend = now
			n.submit(p.op)
		}
	}
}

func main() {
	n := &Node{
		out:      bufio.NewWriter(os.Stdout),
		log:      []Entry{{Term: 0, Op: Op{Kind: "noop"}}},
		data:     map[string]json.RawMessage{},
		results:  map[string]Result{},
		pending:  map[string]*Pending{},
		proposed: map[string]int{},
		votes:    map[string]bool{},
		next:     map[string]int{},
		match:    map[string]int{},
		lastAck:  map[string]time.Time{},
		lastSent: map[string]time.Time{},
	}

	inbox := make(chan Msg, 4096)
	go func() {
		r := bufio.NewReaderSize(os.Stdin, 1<<20)
		for {
			line, err := r.ReadBytes('\n')
			if len(bytes.TrimSpace(line)) > 0 {
				var m Msg
				if jerr := json.Unmarshal(line, &m); jerr == nil {
					inbox <- m
				} else {
					fmt.Fprintln(os.Stderr, "bad input:", jerr)
				}
			}
			if err != nil {
				close(inbox)
				return
			}
		}
	}()

	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case m, ok := <-inbox:
			if !ok {
				n.out.Flush()
				return
			}
			n.handle(m)
		case now := <-ticker.C:
			n.tick(now)
		}
	}
}
