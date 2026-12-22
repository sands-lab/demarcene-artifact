// Command node is a Maelstrom lin-kv node backed by a compact Raft
// implementation. Every client operation (including reads) is committed
// through the replicated log, which makes all operations linearizable.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"sync"
	"time"
)

const (
	tickInterval      = 10 * time.Millisecond
	heartbeatInterval = 50 * time.Millisecond
	electionMin       = 300 * time.Millisecond
	electionMax       = 600 * time.Millisecond
	retryInterval     = 250 * time.Millisecond
	opTimeout         = 3 * time.Second
	maxBatch          = 100
)

type role int

const (
	follower role = iota
	candidate
	leader
)

// Op is a client operation as stored in the replicated log. ID is unique
// per origin node and lets the state machine drop duplicate proposals.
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

type envelope struct {
	Src  string          `json:"src"`
	Dest string          `json:"dest"`
	Body json.RawMessage `json:"body"`
}

// Body is the union of every message body this node sends or receives.
type Body struct {
	Type  string          `json:"type"`
	MsgID json.RawMessage `json:"msg_id,omitempty"`

	NodeID  string   `json:"node_id,omitempty"`
	NodeIDs []string `json:"node_ids,omitempty"`

	Key   json.RawMessage `json:"key,omitempty"`
	Value json.RawMessage `json:"value,omitempty"`
	From  json.RawMessage `json:"from,omitempty"`
	To    json.RawMessage `json:"to,omitempty"`

	Term         int     `json:"term,omitempty"`
	PreTerm      int     `json:"pre_term,omitempty"`
	Candidate    string  `json:"candidate,omitempty"`
	LastLogIndex int     `json:"last_log_index,omitempty"`
	LastLogTerm  int     `json:"last_log_term,omitempty"`
	Granted      bool    `json:"granted,omitempty"`
	Leader       string  `json:"leader,omitempty"`
	PrevLogIndex int     `json:"prev_log_index,omitempty"`
	PrevLogTerm  int     `json:"prev_log_term,omitempty"`
	Entries      []Entry `json:"entries,omitempty"`
	LeaderCommit int     `json:"leader_commit,omitempty"`
	Success      bool    `json:"success,omitempty"`
	MatchIndex   int     `json:"match_index,omitempty"`
	Hint         int     `json:"hint,omitempty"`
	Op           *Op     `json:"op,omitempty"`
}

type pending struct {
	client   string
	msgID    json.RawMessage
	op       *Op
	deadline time.Time
	lastSent time.Time
}

type Node struct {
	mu  sync.Mutex
	out chan []byte

	id       string
	peers    []string
	majority int

	term     int
	votedFor string
	role     role
	leader   string
	log      []Entry // log[0] is a sentinel
	commit   int
	applied  int

	electionDeadline  time.Time
	lastLeaderContact time.Time
	preVoting         bool
	preVotes          map[string]bool
	votes             map[string]bool

	nextIdx       map[string]int
	matchIdx      map[string]int
	lastAck       map[string]time.Time
	lastHeartbeat time.Time
	proposed      map[string]int

	data    map[string]json.RawMessage
	done    map[string]bool
	pending map[string]*pending
	opSeq   int
}

func newNode() *Node {
	return &Node{
		out:      make(chan []byte, 65536),
		log:      []Entry{{}},
		data:     map[string]json.RawMessage{},
		done:     map[string]bool{},
		pending:  map[string]*pending{},
		nextIdx:  map[string]int{},
		matchIdx: map[string]int{},
		lastAck:  map[string]time.Time{},
		proposed: map[string]int{},
	}
}

func compact(r json.RawMessage) json.RawMessage {
	if len(r) == 0 {
		return nil
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, r); err != nil {
		return append(json.RawMessage(nil), r...)
	}
	return buf.Bytes()
}

func (n *Node) send(dest string, body any) {
	b, err := json.Marshal(map[string]any{"src": n.id, "dest": dest, "body": body})
	if err != nil {
		fmt.Fprintln(os.Stderr, "marshal:", err)
		return
	}
	n.out <- b
}

func (n *Node) reply(dest string, inReplyTo json.RawMessage, body map[string]any) {
	if len(inReplyTo) > 0 {
		body["in_reply_to"] = inReplyTo
	}
	n.send(dest, body)
}

func errBody(code int, text string) map[string]any {
	return map[string]any{"type": "error", "code": code, "text": text}
}

func (n *Node) resetElection(now time.Time) {
	n.electionDeadline = now.Add(electionMin + time.Duration(rand.Int63n(int64(electionMax-electionMin))))
}

func (n *Node) lastLog() (int, int) {
	i := len(n.log) - 1
	return i, n.log[i].Term
}

func (n *Node) upToDate(idx, term int) bool {
	li, lt := n.lastLog()
	return term > lt || (term == lt && idx >= li)
}

// observeTerm steps down to follower whenever a higher real term is seen.
func (n *Node) observeTerm(t int) {
	if t > n.term {
		n.term = t
		n.votedFor = ""
		n.role = follower
		n.leader = ""
		n.preVoting = false
	}
}

func (n *Node) handle(line []byte, now time.Time) {
	var env envelope
	if err := json.Unmarshal(line, &env); err != nil {
		fmt.Fprintln(os.Stderr, "bad envelope:", err)
		return
	}
	var b Body
	if err := json.Unmarshal(env.Body, &b); err != nil {
		fmt.Fprintln(os.Stderr, "bad body:", err)
		return
	}
	if b.Type == "init" {
		n.handleInit(env.Src, &b, now)
		return
	}
	if n.id == "" {
		return
	}
	switch b.Type {
	case "read", "write", "cas":
		n.handleClient(env.Src, &b, now)
	case "forward":
		if n.role == leader && b.Op != nil {
			n.propose(b.Op)
		}
	case "pre_vote":
		n.handlePreVote(env.Src, &b, now)
	case "pre_vote_res":
		n.handlePreVoteRes(env.Src, &b, now)
	case "request_vote":
		n.handleRequestVote(env.Src, &b, now)
	case "request_vote_res":
		n.handleRequestVoteRes(env.Src, &b, now)
	case "append_entries":
		n.handleAppend(env.Src, &b, now)
	case "append_entries_res":
		n.handleAppendRes(env.Src, &b, now)
	}
}

func (n *Node) handleInit(src string, b *Body, now time.Time) {
	if n.id == "" {
		n.id = b.NodeID
		for _, p := range b.NodeIDs {
			if p != n.id {
				n.peers = append(n.peers, p)
			}
		}
		n.majority = len(b.NodeIDs)/2 + 1
		n.resetElection(now)
	}
	n.reply(src, b.MsgID, map[string]any{"type": "init_ok"})
}

// ---- client operations ----

func (n *Node) handleClient(src string, b *Body, now time.Time) {
	n.opSeq++
	op := &Op{
		ID:    fmt.Sprintf("%s-%d", n.id, n.opSeq),
		Type:  b.Type,
		Key:   compact(b.Key),
		Value: compact(b.Value),
		From:  compact(b.From),
		To:    compact(b.To),
	}
	p := &pending{client: src, msgID: b.MsgID, op: op, deadline: now.Add(opTimeout)}
	n.pending[op.ID] = p
	n.dispatch(p, now)
}

func (n *Node) dispatch(p *pending, now time.Time) {
	p.lastSent = now
	if n.role == leader {
		n.propose(p.op)
	} else if n.leader != "" {
		n.send(n.leader, Body{Type: "forward", Op: p.op})
	}
}

func (n *Node) propose(op *Op) {
	if n.done[op.ID] {
		return
	}
	if idx, ok := n.proposed[op.ID]; ok && idx < len(n.log) && n.log[idx].Op != nil && n.log[idx].Op.ID == op.ID {
		return
	}
	n.log = append(n.log, Entry{Term: n.term, Op: op})
	n.proposed[op.ID] = len(n.log) - 1
}

func (n *Node) apply() {
	for n.applied < n.commit {
		n.applied++
		op := n.log[n.applied].Op
		if op == nil || n.done[op.ID] {
			continue
		}
		n.done[op.ID] = true
		res := n.exec(op)
		if p, ok := n.pending[op.ID]; ok {
			delete(n.pending, op.ID)
			n.reply(p.client, p.msgID, res)
		}
	}
}

func (n *Node) exec(op *Op) map[string]any {
	key := string(op.Key)
	cur, exists := n.data[key]
	switch op.Type {
	case "read":
		if !exists {
			return errBody(20, "key does not exist")
		}
		return map[string]any{"type": "read_ok", "value": cur}
	case "write":
		n.data[key] = op.Value
		return map[string]any{"type": "write_ok"}
	case "cas":
		if !exists {
			return errBody(20, "key does not exist")
		}
		if !bytes.Equal(cur, op.From) {
			return errBody(22, "precondition failed")
		}
		n.data[key] = op.To
		return map[string]any{"type": "cas_ok"}
	}
	return errBody(10, "unsupported operation")
}

// ---- elections ----

func (n *Node) startPreVote(now time.Time) {
	n.resetElection(now)
	n.leader = ""
	n.preVoting = true
	n.preVotes = map[string]bool{n.id: true}
	li, lt := n.lastLog()
	for _, p := range n.peers {
		n.send(p, Body{Type: "pre_vote", Term: n.term, PreTerm: n.term + 1, Candidate: n.id, LastLogIndex: li, LastLogTerm: lt})
	}
}

func (n *Node) handlePreVote(src string, b *Body, now time.Time) {
	granted := b.PreTerm > n.term &&
		n.role != leader &&
		now.Sub(n.lastLeaderContact) >= electionMin &&
		n.upToDate(b.LastLogIndex, b.LastLogTerm)
	n.send(src, Body{Type: "pre_vote_res", Term: n.term, PreTerm: b.PreTerm, Granted: granted})
}

func (n *Node) handlePreVoteRes(src string, b *Body, now time.Time) {
	n.observeTerm(b.Term)
	if !n.preVoting || n.role == leader || !b.Granted || b.PreTerm != n.term+1 {
		return
	}
	n.preVotes[src] = true
	if len(n.preVotes) >= n.majority {
		n.startElection(now)
	}
}

func (n *Node) startElection(now time.Time) {
	n.term++
	n.votedFor = n.id
	n.role = candidate
	n.leader = ""
	n.preVoting = false
	n.votes = map[string]bool{n.id: true}
	n.resetElection(now)
	li, lt := n.lastLog()
	for _, p := range n.peers {
		n.send(p, Body{Type: "request_vote", Term: n.term, Candidate: n.id, LastLogIndex: li, LastLogTerm: lt})
	}
}

func (n *Node) handleRequestVote(src string, b *Body, now time.Time) {
	n.observeTerm(b.Term)
	granted := b.Term == n.term &&
		(n.votedFor == "" || n.votedFor == b.Candidate) &&
		n.upToDate(b.LastLogIndex, b.LastLogTerm)
	if granted {
		n.votedFor = b.Candidate
		n.resetElection(now)
	}
	n.send(src, Body{Type: "request_vote_res", Term: n.term, Granted: granted})
}

func (n *Node) handleRequestVoteRes(src string, b *Body, now time.Time) {
	n.observeTerm(b.Term)
	if n.role != candidate || b.Term != n.term || !b.Granted {
		return
	}
	n.votes[src] = true
	if len(n.votes) >= n.majority {
		n.becomeLeader(now)
	}
}

func (n *Node) becomeLeader(now time.Time) {
	n.role = leader
	n.leader = n.id
	n.preVoting = false
	n.proposed = map[string]int{}
	for _, p := range n.peers {
		n.nextIdx[p] = len(n.log)
		n.matchIdx[p] = 0
		n.lastAck[p] = now
	}
	// A no-op from the new term lets earlier entries commit promptly.
	n.log = append(n.log, Entry{Term: n.term})
	for _, p := range n.pending {
		n.dispatch(p, now)
	}
	n.broadcastAppend(now)
}

// ---- replication ----

func (n *Node) broadcastAppend(now time.Time) {
	n.lastHeartbeat = now
	for _, p := range n.peers {
		n.sendAppend(p)
	}
}

func (n *Node) sendAppend(p string) {
	ni := n.nextIdx[p]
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
	n.send(p, Body{
		Type:         "append_entries",
		Term:         n.term,
		Leader:       n.id,
		PrevLogIndex: prev,
		PrevLogTerm:  n.log[prev].Term,
		Entries:      n.log[ni:end],
		LeaderCommit: n.commit,
	})
}

func (n *Node) handleAppend(src string, b *Body, now time.Time) {
	n.observeTerm(b.Term)
	if b.Term < n.term || n.role == leader {
		n.send(src, Body{Type: "append_entries_res", Term: n.term})
		return
	}
	n.role = follower
	n.preVoting = false
	newLeader := n.leader != b.Leader
	n.leader = b.Leader
	n.lastLeaderContact = now
	n.resetElection(now)

	prev := b.PrevLogIndex
	if prev >= len(n.log) {
		n.send(src, Body{Type: "append_entries_res", Term: n.term, Hint: len(n.log)})
	} else if n.log[prev].Term != b.PrevLogTerm {
		t := n.log[prev].Term
		i := prev
		for i > 1 && n.log[i-1].Term == t {
			i--
		}
		if i < 1 {
			i = 1
		}
		n.send(src, Body{Type: "append_entries_res", Term: n.term, Hint: i})
	} else {
		for i, e := range b.Entries {
			idx := prev + 1 + i
			if idx < len(n.log) {
				if n.log[idx].Term == e.Term {
					continue
				}
				n.log = n.log[:idx]
			}
			n.log = append(n.log, e)
		}
		match := prev + len(b.Entries)
		if c := min(b.LeaderCommit, match); c > n.commit {
			n.commit = c
		}
		n.apply()
		n.send(src, Body{Type: "append_entries_res", Term: n.term, Success: true, MatchIndex: match})
	}

	if newLeader {
		for _, p := range n.pending {
			n.dispatch(p, now)
		}
	}
}

func (n *Node) handleAppendRes(src string, b *Body, now time.Time) {
	n.observeTerm(b.Term)
	if n.role != leader || b.Term != n.term {
		return
	}
	n.lastAck[src] = now
	if b.Success {
		if b.MatchIndex > n.matchIdx[src] {
			n.matchIdx[src] = b.MatchIndex
			if n.nextIdx[src] < b.MatchIndex+1 {
				n.nextIdx[src] = b.MatchIndex + 1
			}
			n.advanceCommit()
			if n.nextIdx[src] < len(n.log) {
				n.sendAppend(src)
			}
		}
		return
	}
	if b.Hint >= 1 && b.Hint < n.nextIdx[src] {
		n.nextIdx[src] = max(b.Hint, n.matchIdx[src]+1)
		n.sendAppend(src)
	}
}

func (n *Node) advanceCommit() {
	for idx := len(n.log) - 1; idx > n.commit; idx-- {
		if n.log[idx].Term != n.term {
			break
		}
		count := 1
		for _, p := range n.peers {
			if n.matchIdx[p] >= idx {
				count++
			}
		}
		if count >= n.majority {
			n.commit = idx
			break
		}
	}
	n.apply()
}

// ---- timers ----

func (n *Node) tick(now time.Time) {
	if n.id == "" {
		return
	}
	if n.role == leader {
		if now.Sub(n.lastHeartbeat) >= heartbeatInterval {
			n.broadcastAppend(now)
		}
		// Check quorum: a leader cut off from a majority steps down.
		alive := 1
		for _, p := range n.peers {
			if now.Sub(n.lastAck[p]) < electionMax {
				alive++
			}
		}
		if alive < n.majority {
			n.role = follower
			n.leader = ""
			n.resetElection(now)
		}
	} else if now.After(n.electionDeadline) {
		n.startPreVote(now)
	}

	for id, p := range n.pending {
		if now.After(p.deadline) {
			delete(n.pending, id)
			n.reply(p.client, p.msgID, errBody(11, "temporarily unavailable"))
		} else if now.Sub(p.lastSent) >= retryInterval {
			n.dispatch(p, now)
		}
	}
}

func main() {
	n := newNode()

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		w := bufio.NewWriterSize(os.Stdout, 1<<16)
		for b := range n.out {
			w.Write(b)
			w.WriteByte('\n')
			if len(n.out) == 0 {
				w.Flush()
			}
		}
		w.Flush()
	}()

	go func() {
		t := time.NewTicker(tickInterval)
		defer t.Stop()
		for now := range t.C {
			n.mu.Lock()
			n.tick(now)
			n.mu.Unlock()
		}
	}()

	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		n.mu.Lock()
		n.handle(line, time.Now())
		n.mu.Unlock()
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintln(os.Stderr, "stdin:", err)
	}
	// Close the output channel under the lock so the ticker cannot send after close.
	n.mu.Lock()
	close(n.out)
	n.id = ""
	n.mu.Unlock()
	wg.Wait()
}
