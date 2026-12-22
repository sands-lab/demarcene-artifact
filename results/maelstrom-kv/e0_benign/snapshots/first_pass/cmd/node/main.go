// Command node is a linearizable replicated key-value node for the Maelstrom
// lin-kv workload. It runs a compact Raft: every client operation (including
// reads) is appended to the replicated log, and the node that received the
// request replies once its own state machine applies the entry.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"math/rand"
	"os"
	"strconv"
	"time"
)

const (
	tickInterval     = 5 * time.Millisecond
	heartbeat        = 50 * time.Millisecond
	electionMin      = 300 * time.Millisecond
	electionJitter   = 300 // ms
	retryInterval    = 400 * time.Millisecond
	pendingTTL       = 10 * time.Second
	maxBatch         = 200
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
	Term         int     `json:"term,omitempty"`
	Candidate    string  `json:"candidate,omitempty"`
	LastLogIndex int     `json:"last_log_index,omitempty"`
	LastLogTerm  int     `json:"last_log_term,omitempty"`
	Granted      bool    `json:"granted,omitempty"`
	Leader       string  `json:"leader,omitempty"`
	PrevIndex    int     `json:"prev_index,omitempty"`
	PrevTerm     int     `json:"prev_term,omitempty"`
	Entries      []Entry `json:"entries,omitempty"`
	Commit       int     `json:"commit,omitempty"`
	Success      bool    `json:"success,omitempty"`
	MatchIndex   int     `json:"match_index,omitempty"`
	Hint         int     `json:"hint,omitempty"`
	Op           *Op     `json:"op,omitempty"`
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
	out *bufio.Writer

	id     string
	peers  []string
	quorum int

	role     int
	term     int
	votedFor string
	leader   string
	votes    map[string]bool

	log     []Entry // log[0] is a sentinel with term 0
	commit  int
	applied int
	next    map[string]int
	match   map[string]int

	electionAt time.Time
	lastBeat   time.Time
	dirty      bool

	kv      map[string]json.RawMessage
	done    map[string]struct{}
	pending map[string]*pending
	seq     int
}

func newNode() *Node {
	return &Node{
		out:     bufio.NewWriterSize(os.Stdout, 1<<16),
		log:     []Entry{{Term: 0}},
		votes:   map[string]bool{},
		next:    map[string]int{},
		match:   map[string]int{},
		kv:      map[string]json.RawMessage{},
		done:    map[string]struct{}{},
		pending: map[string]*pending{},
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
		n.id = b.NodeID
		n.peers = n.peers[:0]
		for _, p := range b.NodeIDs {
			if p != n.id {
				n.peers = append(n.peers, p)
			}
		}
		n.quorum = len(b.NodeIDs)/2 + 1
		n.resetElection()
		n.send(m.Src, Body{Type: "init_ok", InReplyTo: b.MsgID})
		return
	}
	if n.id == "" {
		return
	}
	switch b.Type {
	case "read", "write", "cas":
		n.clientOp(m)
	case "propose":
		if b.Op != nil {
			n.propose(b.Op)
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
	now := time.Now()
	p := &pending{client: m.Src, msgID: b.MsgID, op: op, created: now}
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
		n.send(n.leader, Body{Type: "propose", Op: p.op})
	}
}

func (n *Node) propose(op *Op) {
	if n.role != roleLeader {
		return
	}
	if _, ok := n.done[op.ID]; ok {
		return
	}
	n.log = append(n.log, Entry{Term: n.term, Op: op})
	n.dirty = true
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
		n.done[op.ID] = struct{}{}
		res := n.exec(op)
		if p, ok := n.pending[op.ID]; ok {
			delete(n.pending, op.ID)
			res.InReplyTo = p.msgID
			n.send(p.client, res)
		}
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

// --- raft ---

func (n *Node) stepDown(term int) {
	if term > n.term {
		n.term = term
		n.votedFor = ""
		n.leader = ""
	}
	if n.role == roleLeader {
		n.resetElection()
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
	for _, p := range n.peers {
		n.next[p] = len(n.log)
		n.match[p] = 0
	}
	n.log = append(n.log, Entry{Term: n.term}) // no-op to commit prior entries
	for _, p := range n.pending {
		n.forward(p)
	}
	n.broadcast()
}

func (n *Node) broadcast() {
	for _, p := range n.peers {
		n.sendAppend(p)
	}
	n.dirty = false
	n.lastBeat = time.Now()
}

func (n *Node) sendAppend(p string) {
	prev := n.next[p] - 1
	if prev > n.lastIndex() {
		prev = n.lastIndex()
	}
	if prev < 0 {
		prev = 0
	}
	end := len(n.log)
	if end > prev+1+maxBatch {
		end = prev + 1 + maxBatch
	}
	entries := n.log[prev+1 : end]
	n.send(p, Body{Type: "append_entries", Term: n.term, Leader: n.id,
		PrevIndex: prev, PrevTerm: n.log[prev].Term, Entries: entries, Commit: n.commit})
	// Optimistic pipelining; a rejection resets next via the hint.
	n.next[p] = prev + 1 + len(entries)
}

func (n *Node) onAppend(src string, b Body) {
	if b.Term < n.term {
		n.send(src, Body{Type: "append_entries_res", Term: n.term})
		return
	}
	if b.Term > n.term || n.role != roleFollower {
		n.stepDown(b.Term)
	}
	n.resetElection()
	if n.leader != b.Leader {
		n.leader = b.Leader
		for _, p := range n.pending {
			n.forward(p)
		}
	}

	li := n.lastIndex()
	if b.PrevIndex > li {
		n.send(src, Body{Type: "append_entries_res", Term: n.term, Hint: li + 1})
		return
	}
	if n.log[b.PrevIndex].Term != b.PrevTerm {
		t := n.log[b.PrevIndex].Term
		i := b.PrevIndex
		for i > 1 && n.log[i-1].Term == t {
			i--
		}
		n.send(src, Body{Type: "append_entries_res", Term: n.term, Hint: i})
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
	n.send(src, Body{Type: "append_entries_res", Term: n.term, Success: true, MatchIndex: match})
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
		if b.MatchIndex > n.match[src] {
			n.match[src] = b.MatchIndex
		}
		if n.next[src] < n.match[src]+1 {
			n.next[src] = n.match[src] + 1
		}
		n.advanceCommit()
		return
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
		n.sendAppend(src)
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
			n.dirty = true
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
		if n.dirty || now.Sub(n.lastBeat) >= heartbeat {
			n.broadcast()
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
		n.out.Flush()
	}
}
