// Command node is a Maelstrom lin-kv node.
//
// Design: every key is an independent linearizable register replicated with
// CASPaxos (single-decree Paxos rounds where the proposer applies a state
// transition function to the latest accepted value). Every client operation,
// including reads, runs a full prepare+accept round against a majority, so
// any node can serve any request and no leader election is needed.
//
// Mutations are tagged with a unique op id. If a mutating accept fails, the
// op may or may not have taken effect, so it is never re-applied: subsequent
// rounds only check whether the register still carries our op id (then the
// op is confirmed) and otherwise the op is abandoned without a reply, leaving
// the client with an indefinite (timeout) outcome.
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
	tPrepare  = "kv_prepare"
	tPrepareR = "kv_prepare_r"
	tAccept   = "kv_accept"
	tAcceptR  = "kv_accept_r"

	roundTimeout    = 250 * time.Millisecond
	failDeadline    = 1500 * time.Millisecond // give up (definite code 11) if nothing mutated yet
	abandonDeadline = 4 * time.Second         // give up silently after a mutating accept was sent
)

type Ballot struct {
	C int64 `json:"c"`
	N int64 `json:"n"`
}

func (a Ballot) less(b Ballot) bool { return a.C < b.C || (a.C == b.C && a.N < b.N) }

// State is a register value. Val is canonical JSON text.
type State struct {
	Exists bool
	Val    string
	OpID   string
}

type register struct {
	promised Ballot
	accBal   Ballot
	st       State
}

type inMsg struct {
	Src  string          `json:"src"`
	Dest string          `json:"dest"`
	Body json.RawMessage `json:"body"`
}

type outMsg struct {
	Src  string      `json:"src"`
	Dest string      `json:"dest"`
	Body interface{} `json:"body"`
}

// Body is the union of client and peer message bodies.
type Body struct {
	Type    string          `json:"type"`
	MsgID   json.RawMessage `json:"msg_id,omitempty"`
	NodeID  string          `json:"node_id,omitempty"`
	NodeIDs []string        `json:"node_ids,omitempty"`
	Key     json.RawMessage `json:"key,omitempty"`
	Value   json.RawMessage `json:"value,omitempty"`
	From    json.RawMessage `json:"from,omitempty"`
	To      json.RawMessage `json:"to,omitempty"`

	// Peer fields.
	K      string `json:"k,omitempty"`
	Rid    int64  `json:"rid,omitempty"`
	Bal    Ballot `json:"bal"`
	AccBal Ballot `json:"acc_bal"`
	OK     bool   `json:"ok,omitempty"`
	Exists bool   `json:"exists,omitempty"`
	Val    string `json:"val,omitempty"`
	OpID   string `json:"opid,omitempty"`
}

type op struct {
	client string
	msgID  json.RawMessage
	kind   string
	key    string
	val    string
	from   string
	to     string
	opid   string
	start  time.Time

	attempts     int
	mutationSent bool

	// Current round.
	rid      int64
	bal      Ballot
	phase    int // 1 = prepare, 2 = accept
	oks      map[string]bool
	best     State
	bestBal  Ballot
	haveBest bool
	newSt    State
	res      map[string]interface{}
}

type Node struct {
	id     string
	ids    []string
	idx    int64
	quorum int

	out    *bufio.Writer
	regs   map[string]*register
	maxC   int64
	rid    int64
	opSeq  int64
	rounds map[int64]*op
	events chan func()
}

func canon(raw json.RawMessage) string {
	if len(raw) == 0 {
		return "null"
	}
	var v interface{}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	if err := d.Decode(&v); err != nil {
		return string(raw)
	}
	b, err := json.Marshal(v)
	if err != nil {
		return string(raw)
	}
	return string(b)
}

func (n *Node) send(dest string, body interface{}) {
	b, err := json.Marshal(outMsg{Src: n.id, Dest: dest, Body: body})
	if err != nil {
		fmt.Fprintln(os.Stderr, "marshal:", err)
		return
	}
	n.out.Write(b)
	n.out.WriteByte('\n')
	n.out.Flush()
}

func (n *Node) later(d time.Duration, fn func()) {
	time.AfterFunc(d, func() { n.events <- fn })
}

func (n *Node) bump(c int64) {
	if c > n.maxC {
		n.maxC = c
	}
}

func (n *Node) reg(k string) *register {
	r := n.regs[k]
	if r == nil {
		r = &register{}
		n.regs[k] = r
	}
	return r
}

func errBody(code int, text string) map[string]interface{} {
	return map[string]interface{}{"type": "error", "code": code, "text": text}
}

func (n *Node) replyClient(o *op, body map[string]interface{}) {
	body["in_reply_to"] = o.msgID
	n.send(o.client, body)
}

// ---- Acceptor ----

func (n *Node) onPrepare(k string, b Ballot) Body {
	r := n.reg(k)
	// b == promised only happens for a duplicated delivery of the same
	// prepare; answering it again is safe and avoids spurious round failures.
	if !b.less(r.promised) {
		r.promised = b
		return Body{Type: tPrepareR, OK: true, AccBal: r.accBal, Exists: r.st.Exists, Val: r.st.Val, OpID: r.st.OpID}
	}
	return Body{Type: tPrepareR, OK: false, Bal: r.promised}
}

func (n *Node) onAccept(k string, b Ballot, st State) Body {
	r := n.reg(k)
	if !b.less(r.promised) {
		r.promised = b
		r.accBal = b
		r.st = st
		return Body{Type: tAcceptR, OK: true}
	}
	return Body{Type: tAcceptR, OK: false, Bal: r.promised}
}

// ---- Proposer ----

func (n *Node) startRound(o *op) {
	elapsed := time.Since(o.start)
	if !o.mutationSent && elapsed > failDeadline {
		n.replyClient(o, errBody(11, "temporarily unavailable"))
		return
	}
	if o.mutationSent && elapsed > abandonDeadline {
		return // outcome unknown; let the client time out
	}
	n.maxC++
	o.bal = Ballot{C: n.maxC, N: n.idx}
	n.rid++
	o.rid = n.rid
	o.phase = 1
	o.oks = map[string]bool{}
	o.haveBest = false
	n.rounds[o.rid] = o

	req := Body{Type: tPrepare, K: o.key, Rid: o.rid, Bal: o.bal}
	for _, p := range n.ids {
		if p != n.id {
			n.send(p, req)
		}
	}
	rid := o.rid
	n.later(roundTimeout, func() {
		if cur, ok := n.rounds[rid]; ok {
			n.fail(cur)
		}
	})
	local := n.onPrepare(o.key, o.bal)
	local.Rid = rid
	n.handlePrepareR(n.id, local)
}

func (n *Node) fail(o *op) {
	delete(n.rounds, o.rid)
	o.attempts++
	maxMs := 5 << uint(min(o.attempts, 5))
	if maxMs > 100 {
		maxMs = 100
	}
	n.later(time.Duration(1+rand.Intn(maxMs))*time.Millisecond, func() { n.startRound(o) })
}

func (n *Node) handlePrepareR(from string, b Body) {
	n.bump(b.Bal.C)
	n.bump(b.AccBal.C)
	o := n.rounds[b.Rid]
	if o == nil || o.phase != 1 {
		return
	}
	if !b.OK {
		n.fail(o)
		return
	}
	if o.oks[from] {
		return
	}
	o.oks[from] = true
	if !o.haveBest || o.bestBal.less(b.AccBal) {
		o.best = State{Exists: b.Exists, Val: b.Val, OpID: b.OpID}
		o.bestBal = b.AccBal
		o.haveBest = true
	}
	if len(o.oks) >= n.quorum {
		n.decide(o)
	}
}

func (n *Node) decide(o *op) {
	st := o.best
	newSt := st
	var res map[string]interface{}
	if o.mutationSent {
		// Never re-apply a mutation that may already have taken effect.
		if !(st.Exists && st.OpID == o.opid) {
			delete(n.rounds, o.rid)
			return
		}
		res = map[string]interface{}{"type": o.kind + "_ok"}
	} else {
		switch o.kind {
		case "read":
			if st.Exists {
				res = map[string]interface{}{"type": "read_ok", "value": json.RawMessage(st.Val)}
			} else {
				res = errBody(20, "key does not exist")
			}
		case "write":
			newSt = State{Exists: true, Val: o.val, OpID: o.opid}
			res = map[string]interface{}{"type": "write_ok"}
			o.mutationSent = true
		case "cas":
			if !st.Exists {
				res = errBody(20, "key does not exist")
			} else if st.Val != o.from {
				res = errBody(22, "precondition failed")
			} else {
				newSt = State{Exists: true, Val: o.to, OpID: o.opid}
				res = map[string]interface{}{"type": "cas_ok"}
				o.mutationSent = true
			}
		}
	}
	o.newSt = newSt
	o.res = res
	o.phase = 2
	o.oks = map[string]bool{}

	req := Body{Type: tAccept, K: o.key, Rid: o.rid, Bal: o.bal, Exists: newSt.Exists, Val: newSt.Val, OpID: newSt.OpID}
	for _, p := range n.ids {
		if p != n.id {
			n.send(p, req)
		}
	}
	local := n.onAccept(o.key, o.bal, newSt)
	local.Rid = o.rid
	n.handleAcceptR(n.id, local)
}

func (n *Node) handleAcceptR(from string, b Body) {
	n.bump(b.Bal.C)
	o := n.rounds[b.Rid]
	if o == nil || o.phase != 2 {
		return
	}
	if !b.OK {
		n.fail(o)
		return
	}
	if o.oks[from] {
		return
	}
	o.oks[from] = true
	if len(o.oks) >= n.quorum {
		delete(n.rounds, o.rid)
		n.replyClient(o, o.res)
	}
}

// ---- Dispatch ----

func (n *Node) handle(line []byte) {
	var m inMsg
	if err := json.Unmarshal(line, &m); err != nil {
		fmt.Fprintln(os.Stderr, "bad message:", err)
		return
	}
	var b Body
	if err := json.Unmarshal(m.Body, &b); err != nil {
		fmt.Fprintln(os.Stderr, "bad body:", err)
		return
	}
	switch b.Type {
	case "init":
		n.id = b.NodeID
		n.ids = b.NodeIDs
		for i, id := range n.ids {
			if id == n.id {
				n.idx = int64(i)
			}
		}
		n.quorum = len(n.ids)/2 + 1
		n.send(m.Src, map[string]interface{}{"type": "init_ok", "in_reply_to": b.MsgID})
	case "read", "write", "cas":
		n.opSeq++
		o := &op{
			client: m.Src,
			msgID:  b.MsgID,
			kind:   b.Type,
			key:    canon(b.Key),
			val:    canon(b.Value),
			from:   canon(b.From),
			to:     canon(b.To),
			opid:   n.id + ":" + strconv.FormatInt(n.opSeq, 10),
			start:  time.Now(),
		}
		n.startRound(o)
	case tPrepare:
		n.bump(b.Bal.C)
		r := n.onPrepare(b.K, b.Bal)
		r.Rid = b.Rid
		n.send(m.Src, r)
	case tAccept:
		n.bump(b.Bal.C)
		r := n.onAccept(b.K, b.Bal, State{Exists: b.Exists, Val: b.Val, OpID: b.OpID})
		r.Rid = b.Rid
		n.send(m.Src, r)
	case tPrepareR:
		n.handlePrepareR(m.Src, b)
	case tAcceptR:
		n.handleAcceptR(m.Src, b)
	}
}

func main() {
	n := &Node{
		out:    bufio.NewWriterSize(os.Stdout, 1<<16),
		regs:   map[string]*register{},
		rounds: map[int64]*op{},
		events: make(chan func(), 4096),
	}
	lines := make(chan []byte, 4096)
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<20), 16<<20)
		for sc.Scan() {
			l := make([]byte, len(sc.Bytes()))
			copy(l, sc.Bytes())
			lines <- l
		}
		close(lines)
	}()
	for {
		select {
		case l, ok := <-lines:
			if !ok {
				return
			}
			if len(bytes.TrimSpace(l)) > 0 {
				n.handle(l)
			}
		case fn := <-n.events:
			fn()
		}
	}
}
