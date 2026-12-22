// Command node is a Maelstrom lin-kv node.
//
// Design: leader-based CASPaxos over the whole keyspace.
//
//   - Acceptors keep one global promised ballot and, per key, the latest
//     accepted entry versioned by (ballot, seq).
//   - A node becomes leader by running one prepare round for all keys; the
//     leader's state is the highest-versioned entry per key from a quorum, and
//     its first batch writes that whole state back so all of it is chosen.
//   - The leader executes queued client ops in batches; changed keys go out in
//     a single accept and replies are sent once a quorum acks. Only one batch
//     is in flight. Accepts go first to just quorum-1 recently responsive
//     peers and to the rest only if they are slow.
//   - Every mutation also writes a marker entry "#<op id>" holding its result,
//     so a retried op is answered from its marker instead of being re-applied.
//     This makes it safe to re-route any op to a new leader at any time.
//   - Acceptors that recently accepted from the current leader reject other
//     candidates (stickiness). That gives the leader a lease: it serves reads
//     locally, without a round, until leaseFor after its last committed batch.
//     Ops that cannot commit before their deadline (judged from the observed
//     commit time) fail at once unless the lease needs renewing anyway.
//   - Non-leaders forward client ops to the leader they believe in, unless the
//     measured one-way latency to it (from send timestamps on peer messages)
//     makes finishing within the deadline hopeless; then they fail at once
//     and only ping a leader they have not heard from lately.
//   - A node whose prepare timed out (likely a minority) fails leaderless ops
//     immediately for isoFor instead of re-running doomed rounds.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"time"
)

const (
	tFwd   = "kv_fwd"
	tFwdR  = "kv_fwd_r"
	tPrep  = "kv_prep"
	tPrepR = "kv_prep_r"
	tAcc   = "kv_acc"
	tAccR  = "kv_acc_r"
	tPing  = "kv_ping"
	tPong  = "kv_pong"

	prepEvery  = 300 * time.Millisecond  // prepare retransmit interval
	accEvery   = 50 * time.Millisecond   // minimum accept retransmit interval
	roundLimit = 600 * time.Millisecond  // give up on a prepare round
	accLimit   = 1000 * time.Millisecond // give up on an accept round (leader steps down)
	suspectFor = 500 * time.Millisecond  // silence from the leader after a forward before suspecting it
	opDeadline = 30 * time.Millisecond   // reply to unfinished client ops after this
	opDeadMs   = int64(opDeadline / time.Millisecond)
	pingIdle   = 2000 * time.Millisecond // ping a silent leader at most this often
	pingWait   = 1000 * time.Millisecond // suspect the leader if a ping goes unanswered this long
	stickyFor  = 3000 * time.Millisecond // acceptor rejects other candidates this long after an accept
	leaseFor   = 2800 * time.Millisecond // leader read lease after a committed batch (< stickyFor)
	isoFor     = 3000 * time.Millisecond // after a failed prepare, fail leaderless ops at once
	markerTTL  = 30000                   // ms a result marker is retained

	follower  = 0
	candidate = 1
	leader    = 2
)

type Ballot struct {
	C int64 `json:"c"`
	N int64 `json:"n"`
}

func (a Ballot) less(b Ballot) bool { return a.C < b.C || (a.C == b.C && a.N < b.N) }

// Ent is a register value (V is canonical JSON text) or, for "#<op id>" keys,
// a result marker (V is "ok", "20" or "22"; T its creation time in unix ms).
type Ent struct {
	E bool   `json:"e,omitempty"`
	V string `json:"v,omitempty"`
	T int64  `json:"t,omitempty"`
	B Ballot `json:"b"`
	S int64  `json:"s,omitempty"`
}

func (a Ent) older(b Ent) bool {
	if a.B != b.B {
		return a.B.less(b.B)
	}
	return a.S < b.S
}

// Res is a client reply body.
type Res struct {
	Type      string          `json:"type"`
	InReplyTo json.RawMessage `json:"in_reply_to,omitempty"`
	Value     json.RawMessage `json:"value,omitempty"`
	Code      int             `json:"code,omitempty"`
	Text      string          `json:"text,omitempty"`
}

func errRes(code int) *Res {
	switch code {
	case 20:
		return &Res{Type: "error", Code: 20, Text: "key does not exist"}
	case 22:
		return &Res{Type: "error", Code: 22, Text: "precondition failed"}
	case 13:
		return &Res{Type: "error", Code: 13, Text: "outcome unknown"}
	}
	return &Res{Type: "error", Code: 11, Text: "temporarily unavailable"}
}

func markerRes(kind, code string) *Res {
	switch code {
	case "20":
		return errRes(20)
	case "22":
		return errRes(22)
	}
	return &Res{Type: kind + "_ok"}
}

type Op struct {
	ID   string `json:"id"`
	Kind string `json:"kind"`
	Key  string `json:"key"`
	Val  string `json:"val,omitempty"`
	From string `json:"from,omitempty"`
	To   string `json:"to,omitempty"`
	T    int64  `json:"t"` // invocation time, unix ms

	origin string
	client string
	msgID  json.RawMessage
	start  time.Time
	target string
	gen    int
	redirs int
	maybe  bool // may have been applied somewhere
	done   bool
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
	Op    *Op            `json:"op,omitempty"`
	ID    string         `json:"id,omitempty"`
	Res   *Res           `json:"res,omitempty"`
	Pend  bool           `json:"pend,omitempty"`
	Ts    int64          `json:"ts,omitempty"` // send time, unix µs
	Ldr   string         `json:"ldr,omitempty"`
	Bal   Ballot         `json:"bal"`
	Seq   int64          `json:"seq,omitempty"`
	OK    bool           `json:"ok,omitempty"`
	Ents  map[string]Ent `json:"ents,omitempty"`
}

type batch struct {
	bal   Ballot
	seq   int64
	ents  map[string]Ent
	ops   []*Op
	res   []*Res
	acks  map[string]bool
	rej   map[string]bool
	start time.Time
}

type Node struct {
	id     string
	ids    []string
	pref   []string // peers, most recently responsive first
	idx    int64
	quorum int
	out    *bufio.Writer
	events chan func()

	// Acceptor.
	promised  Ballot
	lastAcc   time.Time // last accept from the owner of promised
	acc       map[string]Ent
	lastPrune time.Time

	seen Ballot // highest ballot observed
	lead string // presumed leader

	// Proposer.
	role       int
	bal        Ballot
	packs      map[string]bool
	merged     map[string]Ent
	state      map[string]Ent
	seq        int64
	wb         bool // next batch writes back the whole state
	cur        *batch
	queue      []*Op
	pending    map[string]bool // forwarded op ids queued or in flight here
	leaseUntil time.Time
	rtt        time.Duration
	isolated   time.Time                // likely in a minority until then
	heard      map[string]time.Time     // last message received per sender
	lat        map[string]time.Duration // smoothed one-way latency per peer
	pinged     time.Time                // last ping sent to the leader

	// Origin side.
	mine  map[string]*Op
	opSeq int64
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
	if pb, ok := body.(Body); ok {
		pb.Ts = time.Now().UnixMicro()
		body = pb
	}
	b, err := json.Marshal(outMsg{Src: n.id, Dest: dest, Body: body})
	if err != nil {
		fmt.Fprintln(os.Stderr, "marshal:", err)
		return
	}
	n.out.Write(b)
	n.out.WriteByte('\n')
	n.out.Flush()
}

func (n *Node) broadcast(body Body, skip map[string]bool) {
	for _, p := range n.ids {
		if p != n.id && !skip[p] {
			n.send(p, body)
		}
	}
}

func (n *Node) later(d time.Duration, fn func()) {
	time.AfterFunc(d, func() { n.events <- fn })
}

func (n *Node) observe(b Ballot) {
	if n.seen.less(b) {
		n.seen = b
	}
}

func (n *Node) owner(b Ballot) string {
	if b.C == 0 || b.N < 0 || b.N >= int64(len(n.ids)) {
		return ""
	}
	return n.ids[b.N]
}

// prune drops expired result markers, at most once a second.
func (n *Node) prune() {
	now := time.Now()
	if now.Sub(n.lastPrune) < time.Second {
		return
	}
	n.lastPrune = now
	cut := now.UnixMilli() - markerTTL
	for _, m := range []map[string]Ent{n.acc, n.state} {
		for k, e := range m {
			if e.T > 0 && e.T < cut {
				delete(m, k)
			}
		}
	}
}

// ---- Acceptor ----

func (n *Node) onPrep(src string, bal Ballot) Body {
	n.observe(bal)
	n.prune()
	if bal.less(n.promised) {
		return Body{Type: tPrepR, Bal: n.promised}
	}
	o := n.owner(n.promised)
	if n.promised.less(bal) && o != "" && o != src && time.Since(n.lastAcc) < stickyFor {
		return Body{Type: tPrepR, Bal: bal, Ldr: o}
	}
	if o != src {
		n.lastAcc = time.Time{}
	}
	n.promised = bal
	if src != n.id {
		n.lead = src
		switch {
		case n.role == leader:
			n.stepDown(src)
		case n.role == candidate && n.bal.less(bal):
			n.failPrepare(false)
		}
	}
	return Body{Type: tPrepR, OK: true, Bal: bal, Ents: n.acc}
}

func (n *Node) onAcc(src string, bal Ballot, seq int64, ents map[string]Ent) Body {
	n.observe(bal)
	if bal.less(n.promised) {
		return Body{Type: tAccR, Bal: n.promised}
	}
	n.promised = bal
	n.lastAcc = time.Now()
	for k, e := range ents {
		if cur, ok := n.acc[k]; !ok || cur.older(e) {
			n.acc[k] = e
		}
	}
	n.prune()
	if src != n.id {
		n.lead = src
		if n.bal.less(bal) {
			switch n.role {
			case leader:
				n.stepDown(src)
			case candidate:
				n.failPrepare(false)
			}
		}
	}
	return Body{Type: tAccR, OK: true, Bal: bal, Seq: seq}
}

// ---- Origin side ----

// route dispatches an unfinished op owned by this node.
func (n *Node) route(o *Op) {
	if o.done {
		return
	}
	if time.Since(o.start) > opDeadline {
		n.expire(o)
		return
	}
	if n.role != follower {
		n.enqueue(o)
		return
	}
	if n.lead != "" && n.lead != n.id {
		// A forward needs about three one-way trips (forward, accept round,
		// reply). If that cannot fit in the deadline, fail fast instead,
		// pinging a silent leader now and then to refresh the estimate.
		if l, ok := n.lat[n.lead]; ok && 3*l > opDeadline {
			n.ping(n.lead)
			n.expire(o)
			return
		}
		o.target, o.maybe = n.lead, true
		o.gen++
		n.send(o.target, Body{Type: tFwd, Op: o})
		n.fwdTimer(o, o.gen)
		return
	}
	if time.Now().Before(n.isolated) {
		n.expire(o)
		return
	}
	n.enqueue(o)
	n.startPrepare()
}

// ping refreshes the latency sample of a leader not heard from lately, and
// suspects it if it stays silent.
func (n *Node) ping(p string) {
	now := time.Now()
	if now.Sub(n.heard[p]) < pingIdle || now.Sub(n.pinged) < pingIdle {
		return
	}
	n.pinged = now
	n.send(p, Body{Type: tPing})
	n.later(pingWait, func() {
		if n.lead == p && n.heard[p].Before(now) {
			n.lead = ""
		}
	})
}

// expire gives up on a local op: 11 if it was certainly never applied.
func (n *Node) expire(o *Op) {
	if o.origin != n.id || o.done {
		return
	}
	if o.maybe {
		n.complete(o, errRes(13))
	} else {
		n.complete(o, errRes(11))
	}
}

// fwdTimer suspects the leader if nothing at all was heard from it for a while
// after a forward. Forwards are not retransmitted: suspectFor exceeds the op
// deadline, so the op has expired by then anyway.
func (n *Node) fwdTimer(o *Op, gen int) {
	target := o.target
	n.later(suspectFor, func() {
		if n.lead == target && time.Since(n.heard[target]) >= suspectFor {
			n.lead = ""
		}
		if !o.done && o.gen == gen {
			o.gen++
			n.route(o)
		}
	})
}

func (n *Node) onFwdR(src string, b Body) {
	o := n.mine[b.ID]
	if o == nil || o.done {
		return
	}
	switch {
	case b.Res != nil:
		n.complete(o, b.Res)
	case src != o.target, b.Pend:
	default: // redirect
		if b.Ldr != "" {
			n.lead = b.Ldr
		} else if n.lead == src {
			n.lead = ""
		}
		o.gen++
		o.redirs++
		if o.redirs > 2 {
			g := o.gen
			n.later(25*time.Millisecond, func() {
				if o.gen == g {
					n.route(o)
				}
			})
			return
		}
		n.route(o)
	}
}

// ---- Leader side ----

func (n *Node) onFwd(src string, o *Op) {
	o.origin = src
	if time.Now().UnixMilli()-o.T > opDeadMs {
		return // the origin has already answered the client
	}
	if n.pending[o.ID] {
		n.send(src, Body{Type: tFwdR, ID: o.ID, Pend: true})
		return
	}
	if n.role == follower && ((n.lead != "" && n.lead != n.id) || time.Now().Before(n.isolated)) {
		n.send(src, Body{Type: tFwdR, ID: o.ID, Ldr: n.lead})
		return
	}
	n.pending[o.ID] = true
	n.enqueue(o)
	n.startPrepare()
}

func (n *Node) complete(o *Op, r *Res) {
	if o.origin != n.id {
		delete(n.pending, o.ID)
		n.send(o.origin, Body{Type: tFwdR, ID: o.ID, Res: r})
		return
	}
	if o.done {
		return
	}
	o.done = true
	delete(n.mine, o.ID)
	rr := *r
	rr.InReplyTo = o.msgID
	n.send(o.client, rr)
}

// bounce hands back an op this node will not finish.
func (n *Node) bounce(o *Op) {
	if o.origin == n.id {
		n.route(o)
		return
	}
	delete(n.pending, o.ID)
	n.send(o.origin, Body{Type: tFwdR, ID: o.ID, Ldr: n.lead})
}

// drop abandons a queued op that cannot finish in time. The origin answers
// the client itself.
func (n *Node) drop(o *Op) {
	if o.origin == n.id {
		n.expire(o)
		return
	}
	delete(n.pending, o.ID)
}

// late reports whether o cannot commit before its deadline and is not worth
// a round now (the lease does not need renewing).
func (n *Node) late(o *Op, now time.Time) bool {
	age := now.UnixMilli() - o.T
	if age > opDeadMs {
		return true
	}
	renew := n.wb || n.rtt == 0 || now.Add(n.rtt+50*time.Millisecond).After(n.leaseUntil)
	return !renew && age+int64(n.rtt/time.Millisecond) > opDeadMs
}

func (n *Node) readRes(key string) *Res {
	if e := n.state[key]; e.E {
		return &Res{Type: "read_ok", Value: json.RawMessage(e.V)}
	}
	return errRes(20)
}

func (n *Node) enqueue(o *Op) {
	if o.Kind == "read" && n.role == leader && time.Now().Before(n.leaseUntil) {
		busy := false
		if n.cur != nil {
			_, busy = n.cur.ents[o.Key]
		}
		if !busy { // state[key] is committed: serve under the lease
			n.complete(o, n.readRes(o.Key))
			return
		}
	}
	if n.role == leader && n.late(o, time.Now()) { // fail now, not at the deadline
		n.drop(o)
		return
	}
	n.queue = append(n.queue, o)
	n.kick()
}

func (n *Node) startPrepare() {
	if n.role != follower {
		return
	}
	n.role = candidate
	n.bal = Ballot{C: n.seen.C + 1, N: n.idx}
	n.seen = n.bal
	n.packs = map[string]bool{}
	n.merged = map[string]Ent{}
	bal := n.bal
	r := n.onPrep(n.id, bal)
	if !r.OK { // our own acceptor is sticky to a live leader
		n.lead = r.Ldr
		n.failPrepare(false)
		return
	}
	n.broadcast(Body{Type: tPrep, Bal: bal}, nil)
	n.prepTimer(bal, time.Now())
	n.onPrepR(n.id, r)
}

func (n *Node) prepTimer(bal Ballot, start time.Time) {
	n.later(prepEvery, func() {
		if n.role != candidate || n.bal != bal {
			return
		}
		if time.Since(start) > roundLimit {
			n.failPrepare(true)
			return
		}
		n.broadcast(Body{Type: tPrep, Bal: bal}, n.packs)
		n.prepTimer(bal, start)
	})
}

// failPrepare abandons candidacy. On timeout (likely a minority) local ops
// fail fast; otherwise ops are handed to the presumed leader.
func (n *Node) failPrepare(timeout bool) {
	n.role = follower
	n.merged = nil
	ops := n.queue
	n.queue = nil
	if timeout {
		n.lead = ""
		n.isolated = time.Now().Add(isoFor)
	}
	for _, o := range ops {
		if timeout && o.origin == n.id {
			n.expire(o)
		} else {
			n.bounce(o)
		}
	}
}

func (n *Node) onPrepR(from string, b Body) {
	n.observe(b.Bal)
	if n.role != candidate {
		return
	}
	if !b.OK {
		if b.Ldr != "" {
			if b.Bal == n.bal {
				n.lead = b.Ldr
				n.failPrepare(false)
			}
		} else if n.bal.less(b.Bal) {
			n.lead = n.owner(b.Bal)
			n.failPrepare(false)
		}
		return
	}
	if b.Bal != n.bal || n.packs[from] {
		return
	}
	n.packs[from] = true
	for k, e := range b.Ents {
		if cur, ok := n.merged[k]; !ok || cur.older(e) {
			n.merged[k] = e
		}
	}
	if len(n.packs) < n.quorum {
		return
	}
	n.role = leader
	n.lead = n.id
	n.state, n.merged = n.merged, nil
	n.seq = 0
	n.wb = true
	n.leaseUntil = time.Time{}
	n.kick()
}

// apply executes o against the leader state, recording changes in ents.
func (n *Node) apply(o *Op, ms int64, ents map[string]Ent) *Res {
	if o.Kind == "read" {
		return n.readRes(o.Key)
	}
	mk := "#" + o.ID
	if m, ok := n.state[mk]; ok {
		return markerRes(o.Kind, m.V)
	}
	code := "ok"
	e := n.state[o.Key]
	switch {
	case o.Kind == "write":
		e = Ent{E: true, V: o.Val}
	case !e.E:
		code = "20"
	case e.V != o.From:
		code = "22"
	default:
		e = Ent{E: true, V: o.To}
	}
	if code == "ok" {
		n.state[o.Key] = e
		ents[o.Key] = e
	}
	m := Ent{E: true, V: code, T: ms}
	n.state[mk] = m
	ents[mk] = m
	return markerRes(o.Kind, code)
}

func (n *Node) kick() {
	if n.role != leader || n.cur != nil || (len(n.queue) == 0 && !n.wb) {
		return
	}
	now := time.Now()
	ms := now.UnixMilli()
	b := &batch{bal: n.bal, ents: map[string]Ent{}, acks: map[string]bool{}, rej: map[string]bool{}, start: now}
	ops := n.queue
	n.queue = nil
	for _, o := range ops {
		if o.done {
			continue
		}
		if n.late(o, now) {
			n.drop(o)
			continue
		}
		if o.Kind == "read" && len(b.ents) == 0 && now.Before(n.leaseUntil) {
			n.complete(o, n.readRes(o.Key)) // nothing uncommitted applied yet
			continue
		}
		o.maybe = true
		b.ops = append(b.ops, o)
		b.res = append(b.res, n.apply(o, ms, b.ents))
	}
	if n.wb {
		n.wb = false
		for k, e := range n.state {
			b.ents[k] = e
		}
	} else if len(b.ops) == 0 {
		return
	}
	n.seq++
	b.seq = n.seq
	for k, e := range b.ents {
		e.B, e.S = b.bal, b.seq
		b.ents[k] = e
		n.state[k] = e
	}
	n.cur = b
	n.sendAcc(b, false)
	n.accTimer(b, n.thriftyWait())
	n.onAccR(n.id, n.onAcc(n.id, b.bal, b.seq, b.ents))
}

// sendAcc sends the batch to quorum-1 preferred peers, or to all unacked ones.
func (n *Node) sendAcc(b *batch, all bool) {
	body := Body{Type: tAcc, Bal: b.bal, Seq: b.seq, Ents: b.ents}
	for i, p := range n.pref {
		if !all && i >= n.quorum-1 {
			break
		}
		if !b.acks[p] && !b.rej[p] {
			n.send(p, body)
		}
	}
}

// thriftyWait is how long a batch may take before peers outside the first
// quorum are asked too; it tracks the observed commit time.
func (n *Node) thriftyWait() time.Duration {
	if n.rtt == 0 {
		return 100 * time.Millisecond
	}
	d := n.rtt*3/2 + 5*time.Millisecond
	if d < accEvery {
		d = accEvery
	}
	return d
}

func (n *Node) bump(p string) {
	for i, x := range n.pref {
		if x == p {
			copy(n.pref[1:i+1], n.pref[:i])
			n.pref[0] = p
			return
		}
	}
}

func (n *Node) accTimer(b *batch, d time.Duration) {
	n.later(d, func() {
		if n.cur != b {
			return
		}
		if time.Since(b.start) > accLimit {
			n.stepDown("")
			return
		}
		n.sendAcc(b, true)
		n.accTimer(b, n.thriftyWait())
	})
}

func (n *Node) onAccR(from string, b Body) {
	n.observe(b.Bal)
	c := n.cur
	if c == nil {
		return
	}
	if !b.OK {
		if c.bal.less(b.Bal) {
			c.rej[from] = true
			if len(c.rej) > len(n.ids)-n.quorum {
				n.stepDown(n.owner(b.Bal))
			}
		}
		return
	}
	if b.Bal != c.bal || b.Seq != c.seq || c.acks[from] {
		return
	}
	c.acks[from] = true
	if from != n.id {
		n.bump(from)
	}
	if len(c.acks) < n.quorum {
		return
	}
	n.cur = nil
	if d := time.Since(c.start); n.rtt == 0 {
		n.rtt = d
	} else {
		n.rtt = (7*n.rtt + d) / 8
	}
	n.leaseUntil = c.start.Add(leaseFor)
	for i, o := range c.ops {
		n.complete(o, c.res[i])
	}
	n.kick()
}

// stepDown abandons leadership; queued and in-flight ops are re-routed.
func (n *Node) stepDown(ld string) {
	ops := n.queue
	n.queue = nil
	if c := n.cur; c != nil {
		n.cur = nil
		ops = append(c.ops, ops...)
	}
	n.role = follower
	n.state = nil
	n.wb = false
	n.leaseUntil = time.Time{}
	n.lead = ld
	for _, o := range ops {
		n.bounce(o)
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
	now := time.Now()
	n.heard[m.Src] = now
	if b.Ts > 0 {
		d := time.Duration(now.UnixMicro()-b.Ts) * time.Microsecond
		if d < 0 {
			d = 0
		} else if d > time.Second {
			d = time.Second
		}
		if l, ok := n.lat[m.Src]; ok {
			n.lat[m.Src] = (3*l + d) / 4
		} else {
			n.lat[m.Src] = d
		}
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
		n.pref = nil
		for i := 1; i < len(n.ids); i++ {
			n.pref = append(n.pref, n.ids[(int(n.idx)+i)%len(n.ids)])
		}
		n.quorum = len(n.ids)/2 + 1
		n.send(m.Src, map[string]interface{}{"type": "init_ok", "in_reply_to": b.MsgID})
	case "read", "write", "cas":
		n.opSeq++
		o := &Op{
			ID:     n.id + "." + strconv.FormatInt(n.opSeq, 10),
			Kind:   b.Type,
			Key:    canon(b.Key),
			Val:    canon(b.Value),
			From:   canon(b.From),
			To:     canon(b.To),
			T:      now.UnixMilli(),
			origin: n.id,
			client: m.Src,
			msgID:  b.MsgID,
			start:  now,
		}
		n.mine[o.ID] = o
		n.later(opDeadline, func() { n.expire(o) })
		n.route(o)
	case tFwd:
		if b.Op != nil {
			n.onFwd(m.Src, b.Op)
		}
	case tFwdR:
		n.onFwdR(m.Src, b)
	case tPrep:
		n.send(m.Src, n.onPrep(m.Src, b.Bal))
	case tPrepR:
		n.onPrepR(m.Src, b)
	case tAcc:
		n.send(m.Src, n.onAcc(m.Src, b.Bal, b.Seq, b.Ents))
	case tAccR:
		n.onAccR(m.Src, b)
	case tPing:
		n.send(m.Src, Body{Type: tPong, Ldr: n.lead})
	case tPong: // heard and lat are already updated
		if b.Ldr != "" {
			n.lead = b.Ldr
		}
	}
}

func main() {
	n := &Node{
		out:     bufio.NewWriterSize(os.Stdout, 1<<16),
		events:  make(chan func(), 4096),
		acc:     map[string]Ent{},
		pending: map[string]bool{},
		mine:    map[string]*Op{},
		heard:   map[string]time.Time{},
		lat:     map[string]time.Duration{},
	}
	lines := make(chan []byte, 4096)
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 1<<20), 64<<20)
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
