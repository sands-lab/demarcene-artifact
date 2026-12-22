// Package candidate implements a composable network interior:
//
//   - Intradomain: switches and in-band controllers run a soft-state,
//     self-stabilizing link-state protocol. Neighbors exchange cheap hellos;
//     LSAs are flooded on adjacency change (plus a slow, per-node staggered
//     refresh), bundled into as few packets as possible, with a database dump
//     toward neighbors that (re)start speaking. Entries age out, and sequence
//     numbers that lie in the future are treated as corrupt, so arbitrary
//     state converges. Controllers only report nodes reachable over
//     mutually-confirmed links, compute destination-oriented DAGs from their
//     LSDB and push only changed per-switch tables in-band (rate-limited, with
//     a slow refresh) as soft-state policy.
//   - Interdomain: the EdgeTP forwards PeerFrames directly between domain
//     edges (independent of the intradomain fabric, so interior hot-swaps do
//     not affect interdomain delivery). Non-IPv4 architectures crossing
//     legacy transit are tunnelled inside an IPv4 payload with a checksummed
//     shim; native IPv4 is always carried verbatim.
package candidate

import (
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"math"
	"sort"

	"netcompose/pkg/sim"
)

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "softstate-ls-tunnel-edge" }

const (
	helloPeriod  = 2  // ticks between neighbor hellos
	holdMin      = 10 // ticks without a hello before a speaking neighbor is dead
	lsaRefresh   = 10 // ticks between unconditional LSA refreshes
	lsaMaxAgeMin = 45 // ticks before an unrefreshed LSA expires
	polRefresh   = 15 // ticks between per-switch controller policy refreshes
	polMaxAge    = 60 // ticks before an unrefreshed policy entry expires
	pushBudget   = 12 // max policy packets a controller emits per tick
	maxGap       = 20 // clamp on observed OnTick spacing
	seqShift     = 8
	defTTL       = 64

	msgLSA   = 1
	msgPol   = 2
	msgHello = 3

	recRoom = sim.MaxMetaBytes - 2 // bytes available for records after type+count

	hdrBytes = 20 // outer IPv4 header accounting
	magic0   = 0xE5
	magic1   = 0x7A
)

// ---------------------------------------------------------------------------
// Wire helpers

type wbuf struct{ b []byte }

func (w *wbuf) u8(v byte) { w.b = append(w.b, v) }

func (w *wbuf) u64(v uint64) {
	var t [8]byte
	binary.BigEndian.PutUint64(t[:], v)
	w.b = append(w.b, t[:]...)
}

func (w *wbuf) str(s string) {
	if len(s) > 255 {
		s = s[:255]
	}
	w.u8(byte(len(s)))
	w.b = append(w.b, s...)
}

// names appends a count-prefixed name list, truncating to keep len(w.b) <= limit.
func (w *wbuf) names(list []sim.NodeID, limit int) {
	pos := len(w.b)
	w.u8(0)
	cnt := 0
	for _, n := range list {
		s := string(n)
		if len(s) > 255 {
			continue
		}
		if len(w.b)+1+len(s) > limit || cnt == 255 {
			break
		}
		w.str(s)
		cnt++
	}
	w.b[pos] = byte(cnt)
}

type rbuf struct {
	b   []byte
	off int
	bad bool
}

func (r *rbuf) u8() byte {
	if r.bad || r.off+1 > len(r.b) {
		r.bad = true
		return 0
	}
	v := r.b[r.off]
	r.off++
	return v
}

func (r *rbuf) u64() uint64 {
	if r.bad || r.off+8 > len(r.b) {
		r.bad = true
		return 0
	}
	v := binary.BigEndian.Uint64(r.b[r.off:])
	r.off += 8
	return v
}

func (r *rbuf) str() string {
	n := int(r.u8())
	if r.bad || r.off+n > len(r.b) {
		r.bad = true
		return ""
	}
	s := string(r.b[r.off : r.off+n])
	r.off += n
	return s
}

func (r *rbuf) names() []sim.NodeID {
	n := int(r.u8())
	out := make([]sim.NodeID, 0, n)
	for i := 0; i < n; i++ {
		s := r.str()
		if r.bad {
			return nil
		}
		out = append(out, sim.NodeID(s))
	}
	return out
}

func msgType(meta []byte) byte {
	if len(meta) == 0 {
		return 0
	}
	return meta[0]
}

// pack groups encoded records (each <= recRoom bytes) into Meta buffers of at
// most MaxMetaBytes, each prefixed by the message type and a record count.
func pack(typ byte, recs [][]byte) [][]byte {
	var out [][]byte
	var cur []byte
	for _, r := range recs {
		if cur != nil && (len(cur)+len(r) > sim.MaxMetaBytes || cur[1] == 255) {
			out = append(out, cur)
			cur = nil
		}
		if cur == nil {
			cur = []byte{typ, 0}
		}
		cur = append(cur, r...)
		cur[1]++
	}
	if cur != nil {
		out = append(out, cur)
	}
	return out
}

// records validates a bundle header and returns a reader positioned at the
// first record plus the record count.
func records(meta []byte, typ byte) (*rbuf, int) {
	r := &rbuf{b: meta}
	if r.u8() != typ {
		return nil, 0
	}
	n := int(r.u8())
	if r.bad {
		return nil, 0
	}
	return r, n
}

type lsaMsg struct {
	seq    uint64
	ctrl   bool
	origin sim.NodeID
	nbrs   []sim.NodeID
}

func encodeLSARec(m lsaMsg) []byte {
	w := &wbuf{}
	w.u64(m.seq)
	if m.ctrl {
		w.u8(1)
	} else {
		w.u8(0)
	}
	w.str(string(m.origin))
	w.names(m.nbrs, recRoom)
	return w.b
}

func packLSAs(msgs []lsaMsg) [][]byte {
	recs := make([][]byte, 0, len(msgs))
	for _, m := range msgs {
		recs = append(recs, encodeLSARec(m))
	}
	return pack(msgLSA, recs)
}

func decodeLSAs(meta []byte) []lsaMsg {
	r, n := records(meta, msgLSA)
	if r == nil {
		return nil
	}
	var out []lsaMsg
	for i := 0; i < n; i++ {
		var m lsaMsg
		m.seq = r.u64()
		m.ctrl = r.u8() == 1
		m.origin = sim.NodeID(r.str())
		m.nbrs = r.names()
		if r.bad {
			break
		}
		if m.origin != "" {
			out = append(out, m)
		}
	}
	return out
}

type polMsg struct {
	ver  uint64
	dest sim.NodeID
	hops []sim.NodeID
}

func encodePolRec(m polMsg) []byte {
	w := &wbuf{}
	w.u64(m.ver)
	w.str(string(m.dest))
	w.names(m.hops, recRoom)
	return w.b
}

func decodePols(meta []byte) []polMsg {
	r, n := records(meta, msgPol)
	if r == nil {
		return nil
	}
	var out []polMsg
	for i := 0; i < n; i++ {
		var m polMsg
		m.ver = r.u64()
		m.dest = sim.NodeID(r.str())
		m.hops = r.names()
		if r.bad {
			break
		}
		if m.dest != "" {
			out = append(out, m)
		}
	}
	return out
}

func hashID(id sim.NodeID) int64 {
	h := fnv.New32a()
	h.Write([]byte(id))
	return int64(h.Sum32() % (1 << 30))
}

func hashMetas(metas [][]byte) uint64 {
	h := fnv.New64a()
	for _, m := range metas {
		var l [4]byte
		binary.BigEndian.PutUint32(l[:], uint32(len(m)))
		h.Write(l[:])
		h.Write(m)
	}
	return h.Sum64()
}

// refreshDue spreads periodic refreshes over the period by a per-node phase,
// with a hard bound of one period between refreshes.
func refreshDue(now, last, phase int64) bool {
	d := now - last
	if d < 0 || d >= lsaRefresh {
		return true
	}
	return d >= lsaRefresh/2 && ((now+phase)%lsaRefresh+lsaRefresh)%lsaRefresh == 0
}

// ---------------------------------------------------------------------------
// Shared soft-state link-state database

type lsaEntry struct {
	Seq  uint64
	Ctrl bool
	Nbrs []sim.NodeID
	Recv int64 // local tick at which this entry was last accepted
}

type lsdb map[sim.NodeID]lsaEntry

// Sequence numbers are (tick<<seqShift | sub-tick counter); a sequence that
// lies in the future relative to the shared clock can only come from corruption.
func seqCorrupt(seq uint64, now int64) bool {
	if now < 0 {
		now = 0
	}
	return seq>>seqShift > uint64(now)
}

func nextSeq(last uint64, now int64) uint64 {
	if now < 0 {
		now = 0
	}
	base := uint64(now) << seqShift
	if last < base || seqCorrupt(last, now) {
		return base
	}
	if s := last + 1; !seqCorrupt(s, now) {
		return s
	}
	return last
}

func stale(recv, now, maxAge int64) bool {
	return recv > now || now-recv > maxAge
}

// timing derives the neighbor hold time and LSA max age from the observed
// spacing between OnTick invocations.
func timing(gap int64) (hold, maxAge int64) {
	if gap < 1 {
		gap = 1
	}
	if gap > maxGap {
		gap = maxGap
	}
	hold, maxAge = holdMin, lsaMaxAgeMin
	if 4*gap > hold {
		hold = 4 * gap
	}
	if 6*gap > maxAge {
		maxAge = 6 * gap
	}
	return hold, maxAge
}

// observeTick updates the clock and the observed tick spacing.
func observeTick(lastNow, gap *int64, now int64) {
	if g := now - *lastNow; g >= 1 {
		if g > maxGap {
			g = maxGap
		}
		*gap = g
	}
	*lastNow = now
}

// accept installs m if it is newer than (or replaces a stale/corrupt) entry.
func (db lsdb) accept(m lsaMsg, now, maxAge int64) (accepted, changed bool) {
	if seqCorrupt(m.seq, now) {
		return false, false
	}
	old, ok := db[m.origin]
	if ok && m.seq <= old.Seq && !seqCorrupt(old.Seq, now) && !stale(old.Recv, now, maxAge) {
		return false, false
	}
	changed = !ok || old.Ctrl != m.ctrl || !sameNames(old.Nbrs, m.nbrs)
	db[m.origin] = lsaEntry{Seq: m.seq, Ctrl: m.ctrl, Nbrs: m.nbrs, Recv: now}
	return true, changed
}

func (db lsdb) purge(now, maxAge int64) bool {
	changed := false
	for k, e := range db {
		if stale(e.Recv, now, maxAge) || seqCorrupt(e.Seq, now) {
			delete(db, k)
			changed = true
		}
	}
	return changed
}

func (db lsdb) isSwitch(n sim.NodeID) bool {
	e, ok := db[n]
	return ok && !e.Ctrl
}

// adjacency returns the undirected live graph: links between two LSA origins
// must be reported by both ends; links to LSA-less leaves are one-sided.
func (db lsdb) adjacency() map[sim.NodeID][]sim.NodeID {
	adj := make(map[sim.NodeID][]sim.NodeID)
	add := func(u, v sim.NodeID) {
		if !contains(adj[u], v) {
			adj[u] = append(adj[u], v)
		}
	}
	for _, u := range sortedKeys(db) {
		for _, v := range db[u].Nbrs {
			if v == u || v == "" {
				continue
			}
			if ev, ok := db[v]; ok && !contains(ev.Nbrs, u) {
				continue
			}
			add(u, v)
			add(v, u)
		}
	}
	for _, vs := range adj {
		sortIDs(vs)
	}
	return adj
}

// reachable returns the LSA origins reachable from src over links that both
// ends confirm in their own LSAs.
func (db lsdb) reachable(src sim.NodeID) map[sim.NodeID]bool {
	seen := map[sim.NodeID]bool{src: true}
	queue := []sim.NodeID{src}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, v := range db[u].Nbrs {
			if seen[v] {
				continue
			}
			if ev, ok := db[v]; !ok || !contains(ev.Nbrs, u) {
				continue
			}
			seen[v] = true
			queue = append(queue, v)
		}
	}
	return seen
}

func sameNames(a, b []sim.NodeID) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func contains(list []sim.NodeID, x sim.NodeID) bool {
	for _, v := range list {
		if v == x {
			return true
		}
	}
	return false
}

func sortIDs(x []sim.NodeID) {
	sort.Slice(x, func(i, j int) bool { return x[i] < x[j] })
}

func sortedKeys[V any](m map[sim.NodeID]V) []sim.NodeID {
	out := make([]sim.NodeID, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sortIDs(out)
	return out
}

func edgeKey(u, v sim.NodeID) [2]sim.NodeID {
	if v < u {
		u, v = v, u
	}
	return [2]sim.NodeID{u, v}
}

// ---------------------------------------------------------------------------
// Switch

type polEntry struct {
	Ver  uint64
	Hops []sim.NodeID
	Recv int64 // -1 = installed directly via OnPolicyDAG (no expiry)
}

type switchState struct {
	Up        []bool
	Heard     []int64      // per port: tick of last control packet received (-1 = never/reset)
	Adv       []sim.NodeID // neighbor set in our last LSA
	DB        lsdb
	Pol       map[sim.NodeID]polEntry
	LastSeq   uint64
	LastOrig  int64
	LastHello int64
	Now       int64
	Gap       int64
}

type switchNode struct {
	id     sim.NodeID
	nbr    []sim.NodeID // neighbor by port (static wiring)
	initUp []bool
	phase  int64
	st     switchState
	routes map[sim.NodeID]int
	dirty  bool
}

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	deg := 0
	for _, p := range cfg.Ports {
		if p.Port+1 > deg {
			deg = p.Port + 1
		}
	}
	s := &switchNode{id: cfg.ID, nbr: make([]sim.NodeID, deg), initUp: make([]bool, deg), phase: hashID(cfg.ID)}
	for _, p := range cfg.Ports {
		if p.Port >= 0 {
			s.nbr[p.Port] = p.Neighbor
			s.initUp[p.Port] = p.Up
		}
	}
	s.st = s.freshState()
	s.dirty = true
	return s
}

func (s *switchNode) freshState() switchState {
	return switchState{
		Up:        append([]bool(nil), s.initUp...),
		Heard:     s.neverHeard(),
		DB:        make(lsdb),
		Pol:       make(map[sim.NodeID]polEntry),
		LastOrig:  math.MinInt32,
		LastHello: math.MinInt32,
		Gap:       1,
	}
}

func (s *switchNode) neverHeard() []int64 {
	h := make([]int64, len(s.nbr))
	for i := range h {
		h[i] = -1
	}
	return h
}

func (s *switchNode) upPort(i int) bool {
	return i >= 0 && i < len(s.st.Up) && s.st.Up[i] && s.nbr[i] != ""
}

// alive reports whether port i is up and its neighbor, if it has spoken the
// control protocol, has been heard from within the hold time.
func (s *switchNode) alive(i int) bool {
	if !s.upPort(i) {
		return false
	}
	h := s.st.Heard[i]
	if h < 0 || h > s.st.Now {
		return true
	}
	hold, _ := timing(s.st.Gap)
	return s.st.Now-h <= hold
}

// speaking reports whether port i leads to a live control-protocol speaker
// (switch or controller); only those receive flooded LSAs.
func (s *switchNode) speaking(i int) bool {
	return s.alive(i) && s.st.Heard[i] >= 0
}

func (s *switchNode) nbrsNow() []sim.NodeID {
	var nbrs []sim.NodeID
	for i, n := range s.nbr {
		if s.alive(i) && !contains(nbrs, n) {
			nbrs = append(nbrs, n)
		}
	}
	sortIDs(nbrs)
	return nbrs
}

func (s *switchNode) ctrlPkt(meta []byte) sim.Packet {
	return sim.Packet{Kind: sim.PacketControl, Priority: 1, Src: s.id, TTL: defTTL, Meta: meta}
}

func (s *switchNode) hello(port int) sim.EmitAction {
	return sim.EmitAction{OutPort: port, Packet: s.ctrlPkt([]byte{msgHello})}
}

func (s *switchNode) selfLSA() lsaMsg {
	return lsaMsg{seq: s.st.LastSeq, origin: s.id, nbrs: s.st.Adv}
}

// emitLSAs sends msgs, bundled, out every speaking port except `except`
// (or only out `only` when only >= 0).
func (s *switchNode) emitLSAs(msgs []lsaMsg, except, only int) []sim.EmitAction {
	if len(msgs) == 0 {
		return nil
	}
	metas := packLSAs(msgs)
	var out []sim.EmitAction
	for i := range s.nbr {
		if i == except || (only >= 0 && i != only) || !s.speaking(i) {
			continue
		}
		for _, m := range metas {
			out = append(out, sim.EmitAction{OutPort: i, Packet: s.ctrlPkt(append([]byte(nil), m...))})
		}
	}
	return out
}

// dump sends our own LSA and our whole database out port.
func (s *switchNode) dump(port int) []sim.EmitAction {
	var msgs []lsaMsg
	if s.st.LastSeq != 0 {
		msgs = append(msgs, s.selfLSA())
	}
	for _, o := range sortedKeys(s.st.DB) {
		e := s.st.DB[o]
		msgs = append(msgs, lsaMsg{seq: e.Seq, ctrl: e.Ctrl, origin: o, nbrs: e.Nbrs})
	}
	return s.emitLSAs(msgs, -1, port)
}

// sync re-originates our LSA if the live neighbor set changed or refresh is due.
func (s *switchNode) sync(now int64, refresh bool) []sim.EmitAction {
	nbrs := s.nbrsNow()
	if !refresh && sameNames(nbrs, s.st.Adv) {
		return nil
	}
	return s.originate(now, nbrs)
}

func (s *switchNode) originate(now int64, nbrs []sim.NodeID) []sim.EmitAction {
	s.st.LastSeq = nextSeq(s.st.LastSeq, now)
	s.st.LastOrig = now
	s.st.Adv = nbrs
	s.dirty = true
	return s.emitLSAs([]lsaMsg{s.selfLSA()}, -1, -1)
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	n := int64(now)
	observeTick(&s.st.Now, &s.st.Gap, n)
	for i, h := range s.st.Heard {
		if h > n {
			s.st.Heard[i] = n // corrupt future timestamp: grant one hold time
		}
	}
	_, maxAge := timing(s.st.Gap)
	if s.st.DB.purge(n, maxAge) {
		s.dirty = true
	}
	if _, ok := s.st.DB[s.id]; ok {
		delete(s.st.DB, s.id)
		s.dirty = true
	}
	for k, p := range s.st.Pol {
		if p.Recv >= 0 && stale(p.Recv, n, polMaxAge) {
			delete(s.st.Pol, k)
		}
	}
	var out []sim.EmitAction
	if n-s.st.LastHello >= helloPeriod || s.st.LastHello > n {
		s.st.LastHello = n
		for i := range s.nbr {
			if s.upPort(i) {
				out = append(out, s.hello(i))
			}
		}
	}
	return append(out, s.sync(n, refreshDue(n, s.st.LastOrig, s.phase))...)
}

func (s *switchNode) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	n := int64(now)
	s.st.Now = n
	if port < 0 || port >= len(s.st.Up) || s.st.Up[port] == up {
		return nil
	}
	s.st.Up[port] = up
	// Forget the neighbor: once it speaks again it is treated as fresh and
	// receives a full database dump.
	s.st.Heard[port] = -1
	s.dirty = true
	var out []sim.EmitAction
	if up && s.nbr[port] != "" {
		out = append(out, s.hello(port))
	}
	return append(out, s.sync(n, false)...)
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	n := int64(now)
	s.st.Now = n
	var out []sim.EmitAction
	validPort := inPort >= 0 && inPort < len(s.st.Up)
	dumped := false
	if validPort {
		if !s.st.Up[inPort] {
			// Traffic arriving on a port proves the link is up (repairs corrupt port state).
			s.st.Up[inPort] = true
			s.dirty = true
		}
		if pkt.Kind == sim.PacketControl {
			h := s.st.Heard[inPort]
			hold, _ := timing(s.st.Gap)
			fresh := h < 0 || h > n || n-h > hold
			s.st.Heard[inPort] = n
			if fresh {
				// A neighbor that just started speaking gets our full database.
				out = append(out, s.sync(n, false)...)
				out = append(out, s.dump(inPort)...)
				dumped = true
			}
		}
	}
	if pkt.Kind != sim.PacketControl {
		pkt.Priority = 0 // host data never competes with the control queue
		if pkt.Dst == s.id {
			return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
		}
		if pkt.Dst == "" {
			return nil
		}
		return s.forward(pkt, true)
	}
	switch msgType(pkt.Meta) {
	case msgHello:
		// Flag 1: the sender (a restarted controller) requests a database dump.
		if validPort && !dumped && len(pkt.Meta) > 1 && pkt.Meta[1] == 1 {
			out = append(out, s.dump(inPort)...)
		}
		return out
	case msgLSA:
		_, maxAge := timing(s.st.Gap)
		var acc []lsaMsg
		fight := false
		for _, m := range decodeLSAs(pkt.Meta) {
			if m.origin == s.id {
				// A newer (or conflicting) copy of our own LSA is circulating
				// (e.g. from a corrupted peer): out-sequence it.
				if !seqCorrupt(m.seq, n) && (m.seq > s.st.LastSeq || (m.seq == s.st.LastSeq && !sameNames(m.nbrs, s.st.Adv))) {
					s.st.LastSeq = m.seq
					fight = true
				}
				continue
			}
			a, ch := s.st.DB.accept(m, n, maxAge)
			if ch {
				s.dirty = true
			}
			if a {
				acc = append(acc, m)
			}
		}
		out = append(out, s.emitLSAs(acc, inPort, -1)...)
		if fight {
			out = append(out, s.originate(n, s.nbrsNow())...)
		}
		return out
	case msgPol:
		if pkt.Dst == s.id {
			s.installPols(pkt.Meta, n)
			return out
		}
	}
	if pkt.Dst == s.id || pkt.Dst == "" {
		return out
	}
	return append(out, s.forward(pkt, false)...)
}

func (s *switchNode) forward(pkt sim.Packet, data bool) []sim.EmitAction {
	if pkt.TTL > 0 {
		pkt.TTL--
		if pkt.TTL <= 0 {
			return nil
		}
	} else {
		pkt.TTL = defTTL - 1
	}
	port := s.lookup(pkt.Dst, data)
	if port < 0 {
		return nil
	}
	return []sim.EmitAction{{OutPort: port, Packet: pkt}}
}

// confirmed reports whether neighbor h is a live switch that lists us back.
func (s *switchNode) confirmed(h sim.NodeID) bool {
	e, ok := s.st.DB[h]
	return ok && !e.Ctrl && contains(e.Nbrs, s.id)
}

// lookup picks an output port toward dst. Destinations not reachable in our
// own live graph are dropped (no looping on stale state); data traffic follows
// installed policy next hops when they are live.
func (s *switchNode) lookup(dst sim.NodeID, usePol bool) int {
	if s.dirty || s.routes == nil {
		s.compute()
	}
	rp, reach := s.routes[dst]
	if !reach {
		for i, nb := range s.nbr {
			if nb == dst && s.alive(i) {
				return i
			}
		}
		return -1
	}
	if usePol {
		if p, ok := s.st.Pol[dst]; ok {
			for _, h := range p.Hops {
				for i, nb := range s.nbr {
					if nb == h && s.alive(i) && (h == dst || s.confirmed(h)) {
						return i
					}
				}
			}
		}
	}
	if s.alive(rp) {
		return rp
	}
	return -1
}

// compute runs BFS over the live graph, transiting only through confirmed switches.
func (s *switchNode) compute() {
	s.dirty = false
	routes := make(map[sim.NodeID]int)
	visited := map[sim.NodeID]bool{s.id: true}
	var queue []sim.NodeID
	for i, n := range s.nbr {
		if !s.alive(i) || visited[n] {
			continue
		}
		e, ok := s.st.DB[n]
		if ok && !contains(e.Nbrs, s.id) {
			continue
		}
		visited[n] = true
		routes[n] = i
		if ok && !e.Ctrl {
			queue = append(queue, n)
		}
	}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, v := range s.st.DB[u].Nbrs {
			if visited[v] || v == "" {
				continue
			}
			ev, ok := s.st.DB[v]
			if ok && !contains(ev.Nbrs, u) {
				continue
			}
			visited[v] = true
			routes[v] = routes[u]
			if ok && !ev.Ctrl {
				queue = append(queue, v)
			}
		}
	}
	s.routes = routes
}

func (s *switchNode) installPols(meta []byte, now int64) {
	for _, m := range decodePols(meta) {
		old, had := s.st.Pol[m.dest]
		if had {
			if old.Recv < 0 {
				continue // directly installed DAG takes precedence
			}
			if m.ver < old.Ver && !stale(old.Recv, now, 2*polRefresh) {
				continue
			}
		}
		if len(m.hops) == 0 {
			delete(s.st.Pol, m.dest)
			continue
		}
		s.st.Pol[m.dest] = polEntry{Ver: m.ver, Hops: m.hops, Recv: now}
	}
}

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	var hops []sim.NodeID
	for _, p := range nextHops {
		if p >= 0 && p < len(s.nbr) && s.nbr[p] != "" && !contains(hops, s.nbr[p]) {
			hops = append(hops, s.nbr[p])
		}
	}
	if len(hops) == 0 {
		delete(s.st.Pol, dest)
		return nil
	}
	s.st.Pol[dest] = polEntry{Ver: math.MaxUint64, Hops: hops, Recv: -1}
	return nil
}

func (s *switchNode) SnapshotState() []byte {
	b, _ := json.Marshal(s.st)
	return b
}

func (s *switchNode) RestoreState(data []byte) {
	var ns switchState
	if err := json.Unmarshal(data, &ns); err != nil {
		ns = s.freshState()
	}
	if len(ns.Up) != len(s.nbr) {
		ns.Up = append([]bool(nil), s.initUp...)
	}
	if len(ns.Heard) != len(s.nbr) {
		ns.Heard = s.neverHeard()
	}
	if ns.Gap < 1 {
		ns.Gap = 1
	}
	if ns.DB == nil {
		ns.DB = make(lsdb)
	}
	if ns.Pol == nil {
		ns.Pol = make(map[sim.NodeID]polEntry)
	}
	s.st = ns
	s.routes = nil
	s.dirty = true
}

func (s *switchNode) StateBytes() int { return len(s.SnapshotState()) }

// ---------------------------------------------------------------------------
// Controller

type sentRec struct {
	Hash uint64
	At   int64
}

type ctrlState struct {
	DB        lsdb
	Pols      map[sim.NodeID]sim.PolicyIntent
	Sent      map[sim.NodeID]sentRec // last policy table pushed to each switch
	LastSeq   uint64
	LastOrig  int64
	LastHello int64
	Now       int64
	Gap       int64
}

type ctrlNode struct {
	id    sim.NodeID
	att   sim.NodeID
	phase int64
	st    ctrlState
	dirty bool

	// Derived caches (recomputed from st on demand).
	table    map[sim.NodeID][][]byte // per-switch packed policy table
	budgetAt int64
	budget   int
}

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	c := &ctrlNode{id: cfg.ID, att: cfg.AttachedSwitch, phase: hashID(cfg.ID), dirty: true, budgetAt: math.MinInt64}
	c.st = freshCtrlState()
	return c
}

func freshCtrlState() ctrlState {
	return ctrlState{
		DB:        make(lsdb),
		Pols:      make(map[sim.NodeID]sim.PolicyIntent),
		Sent:      make(map[sim.NodeID]sentRec),
		LastOrig:  math.MinInt32,
		LastHello: math.MinInt32,
		Gap:       1,
	}
}

func (c *ctrlNode) ctrlPacket(dst sim.NodeID, meta []byte) sim.EmitAction {
	return sim.EmitAction{OutPort: 0, Packet: sim.Packet{
		Kind: sim.PacketControl, Priority: 1, Src: c.id, Dst: dst, TTL: defTTL, Meta: meta,
	}}
}

func (c *ctrlNode) OnTick(now sim.Tick) []sim.EmitAction {
	n := int64(now)
	observeTick(&c.st.Now, &c.st.Gap, n)
	_, maxAge := timing(c.st.Gap)
	var out []sim.EmitAction
	if c.st.DB.purge(n, maxAge) {
		c.dirty = true
	}
	if _, ok := c.st.DB[c.id]; ok {
		delete(c.st.DB, c.id)
		c.dirty = true
	}
	if n-c.st.LastHello >= helloPeriod || c.st.LastHello > n {
		c.st.LastHello = n
		// Until we hold our attached switch's LSA, ask it for a database dump.
		var flag byte
		if _, ok := c.st.DB[c.att]; !ok {
			flag = 1
		}
		out = append(out, c.ctrlPacket("", []byte{msgHello, flag}))
	}
	if refreshDue(n, c.st.LastOrig, c.phase) {
		c.st.LastSeq = nextSeq(c.st.LastSeq, n)
		c.st.LastOrig = n
		var nbrs []sim.NodeID
		if c.att != "" {
			nbrs = []sim.NodeID{c.att}
		}
		for _, m := range packLSAs([]lsaMsg{{seq: c.st.LastSeq, ctrl: true, origin: c.id, nbrs: nbrs}}) {
			out = append(out, c.ctrlPacket("", m))
		}
	}
	return append(out, c.push(n)...)
}

func (c *ctrlNode) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	if pkt.Kind != sim.PacketControl || msgType(pkt.Meta) != msgLSA {
		return nil
	}
	n := int64(now)
	c.st.Now = n
	_, maxAge := timing(c.st.Gap)
	for _, m := range decodeLSAs(pkt.Meta) {
		if m.origin == c.id {
			if !seqCorrupt(m.seq, n) && m.seq > c.st.LastSeq {
				c.st.LastSeq = m.seq
				c.st.LastOrig = math.MinInt32 // out-sequence it on the next tick
			}
			continue
		}
		if _, ch := c.st.DB.accept(m, n, maxAge); ch {
			c.dirty = true
		}
	}
	return nil
}

// liveDB returns the LSDB restricted to nodes reachable from this controller
// over links confirmed by both ends (stale, disconnected or forged entries and
// LSA-less leaves such as hosts are excluded).
func (c *ctrlNode) liveDB() lsdb {
	db := c.st.DB
	live := make(lsdb)
	if e, ok := db[c.att]; !ok || !contains(e.Nbrs, c.id) {
		return live
	}
	for k := range db.reachable(c.att) {
		if e, ok := db[k]; ok && k != c.id {
			live[k] = e
		}
	}
	return live
}

func (c *ctrlNode) SetPolicy(now sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	if old, ok := c.st.Pols[policy.Dest]; ok && policy.Version < old.Version {
		return nil
	}
	p := policy
	p.Preferred = append([]sim.NodeID(nil), policy.Preferred...)
	p.AvoidLinks = append([]sim.Edge(nil), policy.AvoidLinks...)
	c.st.Pols[policy.Dest] = p
	c.dirty = true
	return c.push(int64(now))
}

// bfsDist computes hop distances toward src, transiting only through switches.
func bfsDist(db lsdb, adj map[sim.NodeID][]sim.NodeID, src sim.NodeID, avoid map[[2]sim.NodeID]bool) map[sim.NodeID]int {
	dist := map[sim.NodeID]int{src: 0}
	queue := []sim.NodeID{src}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		if u != src && !db.isSwitch(u) {
			continue
		}
		for _, v := range adj[u] {
			if _, seen := dist[v]; seen || avoid[edgeKey(u, v)] {
				continue
			}
			dist[v] = dist[u] + 1
			queue = append(queue, v)
		}
	}
	return dist
}

// buildTable computes every policy's destination-oriented DAG and packs, per
// live switch, its next-hop entries (an empty set withdraws a stale entry).
func (c *ctrlNode) buildTable() map[sim.NodeID][][]byte {
	db := c.liveDB()
	adj := db.adjacency()
	recs := make(map[sim.NodeID][][]byte)
	for _, d := range sortedKeys(c.st.Pols) {
		pol := c.st.Pols[d]
		avoid := make(map[[2]sim.NodeID]bool)
		for _, e := range pol.AvoidLinks {
			avoid[edgeKey(e.U, e.V)] = true
		}
		dAvoid := bfsDist(db, adj, pol.Dest, avoid)
		dAll := bfsDist(db, adj, pol.Dest, nil)
		for _, sw := range sortedKeys(db) {
			if sw == pol.Dest || !db.isSwitch(sw) {
				continue
			}
			dist, av := dAvoid, avoid
			if _, ok := dAvoid[sw]; !ok {
				dist, av = dAll, nil
			}
			var hops []sim.NodeID
			if dd, ok := dist[sw]; ok {
				for _, v := range adj[sw] {
					if dv, ok := dist[v]; ok && dv == dd-1 && !av[edgeKey(sw, v)] && (v == pol.Dest || db.isSwitch(v)) {
						hops = append(hops, v)
					}
				}
			}
			recs[sw] = append(recs[sw], encodePolRec(polMsg{ver: pol.Version, dest: pol.Dest, hops: hops}))
		}
	}
	table := make(map[sim.NodeID][][]byte, len(recs))
	for sw, r := range recs {
		table[sw] = pack(msgPol, r)
	}
	return table
}

// push sends each live switch its policy table when it changed or its
// periodic refresh is due, within a per-tick packet budget.
func (c *ctrlNode) push(now int64) []sim.EmitAction {
	if len(c.st.Pols) == 0 {
		return nil
	}
	if c.dirty || c.table == nil {
		c.table = c.buildTable()
		c.dirty = false
	}
	if c.budgetAt != now {
		c.budgetAt, c.budget = now, pushBudget
	}
	for sw := range c.st.Sent {
		if _, ok := c.table[sw]; !ok {
			delete(c.st.Sent, sw)
		}
	}
	var out []sim.EmitAction
	for _, sw := range sortedKeys(c.table) {
		metas := c.table[sw]
		h := hashMetas(metas)
		rec, ok := c.st.Sent[sw]
		if ok && rec.Hash == h && rec.At <= now && now-rec.At < polRefresh {
			continue
		}
		if len(metas) > c.budget {
			break
		}
		c.budget -= len(metas)
		c.st.Sent[sw] = sentRec{Hash: h, At: now}
		for _, m := range metas {
			out = append(out, c.ctrlPacket(sw, append([]byte(nil), m...)))
		}
	}
	return out
}

func (c *ctrlNode) LiveView() sim.ControllerView {
	db := c.liveDB()
	nodes := map[sim.NodeID]bool{c.id: true}
	ctrls := []sim.NodeID{c.id}
	var sws []sim.NodeID
	for _, k := range sortedKeys(db) {
		nodes[k] = true
		if db[k].Ctrl {
			ctrls = append(ctrls, k)
		} else {
			sws = append(sws, k)
		}
	}
	var links []sim.Edge
	adj := db.adjacency()
	for _, u := range sortedKeys(adj) {
		for _, v := range adj[u] {
			if u < v && nodes[u] && nodes[v] {
				links = append(links, sim.Edge{U: u, V: v})
			}
		}
	}
	sortIDs(ctrls)
	return sim.ControllerView{
		KnownNodes:        sortedKeys(nodes),
		KnownLinks:        links,
		ActiveControllers: ctrls,
		ManagedSwitches:   sws,
	}
}

func (c *ctrlNode) SnapshotState() []byte {
	b, _ := json.Marshal(c.st)
	return b
}

func (c *ctrlNode) RestoreState(data []byte) {
	var ns ctrlState
	if err := json.Unmarshal(data, &ns); err != nil {
		ns = freshCtrlState()
	}
	if ns.DB == nil {
		ns.DB = make(lsdb)
	}
	if ns.Pols == nil {
		ns.Pols = make(map[sim.NodeID]sim.PolicyIntent)
	}
	if ns.Sent == nil {
		ns.Sent = make(map[sim.NodeID]sentRec)
	}
	if ns.Gap < 1 {
		ns.Gap = 1
	}
	c.st = ns
	c.table = nil
	c.dirty = true
}

// ---------------------------------------------------------------------------
// EdgeTP

// Tunnel shim carried inside an IPv4 payload across legacy transit:
// magic0 magic1 | archLen | arch | fnv32a(arch||inner) | inner
func tunSum(arch, inner []byte) uint32 {
	h := fnv.New32a()
	h.Write(arch)
	h.Write(inner)
	return h.Sum32()
}

func encap(arch sim.ArchID, inner []byte) []byte {
	a := []byte(arch)
	if len(a) > 255 {
		a = a[:255]
	}
	out := make([]byte, 0, 7+len(a)+len(inner))
	out = append(out, magic0, magic1, byte(len(a)))
	out = append(out, a...)
	var sum [4]byte
	binary.BigEndian.PutUint32(sum[:], tunSum(a, inner))
	out = append(out, sum[:]...)
	return append(out, inner...)
}

func encapOverhead(arch sim.ArchID) int { return 7 + len(arch) }

func decap(b []byte) (sim.ArchID, []byte, bool) {
	if len(b) < 7 || b[0] != magic0 || b[1] != magic1 {
		return "", nil, false
	}
	n := int(b[2])
	if n == 0 || len(b) < 7+n {
		return "", nil, false
	}
	a := b[3 : 3+n]
	inner := b[7+n:]
	if tunSum(a, inner) != binary.BigEndian.Uint32(b[3+n:7+n]) {
		return "", nil, false
	}
	return sim.ArchID(a), inner, true
}

func minMTU(a, b int) int {
	res := a
	if res <= 0 || (b > 0 && b < res) {
		res = b
	}
	if res <= 0 {
		res = math.MaxInt32
	}
	return res
}

type peerPath struct {
	port    int
	legacy  bool
	capable bool
	mtu     int
}

func (a peerPath) better(b peerPath) bool {
	if a.capable != b.capable {
		return a.capable
	}
	if a.legacy != b.legacy {
		return !a.legacy
	}
	return a.mtu > b.mtu
}

type edgeTP struct {
	cfg sim.EdgeTPConfig
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	e := &edgeTP{}
	b, _ := json.Marshal(cfg) // deep copy
	if json.Unmarshal(b, &e.cfg) != nil {
		e.cfg = cfg
	}
	return e
}

func (e *edgeTP) supports(a sim.ArchID) bool {
	if a == sim.ArchIPv4 {
		return true
	}
	for _, x := range e.cfg.SupportedArchs {
		if x == a {
			return true
		}
	}
	return false
}

func (e *edgeTP) capable() bool {
	for _, x := range e.cfg.SupportedArchs {
		if x != sim.ArchIPv4 {
			return true
		}
	}
	return false
}

func (e *edgeTP) defaultArch() sim.ArchID {
	if e.cfg.DefaultArch != "" {
		return e.cfg.DefaultArch
	}
	return sim.ArchIPv4
}

func (e *edgeTP) link(port int) (sim.PeerLinkInfo, bool) {
	for _, l := range e.cfg.PeerLinks {
		if l.PeerPort == port {
			return l, true
		}
	}
	return sim.PeerLinkInfo{}, false
}

func (e *edgeTP) bestPath(dst sim.DomainID, exclude int) (peerPath, bool) {
	var best peerPath
	found := false
	consider := func(p peerPath) {
		if p.port == exclude {
			return
		}
		if !found || p.better(best) {
			best, found = p, true
		}
	}
	for _, r := range e.cfg.Routes {
		if r.DstDomain != dst {
			continue
		}
		l, ok := e.link(r.PeerPort)
		if !ok {
			continue
		}
		consider(peerPath{port: r.PeerPort, legacy: r.ViaLegacy || l.LegacyOnly, capable: r.PeerCapable, mtu: minMTU(l.MTU, r.PathMTU)})
	}
	if !found {
		for _, l := range e.cfg.PeerLinks {
			if l.PeerDomain == dst {
				consider(peerPath{port: l.PeerPort, legacy: l.LegacyOnly, capable: !l.LegacyOnly, mtu: minMTU(l.MTU, 0)})
			}
		}
	}
	return best, found
}

func (e *edgeTP) BootstrapHost(hostID sim.NodeID) sim.BootstrapInfo {
	archs := append([]sim.ArchID(nil), e.cfg.SupportedArchs...)
	if len(archs) == 0 {
		archs = []sim.ArchID{sim.ArchIPv4}
	}
	mtu := math.MaxInt32
	for _, l := range e.cfg.PeerLinks {
		mtu = minMTU(mtu, l.MTU)
	}
	for _, r := range e.cfg.Routes {
		mtu = minMTU(mtu, r.PathMTU)
	}
	if mtu == math.MaxInt32 {
		mtu = 1500
	}
	over := 0
	for _, a := range archs {
		if a != sim.ArchIPv4 && encapOverhead(a) > over {
			over = encapOverhead(a)
		}
	}
	payloadMTU := mtu - hdrBytes - over
	if payloadMTU < 0 {
		payloadMTU = 0
	}
	return sim.BootstrapInfo{
		Capable:        e.capable(),
		SupportedArchs: archs,
		DefaultArch:    e.defaultArch(),
		MaxPayloadMTU:  payloadMTU,
	}
}

func (e *edgeTP) ProbePeer(peerPort int) sim.PeerProbeResult {
	l, ok := e.link(peerPort)
	if !ok {
		return sim.PeerProbeResult{}
	}
	return sim.PeerProbeResult{PeerOK: true, LegacyOnly: l.LegacyOnly, BottleneckMTU: l.MTU}
}

func (e *edgeTP) deliver(id uint64, host sim.NodeID, arch sim.ArchID, payload []byte) []sim.EdgeAction {
	if !e.supports(arch) {
		return nil
	}
	return []sim.EdgeAction{{
		Kind: sim.EdgeDeliverHost, HostID: host, Arch: arch, PacketID: id,
		Payload: append([]byte(nil), payload...),
	}}
}

func (e *edgeTP) send(id uint64, arch sim.ArchID, srcDom sim.DomainID, srcHost sim.NodeID,
	dstDom sim.DomainID, dstHost sim.NodeID, payload []byte, inPort int) []sim.EdgeAction {
	p, ok := e.bestPath(dstDom, inPort)
	if !ok || (!p.capable && arch != sim.ArchIPv4) {
		return nil
	}
	f := sim.PeerFrame{
		PacketID:       id,
		OuterArch:      sim.ArchIPv4,
		OuterSrcDomain: srcDom,
		OuterSrcHost:   srcHost,
		OuterDstDomain: dstDom,
		OuterDstHost:   dstHost,
		HeaderBytes:    hdrBytes,
	}
	switch {
	case arch == sim.ArchIPv4:
		if !p.legacy {
			f.InnerArch = sim.ArchIPv4
		}
		f.Payload = append([]byte(nil), payload...)
	case p.legacy:
		f.Payload = encap(arch, payload)
	default:
		f.OuterArch, f.InnerArch = arch, arch
		f.Payload = append([]byte(nil), payload...)
	}
	if f.HeaderBytes+len(f.Payload) > p.mtu {
		return nil
	}
	return []sim.EdgeAction{{Kind: sim.EdgeSendPeer, PeerPort: p.port, Frame: f}}
}

func (e *edgeTP) OnHostSend(now sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID,
	dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	if arch == "" {
		arch = e.defaultArch()
	}
	if !e.supports(arch) {
		return nil
	}
	if dstDomain == e.cfg.DomainID {
		return e.deliver(pktID, dstHost, arch, payload)
	}
	return e.send(pktID, arch, e.cfg.DomainID, hostID, dstDomain, dstHost, payload, -1)
}

func (e *edgeTP) OnPeerPacket(now sim.Tick, peerPort int, frame sim.PeerFrame) []sim.EdgeAction {
	arch, payload := sim.ArchIPv4, frame.Payload
	switch {
	case frame.InnerArch != "":
		arch = frame.InnerArch
	case frame.OuterArch != "" && frame.OuterArch != sim.ArchIPv4:
		arch = frame.OuterArch
	default:
		if a, inner, ok := decap(frame.Payload); ok {
			arch, payload = a, inner
		}
	}
	if frame.OuterDstDomain == e.cfg.DomainID {
		return e.deliver(frame.PacketID, frame.OuterDstHost, arch, payload)
	}
	return e.send(frame.PacketID, arch, frame.OuterSrcDomain, frame.OuterSrcHost,
		frame.OuterDstDomain, frame.OuterDstHost, payload, peerPort)
}

func (e *edgeTP) OnInternalPacket(now sim.Tick, pkt sim.Packet) []sim.EdgeAction { return nil }

func (e *edgeTP) OnTick(now sim.Tick) []sim.EdgeAction { return nil }

func (e *edgeTP) SnapshotState() []byte {
	b, _ := json.Marshal(e.cfg)
	return b
}

func (e *edgeTP) RestoreState(data []byte) {
	var c sim.EdgeTPConfig
	if json.Unmarshal(data, &c) == nil {
		e.cfg = c
	}
}
