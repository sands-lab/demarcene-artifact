// Package candidate implements a self-stabilizing in-band link-state interior.
//
// Design summary:
//   - Switches discover live neighbors with periodic hellos (plus local link
//     state notifications) and flood link-state adverts (LSAs) stamped with the
//     simulation clock. Stamps in the future are rejected and stamps older than
//     a max age expire, so arbitrary corrupted state / phantom packets are
//     flushed within a bounded time once origins refresh their adverts.
//   - Records are bundled several per packet (floods, dumps), and any priority
//     control send on a port doubles as its keepalive, so explicit hellos are
//     only sent on otherwise quiet adjacencies. Floods are batched over
//     short aligned windows and skip every neighbor already seen holding the same version;
//     neighbors no farther from the origin (the advertising switch, or for
//     policies the setter's attached switch; ties broken by ID) are only sent
//     the record if their own copy fails to show up. Hellos carry a database
//     digest so a recovered adjacency whose sides already agree skips the
//     full dump exchange.
//   - Each LSA also lists the live controllers attached to its origin switch;
//     controllers only send cheap keepalive hellos to their attached switch, so
//     controller membership rides on the link-state database.
//   - Every switch computes hop-by-hop shortest paths over the two-way
//     verified topology; consistent databases give loop-free forwarding.
//     Data packets to unreachable destinations are dropped at the first hop.
//   - Controllers passively learn the flooded database. Policies are flooded
//     records; the highest (version, setAt, setBy) wins everywhere, giving
//     consistent compliance without external consensus.
package candidate

import (
	"encoding/binary"
	"hash/fnv"
	"sort"

	"netcompose/pkg/sim"
)

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "ss-linkstate" }

const (
	helloInterval   = 6    // hello round length
	flushInterval   = 1    // floods are batched over this many (globally aligned) ticks; 2 cost +20 stab ticks
	keepPeriod      = 3000 // established ports get a hello only if nothing else was sent
	switchDeadAfter = 7000 // > two worst-case keepalive gaps (keepPeriod+helloInterval)
	ctrlKeep        = 2000
	ctrlDeadAfter   = 5000
	ctrlRejoinGap   = 20 // a longer tick gap means we were down: hello immediately
	ctrlDumpAfter   = 30000 // > lsaRefresh+lsaJitter, so a quiet network triggers no dumps
	lsaRefresh      = 20000
	lsaJitter       = 4000
	lsaHold         = 2
	holdTicks       = 4 // how long a flood waits for an upstream neighbor's own copy
	lsaMaxAge       = 60000
	polRefresh      = 20000 // the setter refreshes its policies ...
	polTakeover     = 30000 // ... other controllers only if the setter went quiet
	polMaxAge       = 60000
	dataTTL         = 64
	ctrlTTL         = 64
	maxPolicies     = 64
	maxPolList      = 32
	farPast         = int64(-1) << 30
	sanityWindow    = int64(1) << 40

	flagTagged = uint32(1) << 31
	phaseMask  = uint32(0xff)
	flagDump   = uint32(1)

	msgHello  = 1
	msgLSA    = 2
	msgPolicy = 4
)

// ---------------------------------------------------------------------------
// Records and the shared flooded database

type lsaRec struct {
	Stamp uint64
	Nbrs  []sim.NodeID
	Ctrls []sim.NodeID
}

type polRec struct {
	Stamp     uint64
	Version   uint64
	SetAt     uint64
	SetBy     sim.NodeID
	Dest      sim.NodeID
	Preferred []sim.NodeID
	Avoid     []sim.Edge
}

type linkDB struct {
	LSAs     map[sim.NodeID]lsaRec
	Policies map[sim.NodeID]polRec
}

func newDB() linkDB {
	return linkDB{
		LSAs:     map[sim.NodeID]lsaRec{},
		Policies: map[sim.NodeID]polRec{},
	}
}

// Stamps are (tick << 8 | sub) so several originations per tick stay ordered.
func stampTick(s uint64) int64 { return int64(s >> 8) }

func stampValid(s uint64, now, maxAge int64) bool {
	t := stampTick(s)
	return t <= now && now-t <= maxAge
}

func nextStamp(now int64, prev uint64) uint64 {
	if now < 0 {
		now = 0
	}
	if prev>>8 == uint64(now) {
		if prev&0xff < 0xff {
			return prev + 1
		}
		return prev
	}
	return uint64(now) << 8
}

// expire drops records with invalid or aged stamps; reports routing-relevant change.
func (d *linkDB) expire(now int64) bool {
	changed := false
	for k, r := range d.LSAs {
		if !stampValid(r.Stamp, now, lsaMaxAge) {
			delete(d.LSAs, k)
			changed = true
		}
	}
	for k, r := range d.Policies {
		if !stampValid(r.Stamp, now, polMaxAge) || r.Dest != k {
			delete(d.Policies, k)
			changed = true
		}
	}
	return changed
}

func (d *linkDB) acceptLSA(origin sim.NodeID, r lsaRec, now int64) (accepted, changed bool) {
	if origin == "" || !stampValid(r.Stamp, now, lsaMaxAge) {
		return false, false
	}
	old, ok := d.LSAs[origin]
	if ok && r.Stamp <= old.Stamp {
		return false, false
	}
	d.LSAs[origin] = r
	return true, !ok || !sameIDs(old.Nbrs, r.Nbrs)
}

func polSameKey(a, b polRec) bool {
	return a.Version == b.Version && a.SetAt == b.SetAt && a.SetBy == b.SetBy
}

func polBetter(a, b polRec) bool {
	if a.Version != b.Version {
		return a.Version > b.Version
	}
	if a.SetAt != b.SetAt {
		return a.SetAt > b.SetAt
	}
	return a.SetBy > b.SetBy
}

func (d *linkDB) acceptPolicy(r polRec, now int64) bool {
	if r.Dest == "" || !stampValid(r.Stamp, now, polMaxAge) {
		return false
	}
	old, ok := d.Policies[r.Dest]
	switch {
	case !ok:
		if len(d.Policies) >= maxPolicies {
			return false
		}
	case polBetter(r, old):
	case polSameKey(r, old) && r.Stamp > old.Stamp:
	default:
		return false
	}
	d.Policies[r.Dest] = r
	return true
}

// buildAdj returns the two-way verified switch adjacency.
func buildAdj(lsas map[sim.NodeID]lsaRec) map[sim.NodeID]map[sim.NodeID]bool {
	adj := make(map[sim.NodeID]map[sim.NodeID]bool, len(lsas))
	for o := range lsas {
		adj[o] = map[sim.NodeID]bool{}
	}
	for o, r := range lsas {
		for _, nb := range r.Nbrs {
			if nb == o {
				continue
			}
			rr, ok := lsas[nb]
			if !ok || !containsID(rr.Nbrs, o) {
				continue
			}
			adj[o][nb] = true
		}
	}
	return adj
}

func bfs(adj map[sim.NodeID]map[sim.NodeID]bool, src sim.NodeID, avoid map[string]bool) map[sim.NodeID]int {
	dist := map[sim.NodeID]int{}
	if _, ok := adj[src]; !ok {
		return dist
	}
	dist[src] = 0
	q := []sim.NodeID{src}
	for len(q) > 0 {
		u := q[0]
		q = q[1:]
		for v := range adj[u] {
			if _, seen := dist[v]; seen {
				continue
			}
			if avoid != nil && avoid[edgeKey(u, v)] {
				continue
			}
			dist[v] = dist[u] + 1
			q = append(q, v)
		}
	}
	return dist
}

// ---------------------------------------------------------------------------
// Small helpers

func sortIDs(ids []sim.NodeID) {
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
}

func dedupIDs(ids []sim.NodeID) []sim.NodeID {
	if len(ids) < 2 {
		return ids
	}
	out := ids[:1]
	for _, x := range ids[1:] {
		if x != out[len(out)-1] {
			out = append(out, x)
		}
	}
	return out
}

func containsID(ids []sim.NodeID, x sim.NodeID) bool {
	for _, v := range ids {
		if v == x {
			return true
		}
	}
	return false
}

func sameIDs(a, b []sim.NodeID) bool {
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

func edgeKey(u, v sim.NodeID) string {
	if v < u {
		u, v = v, u
	}
	return string(u) + "\x00" + string(v)
}

func sortedKeys[V any](m map[sim.NodeID]V) []sim.NodeID {
	ks := make([]sim.NodeID, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sortIDs(ks)
	return ks
}

// ---------------------------------------------------------------------------
// Varint codec shared by the wire encoding (Packet.Meta) and state snapshots

type wbuf struct {
	b   []byte
	lim int // 0 = unbounded (snapshots)
}

func (w *wbuf) u8(v byte) { w.b = append(w.b, v) }

func (w *wbuf) uv(v uint64) {
	var t [binary.MaxVarintLen64]byte
	w.b = append(w.b, t[:binary.PutUvarint(t[:], v)]...)
}

func (w *wbuf) sv(v int64) {
	var t [binary.MaxVarintLen64]byte
	w.b = append(w.b, t[:binary.PutVarint(t[:], v)]...)
}

// stamp writes (tick<<1 | hasSub) and the sub-tick byte only when nonzero,
// saving a byte per record over the raw (tick<<8 | sub) stamp.
func (w *wbuf) stamp(s uint64) {
	if sub := s & 0xff; sub != 0 {
		w.uv((s>>8)<<1 | 1)
		w.u8(byte(sub))
		return
	}
	w.uv((s >> 8) << 1)
}

func (w *wbuf) id(s sim.NodeID) {
	str := string(s)
	if len(str) > 255 {
		str = str[:255]
	}
	w.b = append(w.b, byte(len(str)))
	w.b = append(w.b, str...)
}

func (w *wbuf) room(n int) bool { return w.lim == 0 || len(w.b)+n <= w.lim }

// ids writes a counted ID list, reserving `reserve` trailing bytes.
func (w *wbuf) ids(list []sim.NodeID, max, reserve int) {
	pos := len(w.b)
	w.u8(0)
	n := 0
	for _, x := range list {
		if n == max || len(x) > 255 || !w.room(1+len(x)+reserve) {
			break
		}
		w.id(x)
		n++
	}
	w.b[pos] = byte(n)
}

type rbuf struct {
	b  []byte
	ok bool
}

func (r *rbuf) u8() byte {
	if !r.ok || len(r.b) < 1 {
		r.ok = false
		return 0
	}
	v := r.b[0]
	r.b = r.b[1:]
	return v
}

func (r *rbuf) uv() uint64 {
	if !r.ok {
		return 0
	}
	v, n := binary.Uvarint(r.b)
	if n <= 0 {
		r.ok = false
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *rbuf) sv() int64 {
	if !r.ok {
		return 0
	}
	v, n := binary.Varint(r.b)
	if n <= 0 {
		r.ok = false
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *rbuf) stamp() uint64 {
	v := r.uv()
	s := (v >> 1) << 8
	if v&1 != 0 {
		s |= uint64(r.u8())
	}
	return s
}

func (r *rbuf) id() sim.NodeID {
	n := int(r.u8())
	if !r.ok || len(r.b) < n {
		r.ok = false
		return ""
	}
	s := string(r.b[:n])
	r.b = r.b[n:]
	return sim.NodeID(s)
}

func (r *rbuf) ids() []sim.NodeID {
	var out []sim.NodeID
	n := int(r.u8())
	for i := 0; i < n && r.ok; i++ {
		out = append(out, r.id())
	}
	return out
}

func normIDs(ids []sim.NodeID) []sim.NodeID {
	sortIDs(ids)
	return dedupIDs(ids)
}

type msg struct {
	typ  byte
	id   sim.NodeID
	flag byte
	dig  uint32
	lsa  lsaRec
	pol  polRec
}

func (w *wbuf) lsa(origin sim.NodeID, r lsaRec) {
	w.stamp(r.Stamp)
	w.id(origin)
	w.ids(r.Nbrs, 255, 1)
	w.ids(r.Ctrls, 255, 0)
}

func (r *rbuf) lsa() (sim.NodeID, lsaRec) {
	var l lsaRec
	l.Stamp = r.stamp()
	id := r.id()
	l.Nbrs = normIDs(r.ids())
	l.Ctrls = normIDs(r.ids())
	return id, l
}

func (w *wbuf) pol(p polRec) {
	w.stamp(p.Stamp)
	w.uv(p.Version)
	w.uv(p.SetAt)
	w.id(p.SetBy)
	w.id(p.Dest)
	w.ids(p.Preferred, maxPolList, 1)
	pos := len(w.b)
	w.u8(0)
	n := 0
	for _, e := range p.Avoid {
		if n == maxPolList || len(e.U) > 255 || len(e.V) > 255 || !w.room(2+len(e.U)+len(e.V)) {
			break
		}
		w.id(e.U)
		w.id(e.V)
		n++
	}
	w.b[pos] = byte(n)
}

func (r *rbuf) pol() polRec {
	var p polRec
	p.Stamp = r.stamp()
	p.Version = r.uv()
	p.SetAt = r.uv()
	p.SetBy = r.id()
	p.Dest = r.id()
	p.Preferred = r.ids()
	na := int(r.u8())
	for i := 0; i < na && r.ok; i++ {
		u := r.id()
		v := r.id()
		p.Avoid = append(p.Avoid, sim.Edge{U: u, V: v})
	}
	return p
}

// db snapshots the database; LSA node names are interned into a table and
// referenced by index to keep the state footprint small.
func (w *wbuf) db(d linkDB) {
	var tab []sim.NodeID
	for k, r := range d.LSAs {
		tab = append(tab, k)
		tab = append(tab, r.Nbrs...)
		tab = append(tab, r.Ctrls...)
	}
	tab = normIDs(tab)
	ref := make(map[sim.NodeID]uint64, len(tab))
	w.uv(uint64(len(tab)))
	for i, x := range tab {
		ref[x] = uint64(i)
		w.id(x)
	}
	refs := func(list []sim.NodeID) {
		w.uv(uint64(len(list)))
		for _, x := range list {
			w.uv(ref[x])
		}
	}
	w.uv(uint64(len(d.LSAs)))
	for _, k := range sortedKeys(d.LSAs) {
		r := d.LSAs[k]
		w.stamp(r.Stamp)
		w.uv(ref[k])
		refs(r.Nbrs)
		refs(r.Ctrls)
	}
	w.uv(uint64(len(d.Policies)))
	for _, k := range sortedKeys(d.Policies) {
		w.pol(d.Policies[k])
	}
}

func (r *rbuf) db() linkDB {
	d := newDB()
	var tab []sim.NodeID
	for n := r.uv(); n > 0 && r.ok; n-- {
		tab = append(tab, r.id())
	}
	ref := func() sim.NodeID {
		i := r.uv()
		if i >= uint64(len(tab)) {
			r.ok = false
			return ""
		}
		return tab[i]
	}
	refs := func() []sim.NodeID {
		var out []sim.NodeID
		for n := r.uv(); n > 0 && r.ok; n-- {
			out = append(out, ref())
		}
		return normIDs(out)
	}
	for n := r.uv(); n > 0 && r.ok; n-- {
		var l lsaRec
		l.Stamp = r.stamp()
		id := ref()
		l.Nbrs = refs()
		l.Ctrls = refs()
		if r.ok {
			d.LSAs[id] = l
		}
	}
	for n := r.uv(); n > 0 && r.ok; n-- {
		p := r.pol()
		if r.ok && len(d.Policies) < maxPolicies {
			d.Policies[p.Dest] = p
		}
	}
	return d
}

// digest summarizes the database so a new adjacency whose two sides already
// agree can skip the full dump exchange.
func (d *linkDB) digest() uint32 {
	w := &wbuf{}
	for _, k := range sortedKeys(d.LSAs) {
		r := d.LSAs[k]
		w.id(k)
		w.uv(r.Stamp)
		w.ids(r.Nbrs, 255, 0)
		w.ids(r.Ctrls, 255, 0)
	}
	for _, k := range sortedKeys(d.Policies) {
		w.pol(d.Policies[k])
	}
	h := fnv.New32a()
	h.Write(w.b)
	return h.Sum32()
}

func encHello(id sim.NodeID, flag byte, dig uint32) []byte {
	w := &wbuf{lim: sim.MaxMetaBytes}
	w.u8(msgHello)
	w.id(id)
	w.u8(flag)
	w.b = append(w.b, byte(dig>>24), byte(dig>>16), byte(dig>>8), byte(dig))
	return w.b
}

// Hello flag bits.
const (
	helloDumpReq = 1 // sender's database is (nearly) empty: send a full dump
	helloAck     = 2 // sender already has the receiver alive (no reply needed)
)

// helloMatches reports whether ms carries a hello from a neighbor whose
// database digest equals dig and which does not request a dump.
func helloMatches(ms []msg, dig uint32) bool {
	for _, m := range ms {
		if m.typ == msgHello && m.flag&helloDumpReq == 0 && m.dig == dig {
			return true
		}
	}
	return false
}

func encLSA(origin sim.NodeID, r lsaRec) []byte {
	w := &wbuf{lim: sim.MaxMetaBytes}
	w.u8(msgLSA)
	w.lsa(origin, r)
	return w.b
}

func encPolicy(p polRec) []byte {
	w := &wbuf{lim: sim.MaxMetaBytes}
	w.u8(msgPolicy)
	w.pol(p)
	return w.b
}

// pack concatenates encoded records into as few Meta payloads as fit.
func pack(recs [][]byte) [][]byte {
	var out [][]byte
	var cur []byte
	for _, r := range recs {
		if len(cur) > 0 && len(cur)+len(r) > sim.MaxMetaBytes {
			out = append(out, cur)
			cur = nil
		}
		cur = append(cur, r...)
	}
	if len(cur) > 0 {
		out = append(out, cur)
	}
	return out
}

// decodeMsgs parses a Meta payload holding one or more concatenated records.
func decodeMsgs(b []byte) ([]msg, bool) {
	r := &rbuf{b: b, ok: true}
	var ms []msg
	for r.ok && len(r.b) > 0 {
		var m msg
		m.typ = r.u8()
		switch m.typ {
		case msgHello:
			m.id = r.id()
			m.flag = r.u8()
			if len(r.b) < 4 {
				r.ok = false
				break
			}
			m.dig = binary.BigEndian.Uint32(r.b)
			r.b = r.b[4:]
		case msgLSA:
			m.id, m.lsa = r.lsa()
		case msgPolicy:
			m.pol = r.pol()
		default:
			return nil, false
		}
		ms = append(ms, m)
	}
	return ms, r.ok && len(ms) > 0
}

// ---------------------------------------------------------------------------
// Switch

// pend is a database record awaiting the per-tick batched flood.
type pend struct {
	Kind byte // msgLSA or msgPolicy
	Key  sim.NodeID
	Skip  uint64 // port-index bitmask of neighbors known to hold this version
	Hold  uint64 // ports expected to get it from their own upstream ...
	Until int64  // ... unless still unheard at this tick
}

func portBit(i int) uint64 {
	if i < 0 || i >= 64 {
		return 0
	}
	return uint64(1) << uint(i)
}

type switchState struct {
	PortUp    []bool
	LastHeard []int64
	LastTx    []int64 // last priority control send per port (keepalive suppression)
	Alive     []bool
	DumpTo    []bool // ports owed a full database dump at the next flush
	Reply     []bool   // ports owed a hello reply at the next flush
	ReplyDig  []uint32 // digest to echo in that reply (0 = our current one)
	LastHello int64
	HelloRnd  int64
	Pend      []pend
	DB        linkDB
}

type switchNode struct {
	cfg    sim.SwitchConfig
	idx    map[int]int
	jitter int64
	st     switchState

	// Derived routing caches (recomputed from st on demand).
	adj   map[sim.NodeID]map[sim.NodeID]bool
	dists map[string]map[sim.NodeID]int
}

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	cfg.Ports = append([]sim.PortInfo(nil), cfg.Ports...)
	s := &switchNode{cfg: cfg, idx: make(map[int]int, len(cfg.Ports))}
	for i, p := range cfg.Ports {
		s.idx[p.Port] = i
	}
	h := fnv.New32a()
	h.Write([]byte(cfg.ID))
	s.jitter = int64(h.Sum32() % lsaJitter)
	s.st = s.freshState()
	return s
}

func (s *switchNode) freshState() switchState {
	n := len(s.cfg.Ports)
	st := switchState{
		PortUp:    make([]bool, n),
		LastHeard: make([]int64, n),
		LastTx:    make([]int64, n),
		Alive:     make([]bool, n),
		DumpTo:    make([]bool, n),
		Reply:     make([]bool, n),
		ReplyDig:  make([]uint32, n),
		LastHello: farPast,
		DB:        newDB(),
	}
	for i, p := range s.cfg.Ports {
		st.PortUp[i] = p.Up
		st.LastHeard[i] = -1
		st.LastTx[i] = -1 // never sent (encodes in one snapshot byte)
	}
	return st
}

func (s *switchNode) SnapshotState() []byte {
	w := &wbuf{}
	w.uv(uint64(len(s.st.PortUp)))
	for i := range s.st.PortUp {
		var f byte
		if s.st.PortUp[i] {
			f |= 1
		}
		if s.st.Alive[i] {
			f |= 2
		}
		if s.st.DumpTo[i] {
			f |= 4
		}
		if s.st.Reply[i] {
			f |= 8
		}
		w.u8(f)
		w.sv(s.st.LastHeard[i])
		w.sv(s.st.LastTx[i])
		w.uv(uint64(s.st.ReplyDig[i]))
	}
	w.sv(s.st.LastHello)
	w.sv(s.st.HelloRnd)
	w.uv(uint64(len(s.st.Pend)))
	for _, q := range s.st.Pend {
		w.u8(q.Kind)
		w.id(q.Key)
		w.uv(q.Skip)
		w.uv(q.Hold)
		w.sv(q.Until)
	}
	w.db(s.st.DB)
	return w.b
}

func (s *switchNode) RestoreState(data []byte) {
	n := len(s.cfg.Ports)
	r := &rbuf{b: data, ok: true}
	st := switchState{PortUp: make([]bool, n), LastHeard: make([]int64, n), LastTx: make([]int64, n), Alive: make([]bool, n), DumpTo: make([]bool, n), Reply: make([]bool, n), ReplyDig: make([]uint32, n)}
	if r.uv() != uint64(n) {
		r.ok = false
	}
	for i := 0; i < n && r.ok; i++ {
		f := r.u8()
		st.PortUp[i] = f&1 != 0
		st.Alive[i] = f&2 != 0
		st.DumpTo[i] = f&4 != 0
		st.Reply[i] = f&8 != 0
		st.LastHeard[i] = r.sv()
		st.LastTx[i] = r.sv()
		st.ReplyDig[i] = uint32(r.uv())
	}
	st.LastHello = r.sv()
	st.HelloRnd = r.sv()
	for k := r.uv(); k > 0 && r.ok; k-- {
		q := pend{Kind: r.u8(), Key: r.id(), Skip: r.uv(), Hold: r.uv(), Until: r.sv()}
		if r.ok && len(st.Pend) < 2*maxPolicies+1024 {
			st.Pend = append(st.Pend, q)
		}
	}
	st.DB = r.db()
	if !r.ok {
		st = s.freshState()
	}
	s.st = st
	s.invalidate()
}

func (s *switchNode) StateBytes() int { return len(s.SnapshotState()) }

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	return nil
}

func (s *switchNode) invalidate() {
	s.adj = nil
	s.dists = nil
}

func (s *switchNode) portIdx(port int) int {
	if i, ok := s.idx[port]; ok {
		return i
	}
	return -1
}

func (s *switchNode) deadAfter(p sim.PortInfo) int64 {
	if p.IsCtrl {
		return ctrlDeadAfter
	}
	return switchDeadAfter
}

func (s *switchNode) helloFlag(i int) byte {
	var f byte
	if len(s.st.DB.LSAs) <= 1 {
		f |= helloDumpReq // our database is (nearly) empty: ask neighbors for a dump
	}
	if s.st.Alive[i] {
		f |= helloAck
	}
	return f
}

func (s *switchNode) ctrlPkt(dst sim.NodeID, meta []byte, prio uint8, flags uint32) sim.Packet {
	return sim.Packet{
		Kind:     sim.PacketControl,
		Priority: prio,
		Src:      s.cfg.ID,
		Dst:      dst,
		TTL:      ctrlTTL,
		Flags:    flags,
		Meta:     append([]byte(nil), meta...),
	}
}

// helloMsg encodes a hello for port i carrying dig (0 = our current digest).
func (s *switchNode) helloMsg(i int, dig uint32) []byte {
	if dig == 0 {
		dig = s.st.DB.digest()
	}
	return encHello(s.cfg.ID, s.helloFlag(i), dig)
}

func (s *switchNode) helloAction(i int, dig uint32) sim.EmitAction {
	p := s.cfg.Ports[i]
	return sim.EmitAction{OutPort: p.Port, Packet: s.ctrlPkt(p.Neighbor, s.helloMsg(i, dig), 1, 0)}
}

func (s *switchNode) sanitize(now int64) {
	for i, lh := range s.st.LastHeard {
		if lh > now || lh < -1 {
			s.st.LastHeard[i] = -1
		}
		if s.st.LastTx[i] > now {
			s.st.LastTx[i] = -1
		}
	}
	if s.st.LastHello > now || s.st.LastHello < now-sanityWindow {
		s.st.LastHello = now - helloInterval
	}
	if s.st.DB.expire(now) {
		s.invalidate()
	}
}

// ownAdj returns the live neighbor switches and attached controllers.
func (s *switchNode) ownAdj() (nbrs, ctrls []sim.NodeID) {
	for i, p := range s.cfg.Ports {
		if !s.st.Alive[i] || p.Neighbor == s.cfg.ID {
			continue
		}
		if p.IsCtrl {
			ctrls = append(ctrls, p.Neighbor)
		} else {
			nbrs = append(nbrs, p.Neighbor)
		}
	}
	return normIDs(nbrs), normIDs(ctrls)
}

// refreshOwn originates our LSA when adjacencies changed or it is due for refresh.
func (s *switchNode) refreshOwn(now int64) {
	nb, cs := s.ownAdj()
	old, ok := s.st.DB.LSAs[s.cfg.ID]
	same := ok && sameIDs(old.Nbrs, nb) && sameIDs(old.Ctrls, cs)
	if same && stampValid(old.Stamp, now, lsaRefresh+s.jitter-1) {
		return
	}
	if ok && stampValid(old.Stamp, now, lsaHold-1) {
		return // hold-down; OnTick retries next tick
	}
	s.originate(now, nextStamp(now, old.Stamp))
}

func (s *switchNode) originate(now int64, stamp uint64) {
	nb, cs := s.ownAdj()
	s.st.DB.LSAs[s.cfg.ID] = lsaRec{Stamp: stamp, Nbrs: nb, Ctrls: cs}
	s.invalidate()
	s.enqueue(now, msgLSA, s.cfg.ID, -1)
}

// enqueue schedules a new database record version for the next batched
// flood, skipping the port it arrived on (-1 = none).
func (s *switchNode) enqueue(now int64, kind byte, key sim.NodeID, from int) {
	q := pend{Kind: kind, Key: key, Skip: portBit(from)}
	origin := key
	if kind == msgPolicy {
		origin = s.ctrlHome(s.st.DB.Policies[key].SetBy) // policies spread from the setter's switch
	}
	if origin != "" {
		q.Hold, q.Until = s.holdPorts(origin), now+holdTicks
	}
	for j := range s.st.Pend {
		if s.st.Pend[j].Kind == kind && s.st.Pend[j].Key == key {
			s.st.Pend[j] = q // earlier skippers only hold the older version
			return
		}
	}
	s.st.Pend = append(s.st.Pend, q)
}

// holdPorts returns the switch neighbors that normally get origin's advert
// from someone else: those closer to origin, and equally close ones with a
// smaller ID (which send it to us instead). Lateral floods thus cross an
// edge once rather than twice.
func (s *switchNode) holdPorts(origin sim.NodeID) uint64 {
	d := s.distTo("F|"+string(origin), origin, nil)
	ds, ok := d[s.cfg.ID]
	if !ok {
		return 0
	}
	var m uint64
	for i, p := range s.cfg.Ports {
		if p.IsCtrl || !s.st.Alive[i] {
			continue
		}
		if dn, ok := d[p.Neighbor]; ok && (dn < ds || (dn == ds && p.Neighbor < s.cfg.ID)) {
			m |= portBit(i)
		}
	}
	return m
}

// ctrlHome returns the switch that advertises controller c as attached.
func (s *switchNode) ctrlHome(c sim.NodeID) sim.NodeID {
	if c == "" {
		return ""
	}
	for _, id := range sortedKeys(s.st.DB.LSAs) {
		if containsID(s.st.DB.LSAs[id].Ctrls, c) {
			return id
		}
	}
	return ""
}

// heard notes that the neighbor on port i already holds the pending version.
func (s *switchNode) heard(kind byte, key sim.NodeID, i int) {
	for j := range s.st.Pend {
		if q := &s.st.Pend[j]; q.Kind == kind && q.Key == key {
			q.Skip |= portBit(i)
			return
		}
	}
}

// flush sends all queued records, bundled into as few packets per port as
// fit; ports owed a dump get the full database instead. Owed hello replies
// ride in front of the batch (or go alone ahead of a dump). Records stay
// queued only for held ports whose neighbor's own copy is still unheard.
func (s *switchNode) flush(n int64) []sim.EmitAction {
	var out []sim.EmitAction
	for i, p := range s.cfg.Ports {
		b := portBit(i)
		alive := s.st.Alive[i]
		reply, rdig := s.st.Reply[i], s.st.ReplyDig[i]
		s.st.Reply[i], s.st.ReplyDig[i] = false, 0
		dump := s.st.DumpTo[i]
		s.st.DumpTo[i] = false
		var recs [][]byte
		if reply && alive && !dump {
			recs = append(recs, s.helloMsg(i, rdig))
		}
		for j := range s.st.Pend {
			q := &s.st.Pend[j]
			if q.Skip&b != 0 {
				continue
			}
			if alive && !dump && q.Hold&b != 0 && n < q.Until && q.Until <= n+holdTicks {
				continue // the neighbor should get it from its own upstream
			}
			q.Skip |= b
			if !alive || dump {
				continue
			}
			if q.Kind == msgLSA {
				if r, ok := s.st.DB.LSAs[q.Key]; ok {
					recs = append(recs, encLSA(q.Key, r))
				}
			} else if r, ok := s.st.DB.Policies[q.Key]; ok {
				recs = append(recs, encPolicy(r))
			}
		}
		if !alive {
			continue
		}
		if dump {
			var pre [][]byte
			if reply {
				pre = append(pre, s.helloMsg(i, rdig)) // the reply rides in the dump
			}
			out = append(out, s.dump(i, pre)...)
			continue
		}
		for _, m := range pack(recs) {
			out = append(out, sim.EmitAction{OutPort: p.Port, Packet: s.ctrlPkt(p.Neighbor, m, 1, 0)})
		}
	}
	keep := s.st.Pend[:0]
	for _, q := range s.st.Pend {
		if q.Hold&^q.Skip != 0 {
			keep = append(keep, q)
		}
	}
	s.st.Pend = keep
	return out
}

// dump sends the whole database to one port after the given leading
// records, bundled into few packets.
func (s *switchNode) dump(i int, recs [][]byte) []sim.EmitAction {
	p := s.cfg.Ports[i]
	for _, id := range sortedKeys(s.st.DB.LSAs) {
		recs = append(recs, encLSA(id, s.st.DB.LSAs[id]))
	}
	for _, d := range sortedKeys(s.st.DB.Policies) {
		recs = append(recs, encPolicy(s.st.DB.Policies[d]))
	}
	var out []sim.EmitAction
	for _, m := range pack(recs) {
		out = append(out, sim.EmitAction{OutPort: p.Port, Packet: s.ctrlPkt(p.Neighbor, m, 0, flagDump)})
	}
	return out
}

// mark records priority control sends; they double as keepalives.
func (s *switchNode) mark(now int64, out []sim.EmitAction) []sim.EmitAction {
	for _, a := range out {
		if a.DeliverLocal || a.Packet.Priority != 1 {
			continue
		}
		if i := s.portIdx(a.OutPort); i >= 0 {
			s.st.LastTx[i] = now
		}
	}
	return out
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	n := int64(now)
	i := s.portIdx(inPort)
	if pkt.Kind == sim.PacketData {
		if i >= 0 && s.st.Alive[i] {
			s.st.LastHeard[i] = n // data traffic also proves the adjacency alive
		}
		return s.forwardData(n, pkt)
	}
	if i < 0 || pkt.Kind != sim.PacketControl {
		return nil
	}
	ms, ok := decodeMsgs(pkt.Meta)
	if !ok {
		return nil
	}
	p := s.cfg.Ports[i]
	s.st.PortUp[i] = true
	s.st.LastHeard[i] = n
	// Digests are compared before our own LSA changes for a new adjacency.
	var dig uint32
	for _, m := range ms {
		if m.typ == msgHello {
			dig = s.st.DB.digest()
			break
		}
	}
	if !s.st.Alive[i] {
		s.st.Alive[i] = true
		// Skip the dump when the neighbor's hello shows an identical database.
		s.st.DumpTo[i] = !helloMatches(ms, dig)
		s.refreshOwn(n)
	}
	for _, m := range ms {
		switch m.typ {
		case msgHello:
			if m.flag&helloDumpReq != 0 {
				s.st.DumpTo[i] = true
			}
			if m.flag&helloAck == 0 && !p.IsCtrl {
				// The neighbor does not see us yet: answer in the next flush.
				// If our databases matched, echo that digest so the neighbor
				// skips the dump unless its database changed meanwhile.
				s.st.Reply[i] = true
				s.st.ReplyDig[i] = 0
				if m.flag&helloDumpReq == 0 && m.dig == dig {
					s.st.ReplyDig[i] = dig
				}
			}
		case msgLSA:
			if m.id == s.cfg.ID {
				own := s.st.DB.LSAs[s.cfg.ID]
				newer := m.lsa.Stamp > own.Stamp || (m.lsa.Stamp == own.Stamp && !(sameIDs(m.lsa.Nbrs, own.Nbrs) && sameIDs(m.lsa.Ctrls, own.Ctrls)))
				if newer && stampTick(m.lsa.Stamp) <= n {
					// A stale/phantom copy of our own advert claims to be newer: supersede it.
					s.originate(n, m.lsa.Stamp+1)
				} else if m.lsa.Stamp == own.Stamp {
					s.heard(msgLSA, m.id, i)
				}
				continue
			}
			acc, chg := s.st.DB.acceptLSA(m.id, m.lsa, n)
			if chg {
				s.invalidate()
			}
			if acc {
				s.enqueue(n, msgLSA, m.id, i)
			} else if s.st.DB.LSAs[m.id].Stamp == m.lsa.Stamp {
				s.heard(msgLSA, m.id, i)
			}
		case msgPolicy:
			if s.st.DB.acceptPolicy(m.pol, n) {
				s.invalidate()
				s.enqueue(n, msgPolicy, m.pol.Dest, i)
			} else if old, ok := s.st.DB.Policies[m.pol.Dest]; ok && polSameKey(old, m.pol) && old.Stamp == m.pol.Stamp {
				s.heard(msgPolicy, m.pol.Dest, i)
			}
		}
	}
	return nil
}

func (s *switchNode) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	n := int64(now)
	i := s.portIdx(port)
	if i < 0 {
		return nil
	}
	s.st.PortUp[i] = up
	if !up {
		s.st.LastHeard[i] = -1
		if s.st.Alive[i] {
			s.st.Alive[i] = false
			s.refreshOwn(n)
		}
		return nil
	}
	if s.cfg.Ports[i].IsCtrl || s.st.LastTx[i] == n {
		return nil // controllers announce themselves; one hello per tick is enough
	}
	return s.mark(n, []sim.EmitAction{s.helloAction(i, 0)})
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	n := int64(now)
	s.sanitize(n)
	for i, p := range s.cfg.Ports {
		if s.st.Alive[i] {
			lh := s.st.LastHeard[i]
			if lh < 0 || n-lh > s.deadAfter(p) {
				s.st.Alive[i] = false
			}
		}
	}
	s.refreshOwn(n)
	var out []sim.EmitAction
	if n%flushInterval == 0 {
		// Waiting a little longer lets more neighbors' copies arrive first,
		// so fewer ports still need the record.
		out = s.mark(n, s.flush(n)) // batched floods also serve as keepalives below
	}
	if n-s.st.LastHello >= helloInterval {
		s.st.LastHello = n
		s.st.HelloRnd = (s.st.HelloRnd + 1) % 64
		r := s.st.HelloRnd
		for i, p := range s.cfg.Ports {
			if p.IsCtrl || s.st.LastTx[i] == n {
				continue // already sent something this tick (e.g. a link-up hello)
			}
			switch {
			case s.st.Alive[i]:
				if n-s.st.LastTx[i] < keepPeriod {
					continue // recent control traffic already served as keepalive
				}
			case s.st.PortUp[i]:
				if r%32 != 1 {
					continue // slow probe of silent up ports
				}
			default:
				if r != 1 {
					continue // rare probe of ports believed down (in case that belief is corrupted)
				}
			}
			out = append(out, s.mark(n, []sim.EmitAction{s.helloAction(i, 0)})...)
		}
	}
	return out
}

func (s *switchNode) distTo(key string, target sim.NodeID, avoid map[string]bool) map[sim.NodeID]int {
	if s.adj == nil || s.dists == nil {
		s.adj = buildAdj(s.st.DB.LSAs)
		s.dists = map[string]map[sim.NodeID]int{}
	}
	if d, ok := s.dists[key]; ok {
		return d
	}
	d := bfs(s.adj, target, avoid)
	s.dists[key] = d
	return d
}

func avoidSet(p polRec) map[string]bool {
	if len(p.Avoid) == 0 {
		return nil
	}
	m := make(map[string]bool, len(p.Avoid))
	for _, e := range p.Avoid {
		m[edgeKey(e.U, e.V)] = true
	}
	return m
}

// nextHop picks a live port strictly closer to target. When the policy's
// avoid-set still leaves us connected to target, the pruned graph is used.
func (s *switchNode) nextHop(target, dst sim.NodeID, avoid map[string]bool) (int, bool) {
	self := s.cfg.ID
	d := s.distTo("F|"+string(target), target, nil)
	if len(avoid) > 0 {
		dp := s.distTo("P|"+string(dst)+"|"+string(target), target, avoid)
		if _, ok := dp[self]; ok {
			d = dp
		} else {
			avoid = nil
		}
	}
	ds, ok := d[self]
	if !ok || ds == 0 {
		return 0, false
	}
	nbrs := s.adj[self]
	for i, p := range s.cfg.Ports {
		if p.IsCtrl || !s.st.Alive[i] || !nbrs[p.Neighbor] {
			continue
		}
		if dn, ok := d[p.Neighbor]; !ok || dn != ds-1 {
			continue
		}
		if avoid != nil && avoid[edgeKey(self, p.Neighbor)] {
			continue
		}
		return p.Port, true
	}
	return 0, false
}

func (s *switchNode) forwardData(n int64, pkt sim.Packet) []sim.EmitAction {
	self := s.cfg.ID
	if pkt.Dst == self {
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
	}
	if pkt.Flags&flagTagged == 0 {
		pkt.Flags = flagTagged
		pkt.TTL = dataTTL
	} else {
		pkt.TTL--
		if pkt.TTL <= 0 {
			return nil
		}
	}
	phase := int(pkt.Flags & phaseMask)
	var pref []sim.NodeID
	var avoid map[string]bool
	if pol, ok := s.st.DB.Policies[pkt.Dst]; ok && stampValid(pol.Stamp, n, polMaxAge) {
		pref = pol.Preferred
		avoid = avoidSet(pol)
	}
	// Waypoints are visited in order; reached or unreachable ones are skipped.
	target := pkt.Dst
	for phase < len(pref) {
		w := pref[phase]
		if w != self {
			if _, ok := s.distTo("F|"+string(w), w, nil)[self]; ok {
				target = w
				break
			}
		}
		phase++
	}
	port, ok := s.nextHop(target, pkt.Dst, avoid)
	if !ok {
		return nil
	}
	pkt.Flags = flagTagged | (uint32(phase) & phaseMask)
	pkt.Priority = 0
	if i := s.portIdx(port); i >= 0 {
		s.st.LastTx[i] = n // the neighbor counts forwarded data as a keepalive
	}
	return []sim.EmitAction{{OutPort: port, Packet: pkt}}
}

// ---------------------------------------------------------------------------
// Controller

type ctrlState struct {
	Now       int64
	LastHello int64
	LastRx    int64
	DumpReq   bool
	DB        linkDB
}

type ctrlNode struct {
	cfg sim.ControllerConfig
	st  ctrlState
}

func freshCtrlState() ctrlState {
	return ctrlState{LastHello: farPast, LastRx: farPast, DB: newDB()}
}

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &ctrlNode{cfg: cfg, st: freshCtrlState()}
}

func (c *ctrlNode) SnapshotState() []byte {
	w := &wbuf{}
	w.sv(c.st.Now)
	w.sv(c.st.LastHello)
	w.sv(c.st.LastRx)
	var q byte
	if c.st.DumpReq {
		q = 1
	}
	w.u8(q)
	w.db(c.st.DB)
	return w.b
}

func (c *ctrlNode) RestoreState(data []byte) {
	r := &rbuf{b: data, ok: true}
	var st ctrlState
	st.Now = r.sv()
	st.LastHello = r.sv()
	st.LastRx = r.sv()
	st.DumpReq = r.u8() != 0
	st.DB = r.db()
	if !r.ok {
		st = freshCtrlState()
	}
	c.st = st
}

func (c *ctrlNode) emit(meta []byte) sim.EmitAction {
	return sim.EmitAction{OutPort: 0, Packet: sim.Packet{
		Kind:     sim.PacketControl,
		Priority: 1,
		Src:      c.cfg.ID,
		Dst:      c.cfg.AttachedSwitch,
		TTL:      ctrlTTL,
		Meta:     meta,
	}}
}

func (c *ctrlNode) OnTick(now sim.Tick) []sim.EmitAction {
	n := int64(now)
	if n < c.st.Now || n-c.st.Now > 3 {
		c.st.DumpReq = true // we were down (or our clock is corrupted): resync
		if n < c.st.Now || n-c.st.Now > ctrlRejoinGap {
			c.st.LastHello = farPast // announce ourselves right away
		}
	}
	c.st.Now = n
	if c.st.LastHello > n || c.st.LastHello < n-sanityWindow {
		c.st.LastHello = n - ctrlKeep
	}
	if c.st.LastRx > n || c.st.LastRx < n-sanityWindow {
		c.st.LastRx = farPast
	}
	c.st.DB.expire(n)
	var out []sim.EmitAction
	if n-c.st.LastHello >= ctrlKeep {
		c.st.LastHello = n
		var flag byte
		if _, ok := c.st.DB.LSAs[c.cfg.AttachedSwitch]; !ok || c.st.DumpReq || n-c.st.LastRx > ctrlDumpAfter {
			flag = 1 // ask the attached switch for a full database dump
		}
		out = append(out, c.emit(encHello(c.cfg.ID, flag, c.st.DB.digest())))
	}
	var recs [][]byte
	for _, d := range sortedKeys(c.st.DB.Policies) {
		p := c.st.DB.Policies[d]
		if age := n - stampTick(p.Stamp); age >= polTakeover || (age >= polRefresh && p.SetBy == c.cfg.ID) {
			p.Stamp = nextStamp(n, p.Stamp)
			c.st.DB.Policies[d] = p
			recs = append(recs, encPolicy(p))
		}
	}
	for _, m := range pack(recs) {
		out = append(out, c.emit(m))
	}
	return out
}

func (c *ctrlNode) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	n := int64(now)
	c.st.Now = n
	if pkt.Kind != sim.PacketControl {
		return nil
	}
	ms, ok := decodeMsgs(pkt.Meta)
	if !ok {
		return nil
	}
	c.st.LastRx = n
	if pkt.Flags&flagDump != 0 {
		c.st.DumpReq = false
	}
	for _, m := range ms {
		switch m.typ {
		case msgLSA:
			c.st.DB.acceptLSA(m.id, m.lsa, n)
		case msgPolicy:
			c.st.DB.acceptPolicy(m.pol, n)
		}
	}
	return nil
}

func (c *ctrlNode) SetPolicy(now sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	n := int64(now)
	c.st.Now = n
	if policy.Dest == "" {
		return nil
	}
	setAt := uint64(0)
	if n > 0 {
		setAt = uint64(n)
	}
	rec := polRec{Version: policy.Version, SetAt: setAt, SetBy: c.cfg.ID, Dest: policy.Dest}
	for _, w := range policy.Preferred {
		if len(rec.Preferred) < maxPolList {
			rec.Preferred = append(rec.Preferred, w)
		}
	}
	for _, e := range policy.AvoidLinks {
		if len(rec.Avoid) < maxPolList {
			rec.Avoid = append(rec.Avoid, e)
		}
	}
	old, ok := c.st.DB.Policies[policy.Dest]
	if ok && polBetter(old, rec) && stampValid(old.Stamp, n, polMaxAge) {
		return nil
	}
	rec.Stamp = nextStamp(n, old.Stamp)
	c.st.DB.Policies[policy.Dest] = rec
	return []sim.EmitAction{c.emit(encPolicy(rec))}
}

func (c *ctrlNode) LiveView() sim.ControllerView {
	n := c.st.Now
	lsas := make(map[sim.NodeID]lsaRec, len(c.st.DB.LSAs))
	for id, r := range c.st.DB.LSAs {
		if stampValid(r.Stamp, n, lsaMaxAge) {
			lsas[id] = r
		}
	}
	adj := buildAdj(lsas)
	reach := bfs(adj, c.cfg.AttachedSwitch, nil)
	v := sim.ControllerView{
		KnownNodes:        make([]sim.NodeID, 0, len(reach)),
		KnownLinks:        []sim.Edge{},
		ActiveControllers: []sim.NodeID{c.cfg.ID},
	}
	for id := range reach {
		v.KnownNodes = append(v.KnownNodes, id)
		v.ActiveControllers = append(v.ActiveControllers, lsas[id].Ctrls...)
	}
	sortIDs(v.KnownNodes)
	v.ActiveControllers = normIDs(v.ActiveControllers)
	for _, u := range v.KnownNodes {
		for w := range adj[u] {
			if _, ok := reach[w]; ok && u < w {
				v.KnownLinks = append(v.KnownLinks, sim.Edge{U: u, V: w})
			}
		}
	}
	sort.Slice(v.KnownLinks, func(i, j int) bool {
		a, b := v.KnownLinks[i], v.KnownLinks[j]
		if a.U != b.U {
			return a.U < b.U
		}
		return a.V < b.V
	})
	v.ManagedSwitches = append(make([]sim.NodeID, 0, len(v.KnownNodes)), v.KnownNodes...)
	return v
}

// ---------------------------------------------------------------------------
// EdgeTP (unused in single-domain evaluation; minimal legacy-only stub)

type edgeTP struct {
	cfg sim.EdgeTPConfig
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP { return &edgeTP{cfg: cfg} }

func (e *edgeTP) BootstrapHost(hostID sim.NodeID) sim.BootstrapInfo {
	return sim.BootstrapInfo{SupportedArchs: []sim.ArchID{sim.ArchIPv4}, DefaultArch: sim.ArchIPv4}
}

func (e *edgeTP) ProbePeer(peerPort int) sim.PeerProbeResult { return sim.PeerProbeResult{} }

func (e *edgeTP) OnHostSend(now sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	return nil
}

func (e *edgeTP) OnPeerPacket(now sim.Tick, peerPort int, frame sim.PeerFrame) []sim.EdgeAction {
	return nil
}

func (e *edgeTP) OnInternalPacket(now sim.Tick, pkt sim.Packet) []sim.EdgeAction { return nil }

func (e *edgeTP) OnTick(now sim.Tick) []sim.EdgeAction { return nil }

func (e *edgeTP) SnapshotState() []byte { return []byte("{}") }

func (e *edgeTP) RestoreState(data []byte) {}
