// Package candidate implements a self-stabilizing in-band link-state interior.
//
// Design summary:
//   - Switches discover live neighbors with periodic hellos (plus local link
//     state notifications) and flood link-state adverts (LSAs) stamped with the
//     simulation clock. Stamps in the future are rejected and stamps older than
//     a max age expire, so arbitrary corrupted state / phantom packets are
//     flushed within a bounded time once origins refresh their adverts.
//   - Every switch computes hop-by-hop shortest paths over the two-way
//     verified topology; consistent databases give loop-free forwarding.
//     Data packets to unreachable destinations are dropped at the first hop.
//   - Controllers attach in-band, passively learn the flooded database, and
//     announce themselves (and policies) through their attached switch.
//     Policies are flooded records; the highest (version, setAt, setBy) wins
//     everywhere, giving consistent compliance without external consensus.
package candidate

import (
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"sort"

	"netcompose/pkg/sim"
)

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "ss-linkstate" }

const (
	helloInterval   = 4
	switchDeadAfter = 14
	ctrlDeadAfter   = 35
	lsaRefresh      = 30
	lsaJitter       = 10
	lsaHold         = 2
	lsaMaxAge       = 110
	ctrlRefresh     = 10
	ctrlMaxAge      = 35
	ctrlDumpAfter   = 25
	polRefresh      = 30
	polMaxAge       = 110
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
	msgCtrl   = 3
	msgPolicy = 4
)

// ---------------------------------------------------------------------------
// Records and the shared flooded database

type lsaRec struct {
	Stamp uint64
	Nbrs  []sim.NodeID
}

type ctrlRec struct {
	Stamp    uint64
	Attached sim.NodeID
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
	Ctrls    map[sim.NodeID]ctrlRec
	Policies map[sim.NodeID]polRec
}

func newDB() linkDB {
	return linkDB{
		LSAs:     map[sim.NodeID]lsaRec{},
		Ctrls:    map[sim.NodeID]ctrlRec{},
		Policies: map[sim.NodeID]polRec{},
	}
}

func (d *linkDB) fix() {
	if d.LSAs == nil {
		d.LSAs = map[sim.NodeID]lsaRec{}
	}
	if d.Ctrls == nil {
		d.Ctrls = map[sim.NodeID]ctrlRec{}
	}
	if d.Policies == nil {
		d.Policies = map[sim.NodeID]polRec{}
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
	for k, r := range d.Ctrls {
		if !stampValid(r.Stamp, now, ctrlMaxAge) {
			delete(d.Ctrls, k)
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

func (d *linkDB) acceptCtrl(id sim.NodeID, r ctrlRec, now int64) bool {
	if id == "" || !stampValid(r.Stamp, now, ctrlMaxAge) {
		return false
	}
	if old, ok := d.Ctrls[id]; ok && r.Stamp <= old.Stamp {
		return false
	}
	d.Ctrls[id] = r
	return true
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
// Wire encoding (Packet.Meta)

type wbuf struct{ b []byte }

func (w *wbuf) u8(v byte) { w.b = append(w.b, v) }

func (w *wbuf) u64(v uint64) {
	var t [8]byte
	binary.BigEndian.PutUint64(t[:], v)
	w.b = append(w.b, t[:]...)
}

func (w *wbuf) id(s sim.NodeID) {
	str := string(s)
	if len(str) > 255 {
		str = str[:255]
	}
	w.b = append(w.b, byte(len(str)))
	w.b = append(w.b, str...)
}

func (w *wbuf) room(n int) bool { return len(w.b)+n <= sim.MaxMetaBytes }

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

func (r *rbuf) u64() uint64 {
	if !r.ok || len(r.b) < 8 {
		r.ok = false
		return 0
	}
	v := binary.BigEndian.Uint64(r.b)
	r.b = r.b[8:]
	return v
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

type msg struct {
	typ  byte
	id   sim.NodeID
	flag byte
	lsa  lsaRec
	ctrl ctrlRec
	pol  polRec
}

func encHello(id sim.NodeID, flag byte) []byte {
	w := &wbuf{}
	w.u8(msgHello)
	w.id(id)
	w.u8(flag)
	return w.b
}

func encLSA(origin sim.NodeID, r lsaRec) []byte {
	w := &wbuf{}
	w.u8(msgLSA)
	w.u64(r.Stamp)
	w.id(origin)
	pos := len(w.b)
	w.u8(0)
	n := 0
	for _, nb := range r.Nbrs {
		if n == 255 || len(nb) > 255 || !w.room(1+len(nb)) {
			break
		}
		w.id(nb)
		n++
	}
	w.b[pos] = byte(n)
	return w.b
}

func encCtrl(id sim.NodeID, r ctrlRec, flag byte) []byte {
	w := &wbuf{}
	w.u8(msgCtrl)
	w.u64(r.Stamp)
	w.id(id)
	w.id(r.Attached)
	w.u8(flag)
	return w.b
}

func encPolicy(p polRec) []byte {
	w := &wbuf{}
	w.u8(msgPolicy)
	w.u64(p.Stamp)
	w.u64(p.Version)
	w.u64(p.SetAt)
	w.id(p.SetBy)
	w.id(p.Dest)
	pos := len(w.b)
	w.u8(0)
	n := 0
	for _, x := range p.Preferred {
		if n == maxPolList || len(x) > 255 || !w.room(2+len(x)) {
			break
		}
		w.id(x)
		n++
	}
	w.b[pos] = byte(n)
	pos = len(w.b)
	w.u8(0)
	n = 0
	for _, e := range p.Avoid {
		if n == maxPolList || len(e.U) > 255 || len(e.V) > 255 || !w.room(2+len(e.U)+len(e.V)) {
			break
		}
		w.id(e.U)
		w.id(e.V)
		n++
	}
	w.b[pos] = byte(n)
	return w.b
}

func decodeMsg(b []byte) (msg, bool) {
	r := &rbuf{b: b, ok: true}
	var m msg
	m.typ = r.u8()
	switch m.typ {
	case msgHello:
		m.id = r.id()
		m.flag = r.u8()
	case msgLSA:
		m.lsa.Stamp = r.u64()
		m.id = r.id()
		n := int(r.u8())
		for i := 0; i < n && r.ok; i++ {
			m.lsa.Nbrs = append(m.lsa.Nbrs, r.id())
		}
		sortIDs(m.lsa.Nbrs)
		m.lsa.Nbrs = dedupIDs(m.lsa.Nbrs)
	case msgCtrl:
		m.ctrl.Stamp = r.u64()
		m.id = r.id()
		m.ctrl.Attached = r.id()
		m.flag = r.u8()
	case msgPolicy:
		m.pol.Stamp = r.u64()
		m.pol.Version = r.u64()
		m.pol.SetAt = r.u64()
		m.pol.SetBy = r.id()
		m.pol.Dest = r.id()
		np := int(r.u8())
		for i := 0; i < np && r.ok; i++ {
			m.pol.Preferred = append(m.pol.Preferred, r.id())
		}
		na := int(r.u8())
		for i := 0; i < na && r.ok; i++ {
			u := r.id()
			v := r.id()
			m.pol.Avoid = append(m.pol.Avoid, sim.Edge{U: u, V: v})
		}
	default:
		return m, false
	}
	return m, r.ok
}

// ---------------------------------------------------------------------------
// Switch

type switchState struct {
	PortUp    []bool
	LastHeard []int64
	Alive     []bool
	LastHello int64
	HelloRnd  int64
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
		Alive:     make([]bool, n),
		LastHello: farPast,
		DB:        newDB(),
	}
	for i, p := range s.cfg.Ports {
		st.PortUp[i] = p.Up
		st.LastHeard[i] = -1
	}
	return st
}

func (s *switchNode) SnapshotState() []byte {
	b, _ := json.Marshal(s.st)
	return b
}

func (s *switchNode) RestoreState(data []byte) {
	var st switchState
	n := len(s.cfg.Ports)
	if err := json.Unmarshal(data, &st); err != nil || len(st.PortUp) != n || len(st.LastHeard) != n || len(st.Alive) != n {
		st = s.freshState()
	}
	st.DB.fix()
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

func (s *switchNode) helloFlag() byte {
	if len(s.st.DB.LSAs) <= 1 {
		return 1 // our database is (nearly) empty: ask neighbors for a dump
	}
	return 0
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

func (s *switchNode) helloAction(i int) sim.EmitAction {
	p := s.cfg.Ports[i]
	return sim.EmitAction{OutPort: p.Port, Packet: s.ctrlPkt(p.Neighbor, encHello(s.cfg.ID, s.helloFlag()), 1, 0)}
}

func (s *switchNode) sanitize(now int64) {
	for i, lh := range s.st.LastHeard {
		if lh > now || lh < -1 {
			s.st.LastHeard[i] = -1
		}
	}
	if s.st.LastHello > now || s.st.LastHello < now-sanityWindow {
		s.st.LastHello = now - helloInterval
	}
	if s.st.DB.expire(now) {
		s.invalidate()
	}
}

func (s *switchNode) ownNbrs() []sim.NodeID {
	var out []sim.NodeID
	for i, p := range s.cfg.Ports {
		if !p.IsCtrl && s.st.Alive[i] && p.Neighbor != s.cfg.ID {
			out = append(out, p.Neighbor)
		}
	}
	sortIDs(out)
	return dedupIDs(out)
}

// refreshOwn originates our LSA when neighbors changed or it is due for refresh.
func (s *switchNode) refreshOwn(now int64) []sim.EmitAction {
	nb := s.ownNbrs()
	old, ok := s.st.DB.LSAs[s.cfg.ID]
	same := ok && sameIDs(old.Nbrs, nb)
	if same && stampValid(old.Stamp, now, lsaRefresh+s.jitter-1) {
		return nil
	}
	if ok && stampValid(old.Stamp, now, lsaHold-1) {
		return nil // hold-down; OnTick retries next tick
	}
	return s.originate(nextStamp(now, old.Stamp), nb, !same)
}

func (s *switchNode) originate(stamp uint64, nb []sim.NodeID, changed bool) []sim.EmitAction {
	rec := lsaRec{Stamp: stamp, Nbrs: nb}
	s.st.DB.LSAs[s.cfg.ID] = rec
	if changed {
		s.invalidate()
	}
	return s.flood(encLSA(s.cfg.ID, rec), -1)
}

func (s *switchNode) flood(meta []byte, except int) []sim.EmitAction {
	var out []sim.EmitAction
	for i, p := range s.cfg.Ports {
		if i == except {
			continue
		}
		if p.IsCtrl {
			if !s.st.PortUp[i] {
				continue
			}
		} else if !s.st.Alive[i] {
			continue
		}
		out = append(out, sim.EmitAction{OutPort: p.Port, Packet: s.ctrlPkt(p.Neighbor, meta, 1, 0)})
	}
	return out
}

// dump sends the whole database to one port (best effort, not reflooded).
func (s *switchNode) dump(i int) []sim.EmitAction {
	p := s.cfg.Ports[i]
	var out []sim.EmitAction
	emit := func(meta []byte) {
		out = append(out, sim.EmitAction{OutPort: p.Port, Packet: s.ctrlPkt(p.Neighbor, meta, 0, flagDump)})
	}
	for _, id := range sortedKeys(s.st.DB.LSAs) {
		emit(encLSA(id, s.st.DB.LSAs[id]))
	}
	for _, id := range sortedKeys(s.st.DB.Ctrls) {
		emit(encCtrl(id, s.st.DB.Ctrls[id], 0))
	}
	for _, d := range sortedKeys(s.st.DB.Policies) {
		emit(encPolicy(s.st.DB.Policies[d]))
	}
	return out
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	n := int64(now)
	if pkt.Kind == sim.PacketData {
		return s.forwardData(n, pkt)
	}
	i := s.portIdx(inPort)
	if i < 0 || pkt.Kind != sim.PacketControl {
		return nil
	}
	m, ok := decodeMsg(pkt.Meta)
	if !ok {
		return nil
	}
	p := s.cfg.Ports[i]
	var out []sim.EmitAction
	s.st.PortUp[i] = true
	s.st.LastHeard[i] = n
	needDump := false
	if !s.st.Alive[i] {
		s.st.Alive[i] = true
		needDump = true
		if !p.IsCtrl {
			out = append(out, s.helloAction(i))
			out = append(out, s.refreshOwn(n)...)
		}
	}
	reflood := pkt.Flags&flagDump == 0
	switch m.typ {
	case msgHello:
		if m.flag != 0 {
			needDump = true
		}
	case msgLSA:
		if m.id == s.cfg.ID {
			own := s.st.DB.LSAs[s.cfg.ID]
			newer := m.lsa.Stamp > own.Stamp || (m.lsa.Stamp == own.Stamp && !sameIDs(m.lsa.Nbrs, own.Nbrs))
			if newer && stampTick(m.lsa.Stamp) <= n {
				// A stale/phantom copy of our own advert claims to be newer: supersede it.
				out = append(out, s.originate(m.lsa.Stamp+1, s.ownNbrs(), true)...)
			}
			break
		}
		acc, chg := s.st.DB.acceptLSA(m.id, m.lsa, n)
		if chg {
			s.invalidate()
		}
		if acc && reflood {
			out = append(out, s.flood(pkt.Meta, i)...)
		}
	case msgCtrl:
		if s.st.DB.acceptCtrl(m.id, m.ctrl, n) && reflood {
			out = append(out, s.flood(pkt.Meta, i)...)
		}
		if p.IsCtrl && m.flag != 0 {
			needDump = true
		}
	case msgPolicy:
		if s.st.DB.acceptPolicy(m.pol, n) {
			s.invalidate()
			if reflood {
				out = append(out, s.flood(pkt.Meta, i)...)
			}
		}
	}
	if needDump {
		out = append(out, s.dump(i)...)
	}
	return out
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
			return s.refreshOwn(n)
		}
		return nil
	}
	if s.cfg.Ports[i].IsCtrl {
		return nil
	}
	return []sim.EmitAction{s.helloAction(i)}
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
	var out []sim.EmitAction
	if n-s.st.LastHello >= helloInterval {
		s.st.LastHello = n
		s.st.HelloRnd++
		// Occasionally probe ports believed down, in case that belief is corrupted.
		all := s.st.HelloRnd%8 == 0
		for i, p := range s.cfg.Ports {
			if p.IsCtrl || !(s.st.PortUp[i] || all) {
				continue
			}
			out = append(out, s.helloAction(i))
		}
	}
	out = append(out, s.refreshOwn(n)...)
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
	return []sim.EmitAction{{OutPort: port, Packet: pkt}}
}

// ---------------------------------------------------------------------------
// Controller

type ctrlState struct {
	Now          int64
	LastAnnounce int64
	LastRx       int64
	OwnStamp     uint64
	DB           linkDB
}

type ctrlNode struct {
	cfg sim.ControllerConfig
	st  ctrlState
}

func freshCtrlState() ctrlState {
	return ctrlState{LastAnnounce: farPast, LastRx: farPast, DB: newDB()}
}

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &ctrlNode{cfg: cfg, st: freshCtrlState()}
}

func (c *ctrlNode) SnapshotState() []byte {
	b, _ := json.Marshal(c.st)
	return b
}

func (c *ctrlNode) RestoreState(data []byte) {
	var st ctrlState
	if err := json.Unmarshal(data, &st); err != nil {
		st = freshCtrlState()
	}
	st.DB.fix()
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
	c.st.Now = n
	if c.st.LastAnnounce > n || c.st.LastAnnounce < n-sanityWindow {
		c.st.LastAnnounce = n - ctrlRefresh
	}
	if c.st.LastRx > n || c.st.LastRx < n-sanityWindow {
		c.st.LastRx = farPast
	}
	c.st.DB.expire(n)
	var out []sim.EmitAction
	if n-c.st.LastAnnounce >= ctrlRefresh {
		c.st.LastAnnounce = n
		c.st.OwnStamp = nextStamp(n, c.st.OwnStamp)
		rec := ctrlRec{Stamp: c.st.OwnStamp, Attached: c.cfg.AttachedSwitch}
		c.st.DB.Ctrls[c.cfg.ID] = rec
		var flag byte
		if _, ok := c.st.DB.LSAs[c.cfg.AttachedSwitch]; !ok || n-c.st.LastRx > ctrlDumpAfter {
			flag = 1 // ask the attached switch for a full database dump
		}
		out = append(out, c.emit(encCtrl(c.cfg.ID, rec, flag)))
	}
	for _, d := range sortedKeys(c.st.DB.Policies) {
		p := c.st.DB.Policies[d]
		if n-stampTick(p.Stamp) >= polRefresh {
			p.Stamp = nextStamp(n, p.Stamp)
			c.st.DB.Policies[d] = p
			out = append(out, c.emit(encPolicy(p)))
		}
	}
	return out
}

func (c *ctrlNode) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	n := int64(now)
	c.st.Now = n
	if pkt.Kind != sim.PacketControl {
		return nil
	}
	m, ok := decodeMsg(pkt.Meta)
	if !ok {
		return nil
	}
	c.st.LastRx = n
	switch m.typ {
	case msgLSA:
		c.st.DB.acceptLSA(m.id, m.lsa, n)
	case msgCtrl:
		if m.id == c.cfg.ID {
			if m.ctrl.Stamp > c.st.OwnStamp && stampTick(m.ctrl.Stamp) <= n {
				c.st.OwnStamp = m.ctrl.Stamp
				c.st.LastAnnounce = n - ctrlRefresh // re-announce to supersede
			}
		} else {
			c.st.DB.acceptCtrl(m.id, m.ctrl, n)
		}
	case msgPolicy:
		c.st.DB.acceptPolicy(m.pol, n)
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
	}
	sortIDs(v.KnownNodes)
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
	for id, r := range c.st.DB.Ctrls {
		if id != c.cfg.ID && stampValid(r.Stamp, n, ctrlMaxAge) {
			v.ActiveControllers = append(v.ActiveControllers, id)
		}
	}
	sortIDs(v.ActiveControllers)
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
