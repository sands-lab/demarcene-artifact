// Package candidate implements a self-stabilizing in-band link-state interior.
//
// Design summary:
//   - Every switch sends exactly one authenticated control packet per link per
//     gossip round on the priority queue. The packet doubles as a neighbor
//     heartbeat and carries a batch of database records: the sender's own
//     freshly stamped link-state advertisement (LSA) first, then recently
//     changed ("hot") records, then a round-robin slice of the rest of the
//     database. Control load is therefore bounded and never bursty, so small
//     priority queues do not drop it.
//   - LSAs are stamped with origination ticks; anything from the future or
//     older than lsaMaxAge is discarded, which makes every database
//     self-stabilizing. Liveness is soft state keyed on the simulation clock.
//   - Controllers passively receive the gossip from their attached switch and
//     derive their live view from the bidirectionally confirmed graph.
//   - Policies are gossiped like LSAs and ordered by (Version, SetTick,
//     Setter) so all switches converge to the same winner without consensus.
//   - Data packets are forwarded hop-by-hop along consistent shortest paths
//     (optionally through waypoints / avoiding links); unreachable destinations
//     are dropped at the first switch.
package candidate

import (
	"cmp"
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"slices"

	"netcompose/pkg/sim"
)

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "ss-gossip-linkstate" }

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode { return newSwitch(cfg) }

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return newController(cfg)
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP { return &edgeTP{cfg: cfg} }

const (
	gossipPeriod = 2  // steady-state gossip round (ticks)
	deadInterval = 8  // neighbor declared dead after this much silence
	helloMaxSkew = 30 // reject control packets stamped further in the past
	probeEvery   = 4  // every n-th round also probes ports believed down
	lsaMaxAge    = 60
	polMaxAge    = 90
	maxHot       = 128
	ctlTTL       = 8
	maxDataTTL   = 255
	metaBudget   = sim.MaxMetaBytes - 4 // room for the MAC trailer
)

const (
	msgGossip  uint32 = 7
	recLSA     uint64 = 1
	recPol     uint64 = 2
	flagFabric uint32 = 1 << 8
)

// ---------------------------------------------------------------------------
// Wire codec

type wbuf []byte

func (w *wbuf) uv(v uint64)  { *w = binary.AppendUvarint(*w, v) }
func (w *wbuf) str(s string) { w.uv(uint64(len(s))); *w = append(*w, s...) }
func (w *wbuf) ids(xs []sim.NodeID) {
	w.uv(uint64(len(xs)))
	for _, x := range xs {
		w.str(string(x))
	}
}

type rbuf struct {
	b   []byte
	bad bool
}

func (r *rbuf) uv() uint64 {
	if r.bad {
		return 0
	}
	v, n := binary.Uvarint(r.b)
	if n <= 0 {
		r.bad = true
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *rbuf) str() string {
	n := r.uv()
	if r.bad || n > uint64(len(r.b)) {
		r.bad = true
		return ""
	}
	s := string(r.b[:n])
	r.b = r.b[n:]
	return s
}

func (r *rbuf) ids() []sim.NodeID {
	n := r.uv()
	if r.bad || n > uint64(len(r.b)) {
		r.bad = true
		return nil
	}
	out := make([]sim.NodeID, 0, n)
	for i := uint64(0); i < n && !r.bad; i++ {
		out = append(out, sim.NodeID(r.str()))
	}
	return out
}

func macOf(secret string, typ uint32, src sim.NodeID, epoch uint64, body []byte) uint32 {
	h := fnv.New32a()
	var hdr [12]byte
	binary.LittleEndian.PutUint32(hdr[0:4], typ)
	binary.LittleEndian.PutUint64(hdr[4:12], epoch)
	h.Write([]byte(secret))
	h.Write(hdr[:])
	h.Write([]byte(src))
	h.Write([]byte{0})
	h.Write(body)
	return h.Sum32()
}

func mkCtl(secret string, src sim.NodeID, epoch uint64, body []byte) sim.Packet {
	meta := make([]byte, 0, len(body)+4)
	meta = append(meta, body...)
	meta = binary.LittleEndian.AppendUint32(meta, macOf(secret, msgGossip, src, epoch, body))
	return sim.Packet{Kind: sim.PacketControl, Priority: 1, Src: src, TTL: ctlTTL, Epoch: epoch, Flags: msgGossip, Meta: meta}
}

// openCtl authenticates a gossip packet and returns its record body.
func openCtl(secret string, pkt sim.Packet) ([]byte, bool) {
	if pkt.Kind != sim.PacketControl || pkt.Flags != msgGossip || len(pkt.Meta) < 4 || pkt.Src == "" {
		return nil, false
	}
	body := pkt.Meta[:len(pkt.Meta)-4]
	if binary.LittleEndian.Uint32(pkt.Meta[len(pkt.Meta)-4:]) != macOf(secret, pkt.Flags, pkt.Src, pkt.Epoch, body) {
		return nil, false
	}
	return body, true
}

func sealState(v any) []byte {
	b, err := json.Marshal(v)
	if err != nil {
		return nil
	}
	h := fnv.New64a()
	h.Write(b)
	return binary.LittleEndian.AppendUint64(b, h.Sum64())
}

func unsealState(data []byte, v any) bool {
	if len(data) < 8 {
		return false
	}
	b := data[:len(data)-8]
	h := fnv.New64a()
	h.Write(b)
	if h.Sum64() != binary.LittleEndian.Uint64(data[len(data)-8:]) {
		return false
	}
	return json.Unmarshal(b, v) == nil
}

// ---------------------------------------------------------------------------
// Link-state and policy records

type lsaEntry struct {
	TS    int64
	Nbrs  []sim.NodeID
	Ctrls []sim.NodeID
}

func sameLSA(a, b lsaEntry) bool {
	return slices.Equal(a.Nbrs, b.Nbrs) && slices.Equal(a.Ctrls, b.Ctrls)
}

func freshLSA(e lsaEntry, now int64) bool { return e.TS <= now && e.TS >= now-lsaMaxAge }

type policyEntry struct {
	Version   uint64
	SetTick   int64
	Setter    sim.NodeID
	Dest      sim.NodeID
	Preferred []sim.NodeID
	Avoid     []sim.Edge
	Refresh   int64
}

func cmpPolicy(a, b policyEntry) int {
	if c := cmp.Compare(a.Version, b.Version); c != 0 {
		return c
	}
	if c := cmp.Compare(a.SetTick, b.SetTick); c != 0 {
		return c
	}
	return cmp.Compare(a.Setter, b.Setter)
}

func validPolicy(k sim.NodeID, p policyEntry, now int64) bool {
	return p.Dest != "" && p.Dest == k && p.SetTick >= 0 && p.SetTick <= now &&
		p.Refresh <= now && p.Refresh >= now-polMaxAge
}

// acceptPolicy merges p into m and reports whether the winning policy for
// p.Dest changed (a pure refresh of the current winner reports false).
func acceptPolicy(m map[sim.NodeID]policyEntry, p policyEntry, now int64) bool {
	if !validPolicy(p.Dest, p, now) {
		return false
	}
	if cur, ok := m[p.Dest]; ok {
		c := cmpPolicy(p, cur)
		if c < 0 {
			return false
		}
		if c == 0 {
			if p.Refresh > cur.Refresh {
				cur.Refresh = p.Refresh
				m[p.Dest] = cur
			}
			return false
		}
	}
	m[p.Dest] = p
	return true
}

func encLSARec(o sim.NodeID, e lsaEntry) []byte {
	var w wbuf
	w.uv(recLSA)
	w.str(string(o))
	w.uv(uint64(e.TS))
	w.ids(e.Nbrs)
	w.ids(e.Ctrls)
	return w
}

func encPolRec(p policyEntry) []byte {
	var w wbuf
	w.uv(recPol)
	w.uv(uint64(p.Refresh))
	w.uv(p.Version)
	w.uv(uint64(p.SetTick))
	w.str(string(p.Setter))
	w.str(string(p.Dest))
	w.ids(p.Preferred)
	w.uv(uint64(len(p.Avoid)))
	for _, e := range p.Avoid {
		w.str(string(e.U))
		w.str(string(e.V))
	}
	return w
}

type record struct {
	pol    bool
	origin sim.NodeID
	lsa    lsaEntry
	p      policyEntry
}

// decRecords parses a gossip body; parsing stops at the first malformed record.
func decRecords(b []byte) []record {
	r := rbuf{b: b}
	var out []record
	for len(r.b) > 0 && !r.bad {
		switch r.uv() {
		case recLSA:
			var rec record
			rec.origin = sim.NodeID(r.str())
			rec.lsa.TS = int64(r.uv())
			rec.lsa.Nbrs = r.ids()
			rec.lsa.Ctrls = r.ids()
			if r.bad || rec.origin == "" {
				return out
			}
			out = append(out, rec)
		case recPol:
			rec := record{pol: true}
			rec.p.Refresh = int64(r.uv())
			rec.p.Version = r.uv()
			rec.p.SetTick = int64(r.uv())
			rec.p.Setter = sim.NodeID(r.str())
			rec.p.Dest = sim.NodeID(r.str())
			rec.p.Preferred = r.ids()
			n := r.uv()
			if r.bad || n > uint64(len(r.b)) {
				return out
			}
			for i := uint64(0); i < n && !r.bad; i++ {
				u := r.str()
				v := r.str()
				rec.p.Avoid = append(rec.p.Avoid, sim.Edge{U: sim.NodeID(u), V: sim.NodeID(v)})
			}
			if r.bad {
				return out
			}
			out = append(out, rec)
		default:
			return out
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// Graph helpers

type edgeKey [2]sim.NodeID

func ek(a, b sim.NodeID) edgeKey {
	if b < a {
		a, b = b, a
	}
	return edgeKey{a, b}
}

// buildAdj returns the bidirectionally confirmed adjacency of fresh LSAs.
func buildAdj(lsdb map[sim.NodeID]lsaEntry, now int64) map[sim.NodeID]map[sim.NodeID]bool {
	adj := make(map[sim.NodeID]map[sim.NodeID]bool, len(lsdb))
	for u, e := range lsdb {
		if !freshLSA(e, now) {
			continue
		}
		m := make(map[sim.NodeID]bool, len(e.Nbrs))
		for _, v := range e.Nbrs {
			if v == u {
				continue
			}
			if f, ok := lsdb[v]; ok && freshLSA(f, now) && slices.Contains(f.Nbrs, u) {
				m[v] = true
			}
		}
		adj[u] = m
	}
	return adj
}

func bfs(adj map[sim.NodeID]map[sim.NodeID]bool, src, excl sim.NodeID, av map[edgeKey]bool) map[sim.NodeID]int {
	dist := map[sim.NodeID]int{src: 0}
	q := []sim.NodeID{src}
	for len(q) > 0 {
		u := q[0]
		q = q[1:]
		for v := range adj[u] {
			if v == excl {
				continue
			}
			if _, seen := dist[v]; seen {
				continue
			}
			if av != nil && av[ek(u, v)] {
				continue
			}
			dist[v] = dist[u] + 1
			q = append(q, v)
		}
	}
	return dist
}

func uniq(xs []sim.NodeID) []sim.NodeID {
	slices.Sort(xs)
	return slices.Compact(xs)
}

func sortedKeys[V any](m map[sim.NodeID]V) []sim.NodeID {
	ks := make([]sim.NodeID, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

// ---------------------------------------------------------------------------
// Switch

// recKey names one database record: an LSA (by origin) or a policy (by dest).
type recKey struct {
	P  bool
	ID sim.NodeID
}

type swState struct {
	LastHeard []int64
	PortUp    []bool
	LSDB      map[sim.NodeID]lsaEntry
	Policies  map[sim.NodeID]policyEntry
	Hot       []recKey // records changed since they were last gossiped
	Cursor    int      // round-robin position in the full record list
	LastSend  int64
	Rounds    int64
}

type switchNode struct {
	cfg    sim.SwitchConfig
	portIx map[int]int
	st     swState

	// Derived, recomputable caches (not part of the protocol state).
	now   int64
	dirty bool
	adj   map[sim.NodeID]map[sim.NodeID]bool
	cache map[string]int
}

func newSwitch(cfg sim.SwitchConfig) *switchNode {
	s := &switchNode{cfg: cfg, portIx: make(map[int]int, len(cfg.Ports))}
	for i, p := range cfg.Ports {
		s.portIx[p.Port] = i
	}
	s.reset()
	return s
}

func (s *switchNode) reset() {
	s.st = swState{LastSend: -1 << 40}
	s.ensure()
	s.dirty = true
}

func (s *switchNode) ensure() {
	n := len(s.cfg.Ports)
	if len(s.st.LastHeard) != n {
		s.st.LastHeard = make([]int64, n)
		for i := range s.st.LastHeard {
			s.st.LastHeard[i] = -1
		}
	}
	if len(s.st.PortUp) != n {
		s.st.PortUp = make([]bool, n)
		for i, p := range s.cfg.Ports {
			s.st.PortUp[i] = p.Up
		}
	}
	if s.st.LSDB == nil {
		s.st.LSDB = map[sim.NodeID]lsaEntry{}
	}
	if s.st.Policies == nil {
		s.st.Policies = map[sim.NodeID]policyEntry{}
	}
}

func (s *switchNode) sanitize() {
	now := s.now
	for i, t := range s.st.LastHeard {
		if t > now {
			s.st.LastHeard[i] = -1
		}
	}
	for k, e := range s.st.LSDB {
		if !freshLSA(e, now) {
			delete(s.st.LSDB, k)
			s.dirty = true
		}
	}
	for k, p := range s.st.Policies {
		if !validPolicy(k, p, now) {
			delete(s.st.Policies, k)
			s.dirty = true
		}
	}
	if s.st.LastSend > now {
		s.st.LastSend = -1 << 40
	}
	if len(s.st.Hot) > maxHot {
		s.st.Hot = s.st.Hot[:maxHot]
	}
	if s.st.Rounds < 0 {
		s.st.Rounds = 0
	}
}

func (s *switchNode) alive(i int) bool {
	t := s.st.LastHeard[i]
	return s.st.PortUp[i] && t >= 0 && t <= s.now && s.now-t <= deadInterval
}

func (s *switchNode) addHot(k recKey) {
	if slices.Contains(s.st.Hot, k) || len(s.st.Hot) >= maxHot {
		return
	}
	s.st.Hot = append(s.st.Hot, k)
}

func (s *switchNode) local() lsaEntry {
	var e lsaEntry
	for i, p := range s.cfg.Ports {
		if !s.alive(i) {
			continue
		}
		if p.IsCtrl {
			e.Ctrls = append(e.Ctrls, p.Neighbor)
		} else {
			e.Nbrs = append(e.Nbrs, p.Neighbor)
		}
	}
	e.Nbrs = uniq(e.Nbrs)
	e.Ctrls = uniq(e.Ctrls)
	return e
}

// originate restamps the local LSA; content changes are marked hot.
func (s *switchNode) originate() {
	me := s.cfg.ID
	cur := s.local()
	cur.TS = s.now
	old, ok := s.st.LSDB[me]
	if !ok || !sameLSA(old, cur) {
		s.dirty = true
		s.addHot(recKey{ID: me})
	}
	s.st.LSDB[me] = cur
}

func (s *switchNode) encKey(k recKey) []byte {
	if k.P {
		if p, ok := s.st.Policies[k.ID]; ok {
			return encPolRec(p)
		}
		return nil
	}
	if e, ok := s.st.LSDB[k.ID]; ok {
		return encLSARec(k.ID, e)
	}
	return nil
}

// buildGossip assembles one budget-bounded batch: own LSA, hot records, then
// a round-robin slice of the remaining database.
func (s *switchNode) buildGossip() []byte {
	var w wbuf
	done := map[recKey]bool{}
	add := func(rec []byte) bool {
		if len(w)+len(rec) > metaBudget {
			return false
		}
		w = append(w, rec...)
		return true
	}
	own := recKey{ID: s.cfg.ID}
	if rec := s.encKey(own); rec != nil && add(rec) {
		done[own] = true
	}
	var rest []recKey
	for _, k := range s.st.Hot {
		if done[k] {
			continue
		}
		rec := s.encKey(k)
		if rec == nil || len(rec) > metaBudget {
			continue
		}
		if add(rec) {
			done[k] = true
		} else {
			rest = append(rest, k)
		}
	}
	s.st.Hot = rest
	keys := make([]recKey, 0, len(s.st.LSDB)+len(s.st.Policies))
	for _, o := range sortedKeys(s.st.LSDB) {
		keys = append(keys, recKey{ID: o})
	}
	for _, d := range sortedKeys(s.st.Policies) {
		keys = append(keys, recKey{P: true, ID: d})
	}
	n := len(keys)
	if s.st.Cursor < 0 || s.st.Cursor >= n {
		s.st.Cursor = 0
	}
	for j := 0; j < n; j++ {
		idx := (s.st.Cursor + j) % n
		k := keys[idx]
		if done[k] {
			continue
		}
		rec := s.encKey(k)
		if len(rec) > metaBudget {
			continue // can never fit; skip rather than stall
		}
		if !add(rec) {
			s.st.Cursor = idx
			break
		}
		done[k] = true
	}
	return w
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	s.now = int64(now)
	s.ensure()
	s.sanitize()
	s.originate()
	if len(s.st.Hot) == 0 && s.now-s.st.LastSend < gossipPeriod {
		return nil
	}
	s.st.LastSend = s.now
	s.st.Rounds++
	probe := s.st.Rounds%probeEvery == 0
	pkt := mkCtl(s.cfg.DomainSecret, s.cfg.ID, uint64(s.now), s.buildGossip())
	acts := make([]sim.EmitAction, 0, len(s.cfg.Ports))
	for i, p := range s.cfg.Ports {
		if s.st.PortUp[i] || s.alive(i) || (probe && !p.IsCtrl) {
			acts = append(acts, sim.EmitAction{OutPort: p.Port, Packet: pkt.Clone()})
		}
	}
	return acts
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	s.now = int64(now)
	s.ensure()
	if pkt.Kind == sim.PacketData {
		return s.onData(pkt)
	}
	i, ok := s.portIx[inPort]
	if !ok || pkt.Src != s.cfg.Ports[i].Neighbor {
		return nil
	}
	body, ok := openCtl(s.cfg.DomainSecret, pkt)
	if !ok {
		return nil
	}
	ep := int64(pkt.Epoch)
	if ep > s.now || s.now-ep > helloMaxSkew {
		return nil
	}
	was := s.alive(i)
	s.st.PortUp[i] = true
	if s.st.LastHeard[i] < s.now {
		s.st.LastHeard[i] = s.now
	}
	if !was {
		s.originate()
	}
	fromCtrl := s.cfg.Ports[i].IsCtrl
	for _, r := range decRecords(body) {
		if r.pol {
			if acceptPolicy(s.st.Policies, r.p, s.now) {
				s.dirty = true
				s.addHot(recKey{P: true, ID: r.p.Dest})
			}
			continue
		}
		if !fromCtrl {
			s.acceptLSA(r.origin, r.lsa)
		}
	}
	return nil
}

func (s *switchNode) acceptLSA(o sim.NodeID, e lsaEntry) {
	if o == s.cfg.ID || !freshLSA(e, s.now) {
		return
	}
	old, have := s.st.LSDB[o]
	if have && old.TS >= e.TS {
		return
	}
	s.st.LSDB[o] = e
	if !have || !sameLSA(old, e) {
		s.dirty = true
		s.addHot(recKey{ID: o})
	}
}

func (s *switchNode) graph() map[sim.NodeID]map[sim.NodeID]bool {
	if s.dirty || s.adj == nil || s.cache == nil {
		s.adj = buildAdj(s.st.LSDB, s.now)
		// Local ports are authoritative for our own adjacencies.
		me := s.cfg.ID
		live := map[sim.NodeID]bool{}
		for i, p := range s.cfg.Ports {
			if !p.IsCtrl && s.alive(i) {
				live[p.Neighbor] = true
			}
		}
		for v := range s.adj[me] {
			if !live[v] {
				delete(s.adj[me], v)
				delete(s.adj[v], me)
			}
		}
		s.cache = map[string]int{}
		s.dirty = false
	}
	return s.adj
}

func (s *switchNode) onData(pkt sim.Packet) []sim.EmitAction {
	me := s.cfg.ID
	fresh := pkt.Flags&flagFabric == 0
	if fresh {
		pkt.Flags = flagFabric
	}
	pkt.Priority = 0
	if pkt.Dst == me {
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
	}
	adj := s.graph()
	if _, ok := adj[pkt.Dst]; !ok {
		return nil // unknown or unreachable destination: drop immediately
	}
	pol, hasPol := s.st.Policies[pkt.Dst]
	var pp *policyEntry
	if hasPol {
		pp = &pol
	}
	if fresh {
		k := 1
		if hasPol {
			k += len(pol.Preferred)
		}
		pkt.TTL = min(k*len(adj)+8, maxDataTTL)
	}
	if pkt.TTL > maxDataTTL {
		pkt.TTL = maxDataTTL
	}
	if pkt.TTL <= 0 {
		return nil
	}
	stage := int(pkt.Flags >> 16)
	port := -1
	if hasPol {
		for stage < len(pol.Preferred) {
			w := pol.Preferred[stage]
			if w != me && w != pkt.Dst && adj[w] != nil {
				if port = s.nextHop(w, pkt.Dst, pp); port >= 0 {
					break
				}
			}
			stage++
		}
	}
	if port < 0 {
		port = s.nextHop(pkt.Dst, "", pp)
	}
	if port < 0 {
		return nil
	}
	stage = min(stage, 0xffff)
	pkt.Flags = flagFabric | uint32(stage)<<16
	pkt.TTL--
	return []sim.EmitAction{{OutPort: port, Packet: pkt}}
}

func (s *switchNode) nextHop(target, excl sim.NodeID, pol *policyEntry) int {
	s.graph()
	sig := ""
	if pol != nil {
		sig = string(pol.Dest)
	}
	key := string(target) + "\x00" + string(excl) + "\x00" + sig
	if port, ok := s.cache[key]; ok {
		if port < 0 {
			return port
		}
		if i, ok := s.portIx[port]; ok && s.alive(i) {
			return port
		}
	}
	port := s.computeHop(target, excl, pol)
	s.cache[key] = port
	return port
}

// computeHop picks the lowest-ID live neighbor on a shortest path to target.
// Links in the policy's avoid set are excluded whenever the target remains
// reachable without them; excl is a node that must not be traversed.
func (s *switchNode) computeHop(target, excl sim.NodeID, pol *policyEntry) int {
	adj := s.adj
	me := s.cfg.ID
	var avoid map[edgeKey]bool
	if pol != nil && len(pol.Avoid) > 0 {
		avoid = make(map[edgeKey]bool, len(pol.Avoid))
		for _, e := range pol.Avoid {
			avoid[ek(e.U, e.V)] = true
		}
	}
	for pass := 0; pass < 2; pass++ {
		var av map[edgeKey]bool
		if pass == 0 {
			if avoid == nil {
				continue
			}
			av = avoid
		}
		dist := bfs(adj, target, excl, av)
		dm, ok := dist[me]
		if !ok || dm == 0 {
			continue
		}
		bestPort := -1
		var best sim.NodeID
		for i, p := range s.cfg.Ports {
			if p.IsCtrl || !s.alive(i) {
				continue
			}
			n := p.Neighbor
			if n == excl || !adj[me][n] {
				continue
			}
			if av != nil && av[ek(me, n)] {
				continue
			}
			if dn, ok := dist[n]; !ok || dn != dm-1 {
				continue
			}
			if bestPort < 0 || n < best {
				best, bestPort = n, p.Port
			}
		}
		if bestPort >= 0 {
			return bestPort
		}
	}
	return -1
}

func (s *switchNode) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	s.now = int64(now)
	s.ensure()
	i, ok := s.portIx[port]
	if !ok {
		return nil
	}
	s.st.PortUp[i] = up
	if !up {
		s.st.LastHeard[i] = -1
	}
	s.dirty = true
	s.originate()
	// Gossip on the next tick so the neighbor (re)discovers us promptly.
	s.addHot(recKey{ID: s.cfg.ID})
	return nil
}

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	return nil
}

func (s *switchNode) SnapshotState() []byte { return sealState(&s.st) }

func (s *switchNode) RestoreState(data []byte) {
	var st swState
	if unsealState(data, &st) {
		s.st = st
		s.ensure()
	} else {
		s.reset()
	}
	s.dirty = true
	s.adj = nil
	s.cache = nil
}

func (s *switchNode) StateBytes() int {
	n := 9*len(s.st.LastHeard) + 32 + 16*len(s.st.Hot)
	for k, e := range s.st.LSDB {
		n += len(k) + 8
		for _, x := range e.Nbrs {
			n += len(x) + 1
		}
		for _, x := range e.Ctrls {
			n += len(x) + 1
		}
	}
	for k, p := range s.st.Policies {
		n += len(k) + len(p.Setter) + 24
		for _, x := range p.Preferred {
			n += len(x) + 1
		}
		for _, e := range p.Avoid {
			n += len(e.U) + len(e.V) + 2
		}
	}
	return n
}

// ---------------------------------------------------------------------------
// Controller

type ctrlState struct {
	LSDB     map[sim.NodeID]lsaEntry
	Policies map[sim.NodeID]policyEntry
	Now      int64
	LastSend int64
	Cursor   int
}

type ctrlNode struct {
	cfg sim.ControllerConfig
	st  ctrlState
}

func newController(cfg sim.ControllerConfig) *ctrlNode {
	c := &ctrlNode{cfg: cfg}
	c.reset()
	return c
}

func (c *ctrlNode) reset() {
	c.st = ctrlState{LastSend: -1 << 40}
	c.ensure()
}

func (c *ctrlNode) ensure() {
	if c.st.LSDB == nil {
		c.st.LSDB = map[sim.NodeID]lsaEntry{}
	}
	if c.st.Policies == nil {
		c.st.Policies = map[sim.NodeID]policyEntry{}
	}
}

func (c *ctrlNode) sanitize() {
	now := c.st.Now
	for k, e := range c.st.LSDB {
		if !freshLSA(e, now) {
			delete(c.st.LSDB, k)
		}
	}
	for k, p := range c.st.Policies {
		if !validPolicy(k, p, now) {
			delete(c.st.Policies, k)
		}
	}
	if c.st.LastSend > now {
		c.st.LastSend = -1 << 40
	}
}

func (c *ctrlNode) send(body []byte) sim.EmitAction {
	return sim.EmitAction{OutPort: 0, Packet: mkCtl(c.cfg.DomainSecret, c.cfg.ID, uint64(c.st.Now), body)}
}

func (c *ctrlNode) OnTick(now sim.Tick) []sim.EmitAction {
	c.st.Now = int64(now)
	c.ensure()
	c.sanitize()
	if c.st.Now-c.st.LastSend < gossipPeriod {
		return nil
	}
	c.st.LastSend = c.st.Now
	// Heartbeat carrying a round-robin batch of the policies this controller
	// keeps alive: its own, plus orphans whose setter is no longer active.
	_, active := c.compute()
	keys := sortedKeys(c.st.Policies)
	n := len(keys)
	if c.st.Cursor < 0 || c.st.Cursor >= n {
		c.st.Cursor = 0
	}
	var w wbuf
	for j := 0; j < n; j++ {
		idx := (c.st.Cursor + j) % n
		p := c.st.Policies[keys[idx]]
		if p.Setter != c.cfg.ID && active[p.Setter] {
			continue
		}
		p.Refresh = c.st.Now
		rec := encPolRec(p)
		if len(rec) > metaBudget {
			continue
		}
		if len(w)+len(rec) > metaBudget {
			c.st.Cursor = idx
			break
		}
		c.st.Policies[keys[idx]] = p
		w = append(w, rec...)
	}
	return []sim.EmitAction{c.send(w)}
}

func (c *ctrlNode) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	c.st.Now = int64(now)
	c.ensure()
	body, ok := openCtl(c.cfg.DomainSecret, pkt)
	if !ok {
		return nil
	}
	ep := int64(pkt.Epoch)
	if ep > c.st.Now || c.st.Now-ep > helloMaxSkew {
		return nil
	}
	for _, r := range decRecords(body) {
		if r.pol {
			acceptPolicy(c.st.Policies, r.p, c.st.Now)
			continue
		}
		if !freshLSA(r.lsa, c.st.Now) {
			continue
		}
		if old, have := c.st.LSDB[r.origin]; have && old.TS >= r.lsa.TS {
			continue
		}
		c.st.LSDB[r.origin] = r.lsa
	}
	return nil
}

func (c *ctrlNode) SetPolicy(now sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	c.st.Now = int64(now)
	c.ensure()
	if policy.Dest == "" {
		return nil
	}
	p := policyEntry{
		Version:   policy.Version,
		SetTick:   c.st.Now,
		Setter:    c.cfg.ID,
		Dest:      policy.Dest,
		Preferred: slices.Clone(policy.Preferred),
		Avoid:     slices.Clone(policy.AvoidLinks),
		Refresh:   c.st.Now,
	}
	if !acceptPolicy(c.st.Policies, p, c.st.Now) {
		return nil
	}
	rec := encPolRec(p)
	if len(rec) > metaBudget {
		return nil
	}
	return []sim.EmitAction{c.send(rec)}
}

// compute returns the switches reachable from the attached switch over
// confirmed live links, and the set of controllers they report as alive.
func (c *ctrlNode) compute() ([]sim.NodeID, map[sim.NodeID]bool) {
	active := map[sim.NodeID]bool{c.cfg.ID: true}
	adj := buildAdj(c.st.LSDB, c.st.Now)
	root := c.cfg.AttachedSwitch
	if _, ok := adj[root]; !ok {
		return nil, active
	}
	dist := bfs(adj, root, "", nil)
	nodes := make([]sim.NodeID, 0, len(dist))
	for n := range dist {
		nodes = append(nodes, n)
		for _, x := range c.st.LSDB[n].Ctrls {
			active[x] = true
		}
	}
	slices.Sort(nodes)
	return nodes, active
}

func (c *ctrlNode) LiveView() sim.ControllerView {
	c.ensure()
	nodes, active := c.compute()
	adj := buildAdj(c.st.LSDB, c.st.Now)
	in := make(map[sim.NodeID]bool, len(nodes))
	for _, n := range nodes {
		in[n] = true
	}
	links := []sim.Edge{}
	for _, u := range nodes {
		for v := range adj[u] {
			if u < v && in[v] {
				links = append(links, sim.Edge{U: u, V: v})
			}
		}
	}
	slices.SortFunc(links, func(a, b sim.Edge) int {
		if r := cmp.Compare(a.U, b.U); r != 0 {
			return r
		}
		return cmp.Compare(a.V, b.V)
	})
	ctrls := make([]sim.NodeID, 0, len(active))
	for x := range active {
		ctrls = append(ctrls, x)
	}
	slices.Sort(ctrls)
	return sim.ControllerView{
		KnownNodes:        append([]sim.NodeID{}, nodes...),
		KnownLinks:        links,
		ActiveControllers: ctrls,
		ManagedSwitches:   append([]sim.NodeID{}, nodes...),
	}
}

func (c *ctrlNode) SnapshotState() []byte { return sealState(&c.st) }

func (c *ctrlNode) RestoreState(data []byte) {
	var st ctrlState
	if unsealState(data, &st) {
		c.st = st
		c.ensure()
	} else {
		c.reset()
	}
}

// ---------------------------------------------------------------------------
// Edge processor (minimal; not exercised by the single-domain evaluation)

type edgeTP struct{ cfg sim.EdgeTPConfig }

func (e *edgeTP) BootstrapHost(hostID sim.NodeID) sim.BootstrapInfo {
	mtu := 0
	for _, r := range e.cfg.Routes {
		if r.PathMTU > 0 && (mtu == 0 || r.PathMTU < mtu) {
			mtu = r.PathMTU
		}
	}
	return sim.BootstrapInfo{
		Capable:        true,
		SupportedArchs: slices.Clone(e.cfg.SupportedArchs),
		DefaultArch:    e.cfg.DefaultArch,
		MaxPayloadMTU:  mtu,
	}
}

func (e *edgeTP) ProbePeer(peerPort int) sim.PeerProbeResult {
	for _, l := range e.cfg.PeerLinks {
		if l.PeerPort == peerPort {
			return sim.PeerProbeResult{PeerOK: true, LegacyOnly: l.LegacyOnly, BottleneckMTU: l.MTU}
		}
	}
	return sim.PeerProbeResult{}
}

func (e *edgeTP) OnHostSend(now sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	if dstDomain == e.cfg.DomainID {
		return []sim.EdgeAction{{Kind: sim.EdgeDeliverHost, HostID: dstHost, Arch: arch, PacketID: pktID, Payload: slices.Clone(payload)}}
	}
	f := sim.PeerFrame{
		PacketID:       pktID,
		OuterArch:      arch,
		InnerArch:      arch,
		OuterSrcDomain: e.cfg.DomainID,
		OuterSrcHost:   hostID,
		OuterDstDomain: dstDomain,
		OuterDstHost:   dstHost,
		HeaderBytes:    20,
		Payload:        slices.Clone(payload),
	}
	return e.toPeer(f)
}

func (e *edgeTP) toPeer(f sim.PeerFrame) []sim.EdgeAction {
	for _, r := range e.cfg.Routes {
		if r.DstDomain != f.OuterDstDomain {
			continue
		}
		if r.ViaLegacy || !r.PeerCapable {
			f.OuterArch = sim.ArchIPv4
		}
		return []sim.EdgeAction{{Kind: sim.EdgeSendPeer, PeerPort: r.PeerPort, Frame: f}}
	}
	return nil
}

func (e *edgeTP) OnPeerPacket(now sim.Tick, peerPort int, frame sim.PeerFrame) []sim.EdgeAction {
	if frame.OuterDstDomain == e.cfg.DomainID {
		arch := frame.InnerArch
		if arch == "" {
			arch = frame.OuterArch
		}
		return []sim.EdgeAction{{Kind: sim.EdgeDeliverHost, HostID: frame.OuterDstHost, Arch: arch, PacketID: frame.PacketID, Payload: slices.Clone(frame.Payload)}}
	}
	return e.toPeer(frame.Clone())
}

func (e *edgeTP) OnInternalPacket(now sim.Tick, pkt sim.Packet) []sim.EdgeAction { return nil }

func (e *edgeTP) OnTick(now sim.Tick) []sim.EdgeAction { return nil }

func (e *edgeTP) SnapshotState() []byte { return []byte{} }

func (e *edgeTP) RestoreState(data []byte) {}
