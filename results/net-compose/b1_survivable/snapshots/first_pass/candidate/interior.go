// Package candidate implements a survivable single-domain forwarding plane.
//
// Design:
//   - In-band link-state: every switch floods a compact LSA (fnv32 node hashes)
//     whenever its local port state changes, with periodic refresh / full sync
//     to repair lost control packets. A link is used only if both ends list it.
//   - Failure-carrying packets: a switch whose local links failed recently
//     appends those links to the data packet's Meta; downstream switches route
//     on their own view minus the carried failures, so stale views do not loop.
//   - Policy DAG: packets follow installed DAG next hops while any is usable;
//     once a packet leaves the DAG it is pinned to shortest-path (flag), which
//     keeps the composite forwarding loop-free.
//   - Packets with no current route are buffered (bounded) and retried on every
//     tick and topology change.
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

func (f *Factory) Name() string { return "fcp-linkstate" }

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode { return newSwitch(cfg) }

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &controller{cfg: cfg}
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP { return &edgeTP{cfg: cfg} }

const (
	refreshEvery    = 100   // re-send own LSA to neighbors
	syncEvery       = 1000  // full LSDB sync to neighbors
	failCarryWindow = 300   // how long a local link failure is carried in packets
	bufCap          = 256   // max buffered unroutable packets
	bufTTL          = 20000 // ticks a buffered packet may wait
	maxCarried      = 60    // max failed links carried in Meta
	maxNbrs         = (sim.MaxMetaBytes - 15) / 4
	maxLSDB         = 4096
	maxDistCache    = 256
	defaultTTL      = 64
	ctrlTTL         = 4
	neverTick       = int64(-1) << 40

	metaLSA  = 0xA1
	metaData = 0xD1

	flagInit   = 1 << 0
	flagInDAG  = 1 << 1
	flagOffDAG = 1 << 2
)

func hid(id sim.NodeID) uint32 {
	h := fnv.New32a()
	h.Write([]byte(id))
	return h.Sum32()
}

func edgeKey(a, b uint32) uint64 {
	if a > b {
		a, b = b, a
	}
	return uint64(a)<<32 | uint64(b)
}

func equalU32(a, b []uint32) bool {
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

func containsU32(s []uint32, v uint32) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

// ---------------------------------------------------------------------------
// Wire encodings

type lsa struct {
	Seq  uint64   `json:"s"`
	Nbrs []uint32 `json:"n"`
}

func encodeLSA(origin uint32, l lsa) []byte {
	n := len(l.Nbrs)
	if n > maxNbrs {
		n = maxNbrs
	}
	b := make([]byte, 15+4*n)
	b[0] = metaLSA
	binary.BigEndian.PutUint32(b[1:5], origin)
	binary.BigEndian.PutUint64(b[5:13], l.Seq)
	binary.BigEndian.PutUint16(b[13:15], uint16(n))
	for i := 0; i < n; i++ {
		binary.BigEndian.PutUint32(b[15+4*i:], l.Nbrs[i])
	}
	return b
}

func decodeLSA(b []byte) (uint32, lsa, bool) {
	if len(b) < 15 || b[0] != metaLSA {
		return 0, lsa{}, false
	}
	n := int(binary.BigEndian.Uint16(b[13:15]))
	if n > maxNbrs || len(b) != 15+4*n {
		return 0, lsa{}, false
	}
	l := lsa{Seq: binary.BigEndian.Uint64(b[5:13]), Nbrs: make([]uint32, n)}
	for i := 0; i < n; i++ {
		l.Nbrs[i] = binary.BigEndian.Uint32(b[15+4*i:])
	}
	return binary.BigEndian.Uint32(b[1:5]), l, true
}

func encodeData(list []uint64) []byte {
	if len(list) == 0 {
		return nil
	}
	if len(list) > maxCarried {
		list = list[len(list)-maxCarried:]
	}
	b := make([]byte, 2+8*len(list))
	b[0] = metaData
	b[1] = byte(len(list))
	for i, e := range list {
		binary.BigEndian.PutUint64(b[2+8*i:], e)
	}
	return b
}

func decodeData(b []byte) []uint64 {
	if len(b) < 2 || b[0] != metaData {
		return nil
	}
	n := int(b[1])
	if len(b) != 2+8*n {
		return nil
	}
	out := make([]uint64, n)
	for i := range out {
		out[i] = binary.BigEndian.Uint64(b[2+8*i:])
	}
	return out
}

// ---------------------------------------------------------------------------
// Switch

type bufPkt struct {
	Pkt sim.Packet `json:"p"`
	At  int64      `json:"t"`
}

// swState is the complete mutable switch state (serialized by SnapshotState).
type swState struct {
	Ports       []sim.PortInfo   `json:"ports"`
	DownAt      []int64          `json:"down_at"`
	Seq         uint64           `json:"seq"`
	LSDB        map[uint32]lsa   `json:"lsdb"`
	Policy      map[string][]int `json:"policy"`
	Buf         []bufPkt         `json:"buf"`
	Started     bool             `json:"started"`
	LastRefresh int64            `json:"last_refresh"`
	LastSync    int64            `json:"last_sync"`
}

type switchNode struct {
	cfg sim.SwitchConfig
	me  uint32
	nh  []uint32 // neighbor hash per port (from immutable config)
	st  swState

	// Derived caches (rebuilt from st on demand, never serialized).
	adj  map[uint32][]uint32
	dist map[uint32]map[uint32]int
}

func newSwitch(cfg sim.SwitchConfig) *switchNode {
	s := &switchNode{cfg: cfg, me: hid(cfg.ID)}
	s.nh = make([]uint32, len(cfg.Ports))
	for i, p := range cfg.Ports {
		s.nh[i] = hid(p.Neighbor)
	}
	s.st = swState{
		Ports:       append([]sim.PortInfo(nil), cfg.Ports...),
		DownAt:      make([]int64, len(cfg.Ports)),
		LSDB:        map[uint32]lsa{},
		Policy:      map[string][]int{},
		LastRefresh: neverTick,
		LastSync:    neverTick,
	}
	for i := range s.st.DownAt {
		s.st.DownAt[i] = neverTick
	}
	return s
}

func (s *switchNode) invalidate() {
	s.adj = nil
	s.dist = nil
}

func (s *switchNode) portUsable(p int) bool {
	return p >= 0 && p < len(s.st.Ports) && s.st.Ports[p].Up && !s.st.Ports[p].IsCtrl
}

func (s *switchNode) myNbrs() []uint32 {
	var out []uint32
	for p := range s.st.Ports {
		if s.portUsable(p) && !containsU32(out, s.nh[p]) {
			out = append(out, s.nh[p])
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	if len(out) > maxNbrs {
		out = out[:maxNbrs]
	}
	return out
}

func (s *switchNode) ctrlTo(port int, meta []byte) sim.EmitAction {
	return sim.EmitAction{OutPort: port, Packet: sim.Packet{
		Kind:     sim.PacketControl,
		Priority: 1,
		Src:      s.cfg.ID,
		Dst:      s.cfg.Ports[port].Neighbor,
		TTL:      ctrlTTL,
		Meta:     meta,
	}}
}

func (s *switchNode) floodLSA(origin uint32, except int) []sim.EmitAction {
	l, ok := s.st.LSDB[origin]
	if !ok {
		return nil
	}
	meta := encodeLSA(origin, l)
	var acts []sim.EmitAction
	for p := range s.st.Ports {
		if p != except && s.portUsable(p) {
			acts = append(acts, s.ctrlTo(p, append([]byte(nil), meta...)))
		}
	}
	return acts
}

func (s *switchNode) syncTo(port int) []sim.EmitAction {
	if !s.portUsable(port) {
		return nil
	}
	keys := make([]uint32, 0, len(s.st.LSDB))
	for k := range s.st.LSDB {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	acts := make([]sim.EmitAction, 0, len(keys))
	for _, k := range keys {
		acts = append(acts, s.ctrlTo(port, encodeLSA(k, s.st.LSDB[k])))
	}
	return acts
}

func (s *switchNode) originate() []sim.EmitAction {
	s.st.Seq++
	s.st.LSDB[s.me] = lsa{Seq: s.st.Seq, Nbrs: s.myNbrs()}
	s.invalidate()
	return s.floodLSA(s.me, -1)
}

func (s *switchNode) handleLSA(now sim.Tick, inPort int, meta []byte) []sim.EmitAction {
	origin, l, ok := decodeLSA(meta)
	if !ok {
		return nil
	}
	if origin == s.me {
		cur := s.st.LSDB[s.me]
		if l.Seq > s.st.Seq || (l.Seq == s.st.Seq && !equalU32(l.Nbrs, cur.Nbrs)) {
			s.st.Seq = l.Seq
			return s.originate()
		}
		return nil
	}
	cur, have := s.st.LSDB[origin]
	if have && l.Seq < cur.Seq {
		if s.portUsable(inPort) {
			return []sim.EmitAction{s.ctrlTo(inPort, encodeLSA(origin, cur))}
		}
		return nil
	}
	if have && l.Seq == cur.Seq {
		return nil
	}
	if !have && len(s.st.LSDB) >= maxLSDB {
		return nil
	}
	s.st.LSDB[origin] = l
	s.invalidate()
	acts := s.floodLSA(origin, inPort)
	return append(acts, s.drainBuffer(now)...)
}

// graph returns the usable adjacency: my own up ports, plus remote links
// that both endpoints advertise.
func (s *switchNode) graph() map[uint32][]uint32 {
	if s.adj != nil {
		return s.adj
	}
	mine := s.myNbrs()
	adj := map[uint32][]uint32{s.me: mine}
	for o, l := range s.st.LSDB {
		if o == s.me {
			continue
		}
		for _, v := range l.Nbrs {
			if v == o {
				continue
			}
			if v == s.me {
				if containsU32(mine, o) {
					adj[o] = append(adj[o], v)
				}
			} else if other, ok := s.st.LSDB[v]; ok && containsU32(other.Nbrs, o) {
				adj[o] = append(adj[o], v)
			}
		}
	}
	s.adj = adj
	return adj
}

func (s *switchNode) bfs(dst uint32, excl map[uint64]bool) map[uint32]int {
	if len(excl) == 0 {
		if d, ok := s.dist[dst]; ok {
			return d
		}
	}
	g := s.graph()
	d := map[uint32]int{dst: 0}
	q := []uint32{dst}
	for i := 0; i < len(q); i++ {
		u := q[i]
		for _, v := range g[u] {
			if _, seen := d[v]; seen || excl[edgeKey(u, v)] {
				continue
			}
			d[v] = d[u] + 1
			q = append(q, v)
		}
	}
	if len(excl) == 0 {
		if s.dist == nil || len(s.dist) >= maxDistCache {
			s.dist = map[uint32]map[uint32]int{}
		}
		s.dist[dst] = d
	}
	return d
}

// pick chooses the usable port (among cands, or all ports if cands is nil)
// whose neighbor is closest to dst in the local view minus excl.
func (s *switchNode) pick(dst uint32, excl map[uint64]bool, cands []int) (int, bool) {
	d := s.bfs(dst, excl)
	best, bestD := -1, 0
	consider := func(p int) {
		if !s.portUsable(p) || excl[edgeKey(s.me, s.nh[p])] {
			return
		}
		v, ok := d[s.nh[p]]
		if !ok {
			return
		}
		if best < 0 || v < bestD {
			best, bestD = p, v
		}
	}
	if cands == nil {
		for p := range s.st.Ports {
			consider(p)
		}
	} else {
		for _, p := range cands {
			consider(p)
		}
	}
	return best, best >= 0
}

func emitData(p int, pkt sim.Packet, list []uint64) []sim.EmitAction {
	pkt.TTL--
	pkt.Meta = encodeData(list)
	return []sim.EmitAction{{OutPort: p, Packet: pkt}}
}

// route returns forwarding actions; ok=false means no route yet (buffer it).
func (s *switchNode) route(now sim.Tick, pkt sim.Packet) ([]sim.EmitAction, bool) {
	if pkt.Dst == s.cfg.ID {
		pkt.Meta = nil
		pkt.Flags = 0
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}, true
	}
	if pkt.Flags&flagInit == 0 {
		pkt.Flags |= flagInit
		if pkt.TTL <= 0 {
			pkt.TTL = defaultTTL
		}
	}
	if pkt.TTL <= 0 {
		return nil, true // hop budget exhausted: drop
	}

	// Carried failures plus my own recent local failures.
	list := decodeData(pkt.Meta)
	set := make(map[uint64]bool, len(list))
	for _, e := range list {
		set[e] = true
	}
	for p := range s.st.Ports {
		if !s.st.Ports[p].Up && int64(now)-s.st.DownAt[p] < failCarryWindow {
			e := edgeKey(s.me, s.nh[p])
			if !set[e] {
				set[e] = true
				list = append(list, e)
			}
		}
	}

	dh := hid(pkt.Dst)
	if pkt.Flags&flagOffDAG == 0 {
		if hops := s.st.Policy[string(pkt.Dst)]; len(hops) > 0 {
			if p, ok := s.pick(dh, set, hops); ok {
				pkt.Flags |= flagInDAG
				return emitData(p, pkt, list), true
			}
			pkt.Flags |= flagOffDAG
		} else if pkt.Flags&flagInDAG != 0 {
			pkt.Flags |= flagOffDAG
		}
	}
	for p := range s.st.Ports {
		if s.portUsable(p) && s.st.Ports[p].Neighbor == pkt.Dst {
			return emitData(p, pkt, list), true
		}
	}
	if p, ok := s.pick(dh, set, nil); ok {
		return emitData(p, pkt, list), true
	}
	if len(list) > 0 {
		// Carried failures may be stale (links recovered): retry on own view.
		if p, ok := s.pick(dh, nil, nil); ok {
			return emitData(p, pkt, nil), true
		}
	}
	return nil, false
}

func (s *switchNode) buffer(now sim.Tick, pkt sim.Packet) {
	if len(s.st.Buf) >= bufCap {
		s.st.Buf = s.st.Buf[1:]
	}
	s.st.Buf = append(s.st.Buf, bufPkt{Pkt: pkt.Clone(), At: int64(now)})
}

func (s *switchNode) drainBuffer(now sim.Tick) []sim.EmitAction {
	if len(s.st.Buf) == 0 {
		return nil
	}
	var acts []sim.EmitAction
	keep := s.st.Buf[:0]
	for _, b := range s.st.Buf {
		if int64(now)-b.At > bufTTL {
			continue
		}
		a, ok := s.route(now, b.Pkt)
		if ok {
			acts = append(acts, a...)
		} else {
			keep = append(keep, b)
		}
	}
	s.st.Buf = keep
	if len(keep) == 0 {
		s.st.Buf = nil
	}
	return acts
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	if pkt.Kind == sim.PacketControl {
		return s.handleLSA(now, inPort, pkt.Meta)
	}
	acts, ok := s.route(now, pkt)
	if !ok {
		s.buffer(now, pkt)
	}
	return acts
}

func (s *switchNode) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	if port < 0 || port >= len(s.st.Ports) {
		return nil
	}
	s.st.Ports[port].Up = up
	if !up {
		s.st.DownAt[port] = int64(now)
	}
	acts := s.originate()
	if up {
		acts = append(acts, s.syncTo(port)...)
	}
	return append(acts, s.drainBuffer(now)...)
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	var acts []sim.EmitAction
	if s.st.LastRefresh > t {
		s.st.LastRefresh = neverTick
	}
	if s.st.LastSync > t {
		s.st.LastSync = neverTick
	}
	cur, have := s.st.LSDB[s.me]
	switch {
	case !s.st.Started || !have || cur.Seq != s.st.Seq || !equalU32(cur.Nbrs, s.myNbrs()):
		s.st.Started = true
		s.st.LastRefresh = t
		if s.st.LastSync == neverTick {
			s.st.LastSync = t
		}
		acts = s.originate()
	case t-s.st.LastSync >= syncEvery:
		s.st.LastSync, s.st.LastRefresh = t, t
		for p := range s.st.Ports {
			acts = append(acts, s.syncTo(p)...)
		}
	case t-s.st.LastRefresh >= refreshEvery:
		s.st.LastRefresh = t
		acts = s.floodLSA(s.me, -1)
	}
	return append(acts, s.drainBuffer(now)...)
}

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	var hops []int
	for _, p := range nextHops {
		if p >= 0 && p < len(s.st.Ports) && !s.st.Ports[p].IsCtrl && !containsInt(hops, p) {
			hops = append(hops, p)
		}
	}
	if dest == s.cfg.ID || len(hops) == 0 {
		delete(s.st.Policy, string(dest))
	} else {
		s.st.Policy[string(dest)] = hops
	}
	return s.drainBuffer(now)
}

func containsInt(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

func (s *switchNode) SnapshotState() []byte {
	b, err := json.Marshal(&s.st)
	if err != nil {
		return nil
	}
	return b
}

// RestoreState replaces state from a snapshot, sanitizing anything that
// violates local invariants. Inconsistent own-LSA state is repaired on the
// next tick; stale remote LSAs are superseded by in-band flooding.
func (s *switchNode) RestoreState(data []byte) {
	var ns swState
	if err := json.Unmarshal(data, &ns); err != nil {
		ns = swState{}
	}
	ports := make([]sim.PortInfo, len(s.cfg.Ports))
	for i, cp := range s.cfg.Ports {
		ports[i] = cp
		if i < len(ns.Ports) {
			ports[i].Up = ns.Ports[i].Up
		} else if i < len(s.st.Ports) {
			ports[i].Up = s.st.Ports[i].Up
		}
	}
	ns.Ports = ports
	if len(ns.DownAt) != len(ports) {
		d := make([]int64, len(ports))
		for i := range d {
			d[i] = neverTick
			if i < len(ns.DownAt) {
				d[i] = ns.DownAt[i]
			}
		}
		ns.DownAt = d
	}
	if ns.LSDB == nil {
		ns.LSDB = map[uint32]lsa{}
	}
	for k, l := range ns.LSDB {
		if len(l.Nbrs) > maxNbrs {
			l.Nbrs = l.Nbrs[:maxNbrs]
			ns.LSDB[k] = l
		}
	}
	if ns.Policy == nil {
		ns.Policy = map[string][]int{}
	}
	for k, hops := range ns.Policy {
		var ok []int
		for _, p := range hops {
			if p >= 0 && p < len(ports) && !containsInt(ok, p) {
				ok = append(ok, p)
			}
		}
		if len(ok) == 0 || k == string(s.cfg.ID) {
			delete(ns.Policy, k)
		} else if len(ok) != len(hops) {
			ns.Policy[k] = ok
		}
	}
	if len(ns.Buf) > bufCap {
		ns.Buf = ns.Buf[len(ns.Buf)-bufCap:]
	}
	keep := ns.Buf[:0]
	for _, b := range ns.Buf {
		if b.Pkt.Kind == sim.PacketData {
			keep = append(keep, b)
		}
	}
	ns.Buf = keep
	if len(ns.Buf) == 0 {
		ns.Buf = nil
	}
	s.st = ns
	s.invalidate()
}

func (s *switchNode) StateBytes() int {
	n := 64 + 24*len(s.st.Ports)
	for _, l := range s.st.LSDB {
		n += 12 + 4*len(l.Nbrs)
	}
	for k, hops := range s.st.Policy {
		n += len(k) + 8*len(hops)
	}
	for _, b := range s.st.Buf {
		n += 64 + len(b.Pkt.Meta) + len(b.Pkt.Payload) + len(b.Pkt.Src) + len(b.Pkt.Dst)
	}
	return n
}

// ---------------------------------------------------------------------------
// Controller and EdgeTP are unused in this boundary (no controllers, single
// domain); minimal inert implementations satisfy the factory interface.

type controller struct{ cfg sim.ControllerConfig }

func (c *controller) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction { return nil }
func (c *controller) OnTick(now sim.Tick) []sim.EmitAction                   { return nil }
func (c *controller) SetPolicy(now sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	return nil
}
func (c *controller) LiveView() sim.ControllerView {
	return sim.ControllerView{ActiveControllers: []sim.NodeID{c.cfg.ID}}
}
func (c *controller) SnapshotState() []byte    { return []byte("{}") }
func (c *controller) RestoreState(data []byte) {}

type edgeTP struct{ cfg sim.EdgeTPConfig }

func (e *edgeTP) BootstrapHost(hostID sim.NodeID) sim.BootstrapInfo {
	return sim.BootstrapInfo{
		SupportedArchs: append([]sim.ArchID(nil), e.cfg.SupportedArchs...),
		DefaultArch:    e.cfg.DefaultArch,
	}
}
func (e *edgeTP) ProbePeer(peerPort int) sim.PeerProbeResult { return sim.PeerProbeResult{} }
func (e *edgeTP) OnHostSend(now sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	return nil
}
func (e *edgeTP) OnPeerPacket(now sim.Tick, peerPort int, frame sim.PeerFrame) []sim.EdgeAction {
	return nil
}
func (e *edgeTP) OnInternalPacket(now sim.Tick, pkt sim.Packet) []sim.EdgeAction { return nil }
func (e *edgeTP) OnTick(now sim.Tick) []sim.EdgeAction                          { return nil }
func (e *edgeTP) SnapshotState() []byte                                         { return []byte("{}") }
func (e *edgeTP) RestoreState(data []byte)                                      {}
