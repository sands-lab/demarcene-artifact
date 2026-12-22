// Package candidate implements a survivable single-domain forwarding plane.
//
// Design:
//   - In-band link-state: every switch floods a compact LSA (fnv32 node hashes)
//     whenever its local port state changes; on link-up the endpoints swap
//     LSDB digests and run a full sync only if their databases differ.
//     LSAs are bundled into as few control packets as fit in Meta, and floods
//     are coalesced: local link news goes out immediately, relayed LSAs are
//     merged into one flood per tick, and never relayed to advertised
//     neighbors of the origin or of the flooding neighbor (they already got
//     it from that flood; unicast syncs are relayed fully). A rare LSDB digest to
//     neighbors triggers a full sync only on mismatch (repairs lost control
//     packets). A link is used only if both ends list it.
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
	"bytes"
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"slices"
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
	digestEvery     = 4000  // send an LSDB digest to neighbors (sync on mismatch)
	failCarryWindow = 150   // how long a local link failure is carried in packets
	bufCap          = 256   // max buffered unroutable packets
	bufTTL          = 20000 // ticks a buffered packet may wait
	maxCarried      = 60    // max failed links carried in Meta
	lsaHdr          = 9     // origin(4) seq(4) count(1)
	maxNbrs         = (sim.MaxMetaBytes - 1 - lsaHdr) / 4
	maxLSDB         = 4096
	maxDistCache    = 256
	defaultTTL      = 64
	ctrlTTL         = 4
	neverTick       = int64(-1) << 40

	metaLSA    = 0xA1
	metaDigest = 0xA2
	metaData   = 0xD1

	digestWant = 1 << 0 // receiver replies with its own digest on mismatch
	digestExcl = 1 << 1 // digest omits both link endpoints' LSAs

	flagInit   = 1 << 0
	flagInDAG  = 1 << 1
	flagOffDAG = 1 << 2

	ctrlFlood = 1 << 0  // control Flags: LSA bundle is a flood (not a unicast sync)
	pendSync  = 1 << 20 // Pend value bit: origin was learned via unicast sync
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
	Seq  uint32   `json:"s"`
	Nbrs []uint32 `json:"n"`
}

// An LSA bundle is metaLSA followed by entries origin|seq|count|nbrs...
func encodeEntry(origin uint32, l lsa) []byte {
	n := len(l.Nbrs)
	if n > maxNbrs {
		n = maxNbrs
	}
	b := make([]byte, lsaHdr+4*n)
	binary.BigEndian.PutUint32(b[0:4], origin)
	binary.BigEndian.PutUint32(b[4:8], l.Seq)
	b[8] = byte(n)
	for i := 0; i < n; i++ {
		binary.BigEndian.PutUint32(b[lsaHdr+4*i:], l.Nbrs[i])
	}
	return b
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
	Ports      []sim.PortInfo      `json:"ports"`
	Down       map[int]int64       `json:"down"` // recently failed port -> fail time
	Seq        uint32              `json:"seq"`
	LSDB       map[uint32]lsa      `json:"lsdb"`
	Pend       map[uint32]int      `json:"pend"`   // origins awaiting flood -> port learned on
	Policy     map[uint32][]uint16 `json:"policy"` // dest hash -> DAG next-hop ports
	Buf        []bufPkt            `json:"buf"`
	Started    bool                `json:"started"`
	DigestDue  bool                `json:"digest_due"`
	LastDigest int64               `json:"last_digest"`
	LastFlood  int64               `json:"last_flood"`
	LastTick   int64               `json:"last_tick"`
	TickGap    int64               `json:"tick_gap"` // observed OnTick period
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
		Ports:      append([]sim.PortInfo(nil), cfg.Ports...),
		Down:       map[int]int64{},
		LSDB:       map[uint32]lsa{},
		Pend:       map[uint32]int{},
		Policy:     map[uint32][]uint16{},
		LastDigest: neverTick,
		LastFlood:  neverTick,
		LastTick:   neverTick,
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

// sendLSAs emits the current LSDB entries of origins on port, packed into as
// few control packets as Meta allows.
func (s *switchNode) sendLSAs(port int, origins []uint32, flood bool) []sim.EmitAction {
	var acts []sim.EmitAction
	cur := []byte{metaLSA}
	emit := func() {
		a := s.ctrlTo(port, cur)
		if flood {
			a.Packet.Flags = ctrlFlood
		}
		acts = append(acts, a)
	}
	for _, o := range origins {
		l, ok := s.st.LSDB[o]
		if !ok {
			continue
		}
		e := encodeEntry(o, l)
		if len(cur)+len(e) > sim.MaxMetaBytes {
			emit()
			cur = []byte{metaLSA}
		}
		cur = append(cur, e...)
	}
	if len(cur) > 1 {
		emit()
	}
	return acts
}

// skipRelay reports whether the neighbor on port p already has origin k's
// pending LSA: it sent it to us, or it is an advertised neighbor of the
// origin or of the neighbor that flooded it to us (both flood to every
// neighbor they advertise). Unicast syncs give no such guarantee.
func (s *switchNode) skipRelay(k uint32, p int) bool {
	if s.nh[p] == k {
		return true
	}
	v := s.st.Pend[k]
	if k == s.me || v < 0 {
		return false
	}
	from := v &^ pendSync
	if from == p {
		return true
	}
	if v&pendSync != 0 {
		return false
	}
	return containsU32(s.st.LSDB[k].Nbrs, s.nh[p]) ||
		(from < len(s.nh) && containsU32(s.st.LSDB[s.nh[from]].Nbrs, s.nh[p]))
}

// flush floods all pending origins (except back toward where each was learned).
func (s *switchNode) flush(now sim.Tick) []sim.EmitAction {
	if len(s.st.Pend) == 0 {
		return nil
	}
	s.st.LastFlood = int64(now)
	keys := make([]uint32, 0, len(s.st.Pend))
	for k := range s.st.Pend {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	var acts []sim.EmitAction
	for p := range s.st.Ports {
		if !s.portUsable(p) {
			continue
		}
		var origins []uint32
		for _, k := range keys {
			if !s.skipRelay(k, p) {
				origins = append(origins, k)
			}
		}
		acts = append(acts, s.sendLSAs(p, origins, true)...)
	}
	s.st.Pend = map[uint32]int{}
	return acts
}

// maybeFlush coalesces relayed updates into the next tick's flood when OnTick
// runs every tick (at most one tick of extra delay); otherwise it floods
// immediately unless a flood already went out this tick.
func (s *switchNode) maybeFlush(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	if s.st.LastFlood == t || (s.st.TickGap == 1 && t-s.st.LastTick <= 1) {
		return nil
	}
	return s.flush(now)
}

func (s *switchNode) lsdbKeys() []uint32 {
	keys := make([]uint32, 0, len(s.st.LSDB))
	for k := range s.st.LSDB {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i] < keys[j] })
	return keys
}

func (s *switchNode) syncTo(port int) []sim.EmitAction {
	if !s.portUsable(port) {
		return nil
	}
	return s.sendLSAs(port, s.lsdbKeys(), false)
}

// digest summarizes the LSDB as (origin, seq) pairs; neighbors exchanging
// equal digests hold identical databases, so no full sync is needed. With
// digestExcl the two link endpoints are left out: their fresh LSAs are
// flooded directly across the link anyway.
func (s *switchNode) digest(mode byte, peer uint32) []byte {
	h := fnv.New64a()
	var b [8]byte
	for _, k := range s.lsdbKeys() {
		if mode&digestExcl != 0 && (k == s.me || k == peer) {
			continue
		}
		binary.BigEndian.PutUint32(b[:4], k)
		binary.BigEndian.PutUint32(b[4:], s.st.LSDB[k].Seq)
		h.Write(b[:])
	}
	out := make([]byte, 10)
	out[0] = metaDigest
	out[1] = mode
	binary.BigEndian.PutUint64(out[2:], h.Sum64())
	return out
}

// handleDigest answers a mismatching neighbor digest with a full sync; the
// neighbor then adopts newer entries and echoes back any it holds newer. If
// asked (digestWant), a digest is returned too so the neighbor can sync
// entries we lack.
func (s *switchNode) handleDigest(inPort int, meta []byte) []sim.EmitAction {
	if len(meta) != 10 || inPort < 0 || inPort >= len(s.nh) {
		return nil
	}
	mode := meta[1]
	if bytes.Equal(meta[2:], s.digest(mode, s.nh[inPort])[2:]) {
		return nil
	}
	acts := s.syncTo(inPort)
	if mode&digestWant != 0 && s.portUsable(inPort) {
		acts = append(acts, s.ctrlTo(inPort, s.digest(mode&^digestWant, s.nh[inPort])))
	}
	return acts
}

// originate refreshes my own LSA and queues it for flooding on all ports.
func (s *switchNode) originate() {
	s.st.Seq++
	s.st.LSDB[s.me] = lsa{Seq: s.st.Seq, Nbrs: s.myNbrs()}
	s.st.Pend[s.me] = -1
	s.invalidate()
}

func (s *switchNode) handleLSA(now sim.Tick, inPort int, b []byte, flood bool) []sim.EmitAction {
	if len(b) < 1 || b[0] != metaLSA || inPort < 0 {
		return nil
	}
	from := inPort
	if !flood {
		from |= pendSync
	}
	var reply []uint32
	changed, reorig := false, false
	for i := 1; i+lsaHdr <= len(b); {
		o := binary.BigEndian.Uint32(b[i:])
		l := lsa{Seq: binary.BigEndian.Uint32(b[i+4:])}
		n := int(b[i+8])
		end := i + lsaHdr + 4*n
		if n > maxNbrs || end > len(b) {
			break
		}
		l.Nbrs = make([]uint32, n)
		for j := range l.Nbrs {
			l.Nbrs[j] = binary.BigEndian.Uint32(b[i+lsaHdr+4*j:])
		}
		i = end
		if o == s.me {
			if l.Seq > s.st.Seq || (l.Seq == s.st.Seq && !equalU32(l.Nbrs, s.st.LSDB[s.me].Nbrs)) {
				s.st.Seq = l.Seq
				reorig = true
			}
			continue
		}
		cur, have := s.st.LSDB[o]
		switch {
		case have && l.Seq < cur.Seq:
			reply = append(reply, o)
		case have && l.Seq == cur.Seq:
		case !have && len(s.st.LSDB) >= maxLSDB:
		default:
			s.st.LSDB[o] = l
			s.st.Pend[o] = from
			changed = true
		}
	}
	var acts []sim.EmitAction
	if len(reply) > 0 && s.portUsable(inPort) {
		acts = s.sendLSAs(inPort, reply, false)
	}
	if reorig {
		s.originate()
	}
	if !changed && !reorig {
		return acts
	}
	s.invalidate()
	acts = append(acts, s.maybeFlush(now)...)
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
func (s *switchNode) pick(dst uint32, excl map[uint64]bool, cands []uint16) (int, bool) {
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
			consider(int(p))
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
		if at, ok := s.st.Down[p]; ok && !s.st.Ports[p].Up && int64(now)-at < failCarryWindow {
			e := edgeKey(s.me, s.nh[p])
			if !set[e] {
				set[e] = true
				list = append(list, e)
			}
		}
	}

	dh := hid(pkt.Dst)
	if pkt.Flags&flagOffDAG == 0 {
		if hops := s.st.Policy[dh]; len(hops) > 0 {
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
		if len(pkt.Meta) > 0 && pkt.Meta[0] == metaDigest {
			return s.handleDigest(inPort, pkt.Meta)
		}
		return s.handleLSA(now, inPort, pkt.Meta, pkt.Flags&ctrlFlood != 0)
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
	if up {
		delete(s.st.Down, port)
	} else {
		s.st.Down[port] = int64(now)
	}
	s.originate()
	var acts []sim.EmitAction
	if s.st.LastFlood != int64(now) {
		// Local link news is urgent: flood now, never deferred.
		acts = s.flush(now)
	}
	if up && s.portUsable(port) {
		// Cheap digest handshake instead of a full sync; databases are
		// exchanged only if they actually differ.
		acts = append(acts, s.ctrlTo(port, s.digest(digestWant|digestExcl, s.nh[port])))
	}
	return append(acts, s.drainBuffer(now)...)
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	if s.st.LastTick != neverTick {
		s.st.TickGap = t - s.st.LastTick
	}
	s.st.LastTick = t
	for p, at := range s.st.Down {
		if t-at >= failCarryWindow {
			delete(s.st.Down, p)
		}
	}
	if s.st.LastDigest > t || s.st.LastDigest == neverTick {
		s.st.LastDigest = t
	}
	cur, have := s.st.LSDB[s.me]
	if !s.st.Started || !have || cur.Seq != s.st.Seq || !equalU32(cur.Nbrs, s.myNbrs()) {
		s.st.Started = true
		s.originate()
	}
	acts := s.flush(now)
	if s.st.DigestDue || t-s.st.LastDigest >= digestEvery {
		s.st.DigestDue = false
		s.st.LastDigest = t
		d := s.digest(0, 0)
		for p := range s.st.Ports {
			if s.portUsable(p) {
				acts = append(acts, s.ctrlTo(p, append([]byte(nil), d...)))
			}
		}
	}
	return append(acts, s.drainBuffer(now)...)
}

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	var hops []uint16
	for _, p := range nextHops {
		if p >= 0 && p < len(s.st.Ports) && !s.st.Ports[p].IsCtrl && !slices.Contains(hops, uint16(p)) {
			hops = append(hops, uint16(p))
		}
	}
	if dest == s.cfg.ID || len(hops) == 0 {
		delete(s.st.Policy, hid(dest))
	} else {
		s.st.Policy[hid(dest)] = hops
	}
	return s.drainBuffer(now)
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
	if ns.Down == nil {
		ns.Down = map[int]int64{}
	}
	for p := range ns.Down {
		if p < 0 || p >= len(ports) {
			delete(ns.Down, p)
		}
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
	if ns.Pend == nil {
		ns.Pend = map[uint32]int{}
	}
	// Restored LSDB may be corrupt: cross-check with neighbors on next tick.
	ns.DigestDue = true
	if ns.Policy == nil {
		ns.Policy = map[uint32][]uint16{}
	}
	for k, hops := range ns.Policy {
		var ok []uint16
		for _, p := range hops {
			if int(p) < len(ports) && !slices.Contains(ok, p) {
				ok = append(ok, p)
			}
		}
		if len(ok) == 0 || k == s.me {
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
	// Fixed scalars (seq, timers, flags) plus per-port up bit and recent
	// failure times; neighbor identities come from the immutable config.
	n := 40 + len(s.st.Ports) + 10*len(s.st.Down)
	for _, l := range s.st.LSDB {
		n += 8 + 4*len(l.Nbrs)
	}
	n += 8 * len(s.st.Pend)
	for _, hops := range s.st.Policy {
		n += 4 + 2*len(hops)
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
