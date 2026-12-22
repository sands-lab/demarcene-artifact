package candidate

import (
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"sort"
	"strconv"

	"netcompose/pkg/sim"
)

// Factory builds the interior: a flooded link-state/beacon intradomain plane
// (switches + in-band controllers) and a self-contained edge processor that
// multiplexes architectures across peering links (tunneling over legacy IPv4).
type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "b3-extensible-interdomain" }

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode { return newSwitch(cfg) }

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return newController(cfg)
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP { return newEdgeTP(cfg) }

const (
	lsaPeriod   = 120  // ticks between periodic link-state refreshes (changes are event-triggered)
	trigGap     = 2    // min ticks between failure-triggered re-advertisements
	liveTimeout = 400  // ticks after which an unrefreshed entry is stale
	routeHold   = 600  // stale routes keep forwarding (on a live port) until this age
	seqSlack    = 2    // tolerated clock skew for sequence numbers (seq = origination tick)
	policeBurst = 16   // token bucket for data that abuses the reserved priority queue
	policeMax   = 64   // max tracked sources of priority-abusing data
	polPeriod   = 300  // ticks between full controller policy refreshes (topology changes push diffs)
	polHold     = 1000 // lifetime of a policy next-hop entry on a switch
	defaultTTL  = 64   // hop budget for interior packets
	maxHops     = 255  // drop beacons that have travelled implausibly far
	dedupSize   = 8    // ring of recently delivered data packet IDs

	flagTTLInit = 1

	msgLSA    = 1
	msgPolicy = 2

	peerHeaderBytes = 20
	reasmTimeout    = 200
	maxReasm        = 1024
	shimMagic       = "\xb3XA1"

	macBytes = 8
)

// ---------------------------------------------------------------------------
// Meta codec

type wbuf struct{ b []byte }

func (w *wbuf) u8(v byte) { w.b = append(w.b, v) }
func (w *wbuf) u16(v int) { w.b = append(w.b, byte(v>>8), byte(v)) }
func (w *wbuf) u64(v uint64) {
	var t [8]byte
	binary.BigEndian.PutUint64(t[:], v)
	w.b = append(w.b, t[:]...)
}
func (w *wbuf) str(s string) {
	if len(s) > 0xffff {
		s = s[:0xffff]
	}
	w.u16(len(s))
	w.b = append(w.b, s...)
}

type rbuf struct {
	b   []byte
	bad bool
}

func (r *rbuf) u8() byte {
	if len(r.b) < 1 {
		r.bad = true
		return 0
	}
	v := r.b[0]
	r.b = r.b[1:]
	return v
}

func (r *rbuf) u16() int {
	if len(r.b) < 2 {
		r.bad = true
		return 0
	}
	v := int(r.b[0])<<8 | int(r.b[1])
	r.b = r.b[2:]
	return v
}

func (r *rbuf) u64() uint64 {
	if len(r.b) < 8 {
		r.bad = true
		return 0
	}
	v := binary.BigEndian.Uint64(r.b[:8])
	r.b = r.b[8:]
	return v
}

func (r *rbuf) str() string {
	n := r.u16()
	if r.bad || len(r.b) < n {
		r.bad = true
		return ""
	}
	s := string(r.b[:n])
	r.b = r.b[n:]
	return s
}

type lsa struct {
	origin sim.NodeID
	ctrl   bool
	trig   bool // origin lost a link: receivers re-advertise immediately
	seq    uint64
	hops   int
	nbrs   []sim.NodeID
	stubs  []sim.NodeID // attached neighbors that originate no LSAs (e.g. edge nodes)
}

func encodeLSA(l lsa) []byte {
	w := &wbuf{}
	w.u8(msgLSA)
	w.str(string(l.origin))
	var fl byte
	if l.ctrl {
		fl |= 1
	}
	if l.trig {
		fl |= 2
	}
	w.u8(fl)
	w.u64(l.seq)
	w.u16(l.hops)
	size := len(w.b) + 4
	for _, list := range [][]sim.NodeID{l.nbrs, l.stubs} {
		var keep []sim.NodeID
		for _, n := range list {
			if size+2+len(n) > sim.MaxMetaBytes-macBytes {
				break
			}
			size += 2 + len(n)
			keep = append(keep, n)
		}
		w.u16(len(keep))
		for _, n := range keep {
			w.str(string(n))
		}
	}
	return w.b
}

func decodeLSA(meta []byte) (lsa, bool) {
	r := &rbuf{b: meta}
	if r.u8() != msgLSA {
		return lsa{}, false
	}
	var l lsa
	l.origin = sim.NodeID(r.str())
	fl := r.u8()
	l.ctrl = fl&1 != 0
	l.trig = fl&2 != 0
	l.seq = r.u64()
	l.hops = r.u16()
	n := r.u16()
	for i := 0; i < n && !r.bad; i++ {
		l.nbrs = append(l.nbrs, sim.NodeID(r.str()))
	}
	if !r.bad && len(r.b) > 0 {
		n = r.u16()
		for i := 0; i < n && !r.bad; i++ {
			l.stubs = append(l.stubs, sim.NodeID(r.str()))
		}
	}
	return l, !r.bad
}

func encodePolicy(dest, nbr sim.NodeID) []byte {
	w := &wbuf{}
	w.u8(msgPolicy)
	w.str(string(dest))
	w.str(string(nbr))
	return w.b
}

func decodePolicy(meta []byte) (sim.NodeID, sim.NodeID, bool) {
	r := &rbuf{b: meta}
	if r.u8() != msgPolicy {
		return "", "", false
	}
	d := sim.NodeID(r.str())
	n := sim.NodeID(r.str())
	return d, n, !r.bad
}

// macOf keys a control packet's addressing and body with the domain secret so
// that forged or foreign control traffic is discarded at the first switch and
// can never occupy the priority queue beyond one hop.
func macOf(secret string, src, dst sim.NodeID, epoch uint64, body []byte) uint64 {
	h := fnv.New64a()
	h.Write([]byte(secret))
	h.Write([]byte{0})
	h.Write([]byte(src))
	h.Write([]byte{0})
	h.Write([]byte(dst))
	h.Write([]byte{0})
	var t [8]byte
	binary.BigEndian.PutUint64(t[:], epoch)
	h.Write(t[:])
	h.Write(body)
	return h.Sum64()
}

// verifyControl returns the authenticated control body of pkt.
func verifyControl(secret string, pkt sim.Packet) ([]byte, bool) {
	if pkt.Kind != sim.PacketControl || len(pkt.Meta) <= macBytes {
		return nil, false
	}
	body := pkt.Meta[:len(pkt.Meta)-macBytes]
	tag := binary.BigEndian.Uint64(pkt.Meta[len(pkt.Meta)-macBytes:])
	return body, tag == macOf(secret, pkt.Src, pkt.Dst, pkt.Epoch, body)
}

func controlPacket(secret string, src, dst sim.NodeID, seq uint64, body []byte) sim.Packet {
	meta := make([]byte, len(body), len(body)+macBytes)
	copy(meta, body)
	var t [8]byte
	binary.BigEndian.PutUint64(t[:], macOf(secret, src, dst, seq, body))
	return sim.Packet{
		Kind:     sim.PacketControl,
		Priority: 1,
		Src:      src,
		Dst:      dst,
		TTL:      defaultTTL,
		Epoch:    seq,
		Flags:    flagTTLInit,
		Meta:     append(meta, t[:]...),
	}
}

// ---------------------------------------------------------------------------
// Switch

type route struct {
	Seq  uint64
	Hops int
	Port int
	Seen int64
}

type polEntry struct {
	Nbr sim.NodeID
	Exp int64
}

// stubEntry maps a non-originating node (e.g. an edge processor) to the switch
// that advertised it as an attached neighbor.
type stubEntry struct {
	Via  sim.NodeID
	Seen int64
}

type bucket struct {
	Tok  int
	Last int64
}

type switchState struct {
	Up       []bool
	Routes   map[sim.NodeID]route
	Stubs    map[sim.NodeID]stubEntry
	Pol      map[sim.NodeID]polEntry
	DAG      map[sim.NodeID][]int
	Police   map[sim.NodeID]bucket
	Dedup    []uint64
	DedupPos int
	LastOrig int64
	NextOrig int64
	Origd    bool
}

type switchNode struct {
	id     sim.NodeID
	secret string
	nbr    []sim.NodeID
	isCtrl []bool
	cfgUp  []bool
	resync bool // state was restored: ask the domain to re-advertise at once
	st     switchState
}

func newSwitch(cfg sim.SwitchConfig) *switchNode {
	n := 0
	for _, p := range cfg.Ports {
		if p.Port+1 > n {
			n = p.Port + 1
		}
	}
	s := &switchNode{
		id:     cfg.ID,
		secret: cfg.DomainSecret,
		nbr:    make([]sim.NodeID, n),
		isCtrl: make([]bool, n),
		cfgUp:  make([]bool, n),
	}
	for _, p := range cfg.Ports {
		if p.Port < 0 {
			continue
		}
		s.nbr[p.Port] = p.Neighbor
		s.isCtrl[p.Port] = p.IsCtrl
		s.cfgUp[p.Port] = p.Up
	}
	s.reset(s.cfgUp)
	return s
}

func (s *switchNode) reset(up []bool) {
	s.st = switchState{
		Up:     append([]bool(nil), up...),
		Routes: map[sim.NodeID]route{},
		Stubs:  map[sim.NodeID]stubEntry{},
		Pol:    map[sim.NodeID]polEntry{},
		DAG:    map[sim.NodeID][]int{},
		Police: map[sim.NodeID]bucket{},
		Dedup:  make([]uint64, dedupSize),
	}
}

// admit charges one priority-abusing data packet to its source's token bucket
// (refilled at one packet per tick); excess and unknown overflow are dropped.
func (s *switchNode) admit(t int64, src sim.NodeID) bool {
	b, ok := s.st.Police[src]
	if !ok {
		if len(s.st.Police) >= policeMax {
			return false
		}
		b = bucket{Tok: policeBurst, Last: t}
	}
	if b.Last > t || b.Last < t-policeBurst {
		b.Last = t - policeBurst
	}
	b.Tok += int(t - b.Last)
	if b.Tok > policeBurst {
		b.Tok = policeBurst
	}
	b.Last = t
	ok = b.Tok > 0
	if ok {
		b.Tok--
	}
	s.st.Police[src] = b
	return ok
}

// usable reports whether a (possibly stale) route may still carry data.
func (s *switchNode) usable(t int64, r route) bool {
	return r.Seen <= t && t-r.Seen <= routeHold && r.Seq <= uint64(t)+seqSlack &&
		r.Port >= 0 && r.Port < len(s.nbr)
}

// jitter de-synchronizes periodic beacons across switches (lsaPeriod ±2).
func jitter(id sim.NodeID, t int64) int64 {
	h := fnv.New32a()
	h.Write([]byte(id))
	h.Write([]byte(strconv.FormatInt(t, 10)))
	return int64(h.Sum32()%5) - 2
}

func (s *switchNode) up(p int) bool { return p >= 0 && p < len(s.st.Up) && s.st.Up[p] }

func (s *switchNode) portTo(n sim.NodeID) int {
	if n == "" {
		return -1
	}
	for p, nb := range s.nbr {
		if nb == n && s.up(p) {
			return p
		}
	}
	return -1
}

func (s *switchNode) validRoute(t int64, r route) bool {
	return r.Seen <= t && t-r.Seen <= liveTimeout && r.Seq <= uint64(t)+seqSlack &&
		r.Port >= 0 && r.Port < len(s.nbr)
}

func (s *switchNode) seen(id uint64) bool {
	for _, v := range s.st.Dedup {
		if v == id {
			return true
		}
	}
	return false
}

func (s *switchNode) remember(id uint64) {
	if len(s.st.Dedup) != dedupSize {
		s.st.Dedup = make([]uint64, dedupSize)
	}
	if s.st.DedupPos < 0 || s.st.DedupPos >= dedupSize {
		s.st.DedupPos = 0
	}
	s.st.Dedup[s.st.DedupPos] = id
	s.st.DedupPos = (s.st.DedupPos + 1) % dedupSize
}

func (s *switchNode) originate(t int64, trig bool) []sim.EmitAction {
	s.st.LastOrig = t
	s.st.NextOrig = t + lsaPeriod + jitter(s.id, t)
	s.st.Origd = true
	var nbrs, stubs []sim.NodeID
	for p, nb := range s.nbr {
		if s.up(p) && nb != "" {
			nbrs = append(nbrs, nb)
			if r, ok := s.st.Routes[nb]; !s.isCtrl[p] && (!ok || r.Hops != 1 || !s.validRoute(t, r)) {
				stubs = append(stubs, nb)
			}
		}
	}
	pkt := controlPacket(s.secret, s.id, "", uint64(t), encodeLSA(lsa{origin: s.id, trig: trig, seq: uint64(t), nbrs: nbrs, stubs: stubs}))
	var out []sim.EmitAction
	for p := range s.nbr {
		if s.up(p) {
			out = append(out, sim.EmitAction{OutPort: p, Packet: pkt.Clone()})
		}
	}
	return out
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	t := int64(now)
	if pkt.Kind != sim.PacketData {
		// Only authenticated domain control traffic is processed or relayed.
		body, ok := verifyControl(s.secret, pkt)
		if !ok || len(body) == 0 {
			return nil
		}
		if inPort >= 0 && inPort < len(s.st.Up) {
			s.st.Up[inPort] = true // authenticated traffic on a port is evidence the link is up
		}
		switch body[0] {
		case msgLSA:
			return s.handleLSA(t, inPort, body)
		case msgPolicy:
			if pkt.Dst == s.id {
				if d, n, ok := decodePolicy(body); ok && d != "" {
					if n == "" {
						delete(s.st.Pol, d)
					} else {
						s.st.Pol[d] = polEntry{Nbr: n, Exp: t + polHold}
					}
				}
				return nil
			}
			return s.forward(t, pkt)
		}
		return nil
	}
	if pkt.Priority != 0 && pkt.Flags&flagTTLInit == 0 && !s.admit(t, pkt.Src) {
		return nil
	}
	pkt.Priority = 0 // data never rides the reserved control queue
	if inPort >= 0 && inPort < len(s.st.Up) {
		s.st.Up[inPort] = true
	}
	if pkt.Dst == s.id {
		if pkt.ID != 0 {
			if s.seen(pkt.ID) {
				return nil
			}
			s.remember(pkt.ID)
		}
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
	}
	return s.forward(t, pkt)
}

func (s *switchNode) handleLSA(t int64, inPort int, body []byte) []sim.EmitAction {
	l, ok := decodeLSA(body)
	if !ok || l.origin == "" || l.origin == s.id || inPort < 0 || inPort >= len(s.nbr) {
		return nil
	}
	if l.seq > uint64(t)+seqSlack || l.hops >= maxHops {
		return nil
	}
	hops := l.hops + 1
	e, have := s.st.Routes[l.origin]
	fresh := !have || !s.validRoute(t, e) || l.seq > e.Seq
	if !fresh {
		// Same generation via a shorter path: adopt it locally, but do not
		// re-flood (keeps control overhead to one copy per link per LSA).
		if l.seq == e.Seq && hops < e.Hops {
			s.st.Routes[l.origin] = route{Seq: l.seq, Hops: hops, Port: inPort, Seen: e.Seen}
		}
		return nil
	}
	s.st.Routes[l.origin] = route{Seq: l.seq, Hops: hops, Port: inPort, Seen: t}
	for _, n := range l.stubs {
		if n != "" && n != s.id {
			s.st.Stubs[n] = stubEntry{Via: l.origin, Seen: t}
		}
	}
	l.hops = hops
	pkt := controlPacket(s.secret, l.origin, "", l.seq, encodeLSA(l))
	var out []sim.EmitAction
	for p := range s.nbr {
		if p != inPort && s.up(p) {
			out = append(out, sim.EmitAction{OutPort: p, Packet: pkt.Clone()})
		}
	}
	if l.trig && (!s.st.Origd || t-s.st.LastOrig >= trigGap || s.st.LastOrig > t) {
		out = append(out, s.originate(t, false)...)
	}
	return out
}

func (s *switchNode) lookup(t int64, dst sim.NodeID, id uint64) int {
	if hops, ok := s.st.DAG[dst]; ok {
		var live []int
		for _, p := range hops {
			if s.up(p) {
				live = append(live, p)
			}
		}
		if len(live) > 0 {
			return live[int(id%uint64(len(live)))]
		}
	}
	if pe, ok := s.st.Pol[dst]; ok && pe.Exp >= t && pe.Exp <= t+polHold {
		if p := s.portTo(pe.Nbr); p >= 0 {
			return p
		}
	}
	if p := s.portTo(dst); p >= 0 {
		return p
	}
	if r, ok := s.st.Routes[dst]; ok && s.usable(t, r) && s.up(r.Port) {
		return r.Port
	}
	if se, ok := s.st.Stubs[dst]; ok && se.Seen <= t && t-se.Seen <= routeHold && se.Via != dst {
		if se.Via == s.id {
			return -1
		}
		if p := s.portTo(se.Via); p >= 0 {
			return p
		}
		if r, ok := s.st.Routes[se.Via]; ok && s.usable(t, r) && s.up(r.Port) {
			return r.Port
		}
	}
	return -1
}

// forward relays a packet along the current route. Unknown destinations are
// dropped rather than flooded so that traffic to bogus addresses can never be
// amplified across the domain.
func (s *switchNode) forward(t int64, pkt sim.Packet) []sim.EmitAction {
	if pkt.Flags&flagTTLInit == 0 {
		pkt.Flags |= flagTTLInit
		if pkt.TTL <= 0 {
			pkt.TTL = defaultTTL
		}
	}
	if pkt.TTL <= 0 {
		return nil
	}
	pkt.TTL--
	if p := s.lookup(t, pkt.Dst, pkt.ID); p >= 0 {
		return []sim.EmitAction{{OutPort: p, Packet: pkt}}
	}
	return nil
}

func (s *switchNode) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	t := int64(now)
	if port < 0 || port >= len(s.st.Up) {
		return nil
	}
	s.st.Up[port] = up
	if !up {
		for d, r := range s.st.Routes {
			if r.Port == port {
				delete(s.st.Routes, d)
			}
		}
	}
	if s.st.Origd && s.st.LastOrig == t {
		return nil
	}
	// Any link change asks every switch to re-advertise so that routes lost
	// with (or shortened by) the link converge within one flooding round
	// instead of waiting for the slow periodic refresh.
	return s.originate(t, true)
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	for d, r := range s.st.Routes {
		if !s.usable(t, r) {
			delete(s.st.Routes, d)
		}
	}
	for d, pe := range s.st.Pol {
		if pe.Exp < t || pe.Exp > t+polHold {
			delete(s.st.Pol, d)
		}
	}
	for d, se := range s.st.Stubs {
		if se.Seen > t || t-se.Seen > routeHold {
			delete(s.st.Stubs, d)
		}
	}
	for d, b := range s.st.Police {
		if b.Last > t || t-b.Last > 2*policeBurst {
			delete(s.st.Police, d)
		}
	}
	if s.resync || !s.st.Origd || t >= s.st.NextOrig || s.st.LastOrig > t || s.st.NextOrig > t+2*lsaPeriod {
		trig := s.resync
		s.resync = false
		return s.originate(t, trig)
	}
	return nil
}

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	if len(nextHops) == 0 {
		delete(s.st.DAG, dest)
		return nil
	}
	s.st.DAG[dest] = append([]int(nil), nextHops...)
	return nil
}

func (s *switchNode) SnapshotState() []byte {
	b, err := json.Marshal(s.st)
	if err != nil {
		return nil
	}
	return b
}

func (s *switchNode) RestoreState(data []byte) {
	s.resync = true
	var st switchState
	if err := json.Unmarshal(data, &st); err != nil {
		s.reset(s.st.Up)
		return
	}
	if len(st.Up) != len(s.nbr) {
		st.Up = append([]bool(nil), s.st.Up...)
	}
	if st.Routes == nil {
		st.Routes = map[sim.NodeID]route{}
	}
	if st.Pol == nil {
		st.Pol = map[sim.NodeID]polEntry{}
	}
	if st.DAG == nil {
		st.DAG = map[sim.NodeID][]int{}
	}
	if st.Stubs == nil {
		st.Stubs = map[sim.NodeID]stubEntry{}
	}
	if st.Police == nil {
		st.Police = map[sim.NodeID]bucket{}
	}
	if len(st.Dedup) != dedupSize {
		st.Dedup = make([]uint64, dedupSize)
	}
	if st.DedupPos < 0 || st.DedupPos >= dedupSize {
		st.DedupPos = 0
	}
	s.st = st
}

func (s *switchNode) StateBytes() int {
	n := 16 + len(s.st.Up) + 8*len(s.st.Dedup)
	for d := range s.st.Routes {
		n += len(d) + 20
	}
	for d, pe := range s.st.Pol {
		n += len(d) + len(pe.Nbr) + 8
	}
	for d, h := range s.st.DAG {
		n += len(d) + 4*len(h)
	}
	for d, se := range s.st.Stubs {
		n += len(d) + len(se.Via) + 8
	}
	for d := range s.st.Police {
		n += len(d) + 12
	}
	return n
}

// ---------------------------------------------------------------------------
// Controller

type lsdbEntry struct {
	Seq  uint64
	Ctrl bool
	Nbrs []sim.NodeID
	Seen int64
}

type ctrlState struct {
	Now      int64
	LSDB     map[sim.NodeID]lsdbEntry
	Policies map[sim.NodeID]sim.PolicyIntent
	LastOrig int64
	Origd    bool
	LastPush int64
	Pushed   bool
	TopoSig  uint64 // live-topology signature at the last policy push
	Force    bool   // a triggered LSA was seen: next push re-sends every entry
	// Sent is the next hop last pushed per "dest\x00switch", so topology
	// changes only re-send entries that actually changed.
	Sent map[string]sim.NodeID
}

type controllerNode struct {
	id       sim.NodeID
	attached sim.NodeID
	secret   string
	resync   bool // state was restored: ask the domain to re-advertise at once
	st       ctrlState
}

func newController(cfg sim.ControllerConfig) *controllerNode {
	c := &controllerNode{id: cfg.ID, attached: cfg.AttachedSwitch, secret: cfg.DomainSecret}
	c.reset()
	return c
}

func (c *controllerNode) reset() {
	c.st = ctrlState{
		LSDB:     map[sim.NodeID]lsdbEntry{},
		Policies: map[sim.NodeID]sim.PolicyIntent{},
		Sent:     map[string]sim.NodeID{},
	}
}

func (c *controllerNode) validEntry(t int64, e lsdbEntry) bool {
	return e.Seen <= t && t-e.Seen <= liveTimeout && e.Seq <= uint64(t)+seqSlack
}

func (c *controllerNode) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	t := int64(now)
	c.st.Now = t
	body, ok := verifyControl(c.secret, pkt)
	if !ok || len(body) == 0 || body[0] != msgLSA {
		return nil
	}
	l, ok := decodeLSA(body)
	if !ok || l.origin == "" || l.origin == c.id || l.seq > uint64(t)+seqSlack {
		return nil
	}
	if e, have := c.st.LSDB[l.origin]; have && c.validEntry(t, e) && l.seq <= e.Seq {
		return nil
	}
	if l.trig {
		c.st.Force = true // origin changed links or lost state: refresh all policy
	}
	c.st.LSDB[l.origin] = lsdbEntry{Seq: l.seq, Ctrl: l.ctrl, Nbrs: l.nbrs, Seen: t}
	return nil
}

func (c *controllerNode) OnTick(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	c.st.Now = t
	for n, e := range c.st.LSDB {
		if !c.validEntry(t, e) {
			delete(c.st.LSDB, n)
		}
	}
	var out []sim.EmitAction
	if c.resync || !c.st.Origd || t-c.st.LastOrig >= lsaPeriod || c.st.LastOrig > t {
		// A fresh or restored controller has an empty/untrusted LSDB: its
		// triggered LSA makes every switch re-advertise within one flood.
		trig := c.resync || !c.st.Origd
		c.resync = false
		c.st.LastOrig = t
		c.st.Origd = true
		meta := encodeLSA(lsa{origin: c.id, ctrl: true, trig: trig, seq: uint64(t), nbrs: []sim.NodeID{c.attached}})
		out = append(out, sim.EmitAction{OutPort: 0, Packet: controlPacket(c.secret, c.id, "", uint64(t), meta)})
	}
	sig := c.topoSig()
	full := !c.st.Pushed || t-c.st.LastPush >= polPeriod || c.st.LastPush > t ||
		(c.st.Force && t-c.st.LastPush >= trigGap)
	if full || (sig != c.st.TopoSig && t-c.st.LastPush >= trigGap) {
		if full {
			c.st.LastPush = t
			c.st.Pushed = true
			c.st.Force = false
		}
		c.st.TopoSig = sig
		dests := make([]sim.NodeID, 0, len(c.st.Policies))
		for d := range c.st.Policies {
			dests = append(dests, d)
		}
		sortIDs(dests)
		for _, d := range dests {
			out = append(out, c.push(c.st.Policies[d], full)...)
		}
	}
	return out
}

func (c *controllerNode) SetPolicy(now sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	c.st.Now = int64(now)
	if policy.Dest == "" {
		return nil
	}
	p := policy
	p.Preferred = append([]sim.NodeID(nil), policy.Preferred...)
	p.AvoidLinks = append([]sim.Edge(nil), policy.AvoidLinks...)
	c.st.Policies[p.Dest] = p
	return c.push(p, true)
}

// push sends the policy's next hops; unless full, only entries that differ
// from the last pushed value are sent.
func (c *controllerNode) push(p sim.PolicyIntent, full bool) []sim.EmitAction {
	if c.st.Sent == nil {
		c.st.Sent = map[string]sim.NodeID{}
	}
	nh := c.computePolicy(p)
	prefix := string(p.Dest) + "\x00"
	for k := range c.st.Sent {
		if len(k) > len(prefix) && k[:len(prefix)] == prefix {
			if _, ok := nh[sim.NodeID(k[len(prefix):])]; !ok {
				delete(c.st.Sent, k)
			}
		}
	}
	keys := make([]sim.NodeID, 0, len(nh))
	for k := range nh {
		keys = append(keys, k)
	}
	sortIDs(keys)
	var out []sim.EmitAction
	for _, sw := range keys {
		k := prefix + string(sw)
		if prev, had := c.st.Sent[k]; !full && had && prev == nh[sw] {
			continue
		}
		c.st.Sent[k] = nh[sw]
		meta := encodePolicy(p.Dest, nh[sw])
		out = append(out, sim.EmitAction{OutPort: 0, Packet: controlPacket(c.secret, c.id, sw, uint64(c.st.Now), meta)})
	}
	return out
}

// live returns fresh LSDB entries plus this controller's own entry, restricted
// to nodes reachable from this controller over bidirectionally advertised
// links (so failed or phantom nodes vanish as soon as neighbors re-advertise).
func (c *controllerNode) live() map[sim.NodeID]lsdbEntry {
	m := map[sim.NodeID]lsdbEntry{}
	for n, e := range c.st.LSDB {
		if c.validEntry(c.st.Now, e) {
			m[n] = e
		}
	}
	m[c.id] = lsdbEntry{Ctrl: true, Nbrs: []sim.NodeID{c.attached}}
	keep := map[sim.NodeID]bool{c.id: true}
	queue := []sim.NodeID{c.id}
	for len(queue) > 0 {
		x := queue[0]
		queue = queue[1:]
		for _, b := range m[x].Nbrs {
			if be, ok := m[b]; ok && !keep[b] && containsID(be.Nbrs, x) {
				keep[b] = true
				queue = append(queue, b)
			}
		}
	}
	for n := range m {
		if !keep[n] {
			delete(m, n)
		}
	}
	return m
}

// topoSig fingerprints the live topology so policy is re-pushed on change.
func (c *controllerNode) topoSig() uint64 {
	v := c.LiveView()
	h := fnv.New64a()
	for _, n := range v.KnownNodes {
		h.Write([]byte(n))
		h.Write([]byte{0})
	}
	for _, e := range v.KnownLinks {
		h.Write([]byte(e.U))
		h.Write([]byte{1})
		h.Write([]byte(e.V))
		h.Write([]byte{2})
	}
	return h.Sum64()
}

func containsID(list []sim.NodeID, x sim.NodeID) bool {
	for _, v := range list {
		if v == x {
			return true
		}
	}
	return false
}

func sortIDs(ids []sim.NodeID) { sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] }) }

func normEdge(u, v sim.NodeID) sim.Edge {
	if v < u {
		u, v = v, u
	}
	return sim.Edge{U: u, V: v}
}

func (c *controllerNode) LiveView() sim.ControllerView {
	m := c.live()
	var v sim.ControllerView
	seen := map[sim.Edge]bool{}
	for n, e := range m {
		v.KnownNodes = append(v.KnownNodes, n)
		if e.Ctrl {
			v.ActiveControllers = append(v.ActiveControllers, n)
		} else {
			v.ManagedSwitches = append(v.ManagedSwitches, n)
		}
		for _, b := range e.Nbrs {
			if be, ok := m[b]; ok && b != n && containsID(be.Nbrs, n) {
				ed := normEdge(n, b)
				if !seen[ed] {
					seen[ed] = true
					v.KnownLinks = append(v.KnownLinks, ed)
				}
			}
		}
	}
	sortIDs(v.KnownNodes)
	sortIDs(v.ActiveControllers)
	sortIDs(v.ManagedSwitches)
	sort.Slice(v.KnownLinks, func(i, j int) bool {
		if v.KnownLinks[i].U != v.KnownLinks[j].U {
			return v.KnownLinks[i].U < v.KnownLinks[j].U
		}
		return v.KnownLinks[i].V < v.KnownLinks[j].V
	})
	return v
}

// bfs returns, for every node reaching root without crossing blocked nodes,
// its next hop toward root.
func bfs(adj map[sim.NodeID][]sim.NodeID, root sim.NodeID, blocked map[sim.NodeID]bool) map[sim.NodeID]sim.NodeID {
	parent := map[sim.NodeID]sim.NodeID{}
	if _, ok := adj[root]; !ok {
		return parent
	}
	visited := map[sim.NodeID]bool{root: true}
	queue := []sim.NodeID{root}
	for len(queue) > 0 {
		x := queue[0]
		queue = queue[1:]
		for _, y := range adj[x] {
			if visited[y] || blocked[y] {
				continue
			}
			visited[y] = true
			parent[y] = x
			queue = append(queue, y)
		}
	}
	return parent
}

func pathVia(tree map[sim.NodeID]sim.NodeID, from, to sim.NodeID) []sim.NodeID {
	path := []sim.NodeID{from}
	for x := from; x != to; {
		nx, ok := tree[x]
		if !ok || len(path) > len(tree)+1 {
			return nil
		}
		path = append(path, nx)
		x = nx
	}
	return path
}

// computePolicy derives a loop-free destination-oriented next-hop per switch.
func (c *controllerNode) computePolicy(p sim.PolicyIntent) map[sim.NodeID]sim.NodeID {
	m := c.live()
	adj := map[sim.NodeID][]sim.NodeID{}
	for n, e := range m {
		if !e.Ctrl {
			adj[n] = nil
		}
	}
	for n := range adj {
		for _, b := range m[n].Nbrs {
			if _, ok := adj[b]; ok && b != n && containsID(m[b].Nbrs, n) && !containsID(adj[n], b) {
				adj[n] = append(adj[n], b)
			}
		}
		sortIDs(adj[n])
	}
	if _, ok := adj[p.Dest]; !ok {
		return nil
	}
	avoid := map[sim.Edge]bool{}
	for _, e := range p.AvoidLinks {
		avoid[normEdge(e.U, e.V)] = true
	}
	adjA := map[sim.NodeID][]sim.NodeID{}
	for n, ns := range adj {
		adjA[n] = []sim.NodeID{}
		for _, b := range ns {
			if !avoid[normEdge(n, b)] {
				adjA[n] = append(adjA[n], b)
			}
		}
	}
	base := bfs(adj, p.Dest, nil)
	avoidT := bfs(adjA, p.Dest, nil)
	eff := func(x sim.NodeID) (sim.NodeID, bool) {
		if nx, ok := avoidT[x]; ok {
			return nx, true
		}
		nx, ok := base[x]
		return nx, ok
	}
	pathTo := func(from, to sim.NodeID) []sim.NodeID {
		if from == to {
			return []sim.NodeID{from}
		}
		if pp := pathVia(bfs(adjA, to, nil), from, to); pp != nil {
			return pp
		}
		return pathVia(bfs(adj, to, nil), from, to)
	}

	nh := map[sim.NodeID]sim.NodeID{}
	var wps []sim.NodeID
	for _, w := range p.Preferred {
		if _, ok := adj[w]; ok && w != p.Dest && !containsID(wps, w) {
			wps = append(wps, w)
		}
	}
	var path []sim.NodeID
	if len(wps) > 0 {
		path = []sim.NodeID{wps[0]}
		targets := append(append([]sim.NodeID(nil), wps[1:]...), p.Dest)
		for _, tgt := range targets {
			seg := pathTo(path[len(path)-1], tgt)
			if seg == nil {
				path = nil
				break
			}
			path = append(path, seg[1:]...)
		}
		onPath := map[sim.NodeID]bool{}
		for _, x := range path {
			if onPath[x] {
				path = nil // waypoint chain revisits a node; fall back to plain tree
				break
			}
			onPath[x] = true
		}
	}
	if len(path) > 1 {
		blocked := map[sim.NodeID]bool{}
		for i := 0; i+1 < len(path); i++ {
			nh[path[i]] = path[i+1]
			if i > 0 {
				blocked[path[i]] = true
			}
		}
		blocked[p.Dest] = true
		tw := bfs(adj, path[0], blocked)
		for x := range adj {
			if x == p.Dest {
				continue
			}
			if _, done := nh[x]; done {
				continue
			}
			if nx, ok := tw[x]; ok {
				nh[x] = nx
			} else if nx, ok := eff(x); ok {
				nh[x] = nx
			}
		}
		return nh
	}
	for x := range adj {
		if x == p.Dest {
			continue
		}
		if nx, ok := eff(x); ok {
			nh[x] = nx
		}
	}
	return nh
}

func (c *controllerNode) SnapshotState() []byte {
	b, err := json.Marshal(c.st)
	if err != nil {
		return nil
	}
	return b
}

func (c *controllerNode) RestoreState(data []byte) {
	c.resync = true
	var st ctrlState
	if err := json.Unmarshal(data, &st); err != nil {
		now := c.st.Now
		c.reset()
		c.st.Now = now
		return
	}
	if st.LSDB == nil {
		st.LSDB = map[sim.NodeID]lsdbEntry{}
	}
	if st.Policies == nil {
		st.Policies = map[sim.NodeID]sim.PolicyIntent{}
	}
	if st.Sent == nil {
		st.Sent = map[string]sim.NodeID{}
	}
	st.Force = true // restored diff memory is untrusted
	c.st = st
}

// ---------------------------------------------------------------------------
// Edge processor

type reasmBuf struct {
	Arch    sim.ArchID
	SrcDom  sim.DomainID
	SrcHost sim.NodeID
	DstHost sim.NodeID
	Parts   [][]byte
	Got     int
	Exp     int64
}

type edgeState struct {
	Now   int64
	Reasm map[string]*reasmBuf
}

type edgeTP struct {
	cfg   sim.EdgeTPConfig
	archs map[sim.ArchID]bool
	links map[int]sim.PeerLinkInfo
	st    edgeState
}

type flow struct {
	id      uint64
	arch    sim.ArchID
	srcDom  sim.DomainID
	srcHost sim.NodeID
	dstDom  sim.DomainID
	dstHost sim.NodeID
	payload []byte
}

func newEdgeTP(cfg sim.EdgeTPConfig) *edgeTP {
	e := &edgeTP{
		cfg:   cfg,
		archs: map[sim.ArchID]bool{sim.ArchIPv4: true},
		links: map[int]sim.PeerLinkInfo{},
		st:    edgeState{Reasm: map[string]*reasmBuf{}},
	}
	for _, a := range cfg.SupportedArchs {
		e.archs[a] = true
	}
	for _, l := range cfg.PeerLinks {
		e.links[l.PeerPort] = l
	}
	return e
}

func (e *edgeTP) defaultArch() sim.ArchID {
	if e.cfg.DefaultArch != "" {
		return e.cfg.DefaultArch
	}
	return sim.ArchIPv4
}

func minPos(a, b int) int {
	const inf = 1 << 30
	if a <= 0 {
		a = inf
	}
	if b <= 0 {
		b = inf
	}
	if a < b {
		return a
	}
	return b
}

func (e *edgeTP) BootstrapHost(hostID sim.NodeID) sim.BootstrapInfo {
	capable := false
	for _, a := range e.cfg.SupportedArchs {
		if a != sim.ArchIPv4 {
			capable = true
		}
	}
	mtu := 0
	for _, l := range e.cfg.PeerLinks {
		mtu = minPos(mtu, l.MTU)
	}
	for _, r := range e.cfg.Routes {
		mtu = minPos(mtu, r.PathMTU)
	}
	if mtu >= 1<<30 {
		mtu = 1500
	}
	max := mtu - peerHeaderBytes
	if max < 0 {
		max = 0
	}
	return sim.BootstrapInfo{
		Capable:        capable,
		SupportedArchs: append([]sim.ArchID(nil), e.cfg.SupportedArchs...),
		DefaultArch:    e.defaultArch(),
		MaxPayloadMTU:  max,
	}
}

func (e *edgeTP) ProbePeer(peerPort int) sim.PeerProbeResult {
	l, ok := e.links[peerPort]
	if !ok {
		return sim.PeerProbeResult{}
	}
	return sim.PeerProbeResult{PeerOK: true, LegacyOnly: l.LegacyOnly, BottleneckMTU: l.MTU}
}

// Tunnel shim carried inside Payload: magic | flags | archLen | arch | [idx u16 | total u16] | data.
func shimLen(arch sim.ArchID, frag bool) int {
	n := len(shimMagic) + 2 + len(arch)
	if frag {
		n += 4
	}
	return n
}

func encodeShim(arch sim.ArchID, frag bool, idx, total int, data []byte) []byte {
	b := make([]byte, 0, shimLen(arch, frag)+len(data))
	b = append(b, shimMagic...)
	if frag {
		b = append(b, 1)
	} else {
		b = append(b, 0)
	}
	b = append(b, byte(len(arch)))
	b = append(b, string(arch)...)
	if frag {
		b = append(b, byte(idx>>8), byte(idx), byte(total>>8), byte(total))
	}
	return append(b, data...)
}

func decodeShim(p []byte) (arch sim.ArchID, frag bool, idx, total int, data []byte, ok bool) {
	m := len(shimMagic)
	if len(p) < m+2 || string(p[:m]) != shimMagic || p[m] > 1 {
		return
	}
	frag = p[m] == 1
	al := int(p[m+1])
	rest := p[m+2:]
	if al == 0 || len(rest) < al {
		return
	}
	arch = sim.ArchID(rest[:al])
	rest = rest[al:]
	if frag {
		if len(rest) < 4 {
			return
		}
		idx = int(rest[0])<<8 | int(rest[1])
		total = int(rest[2])<<8 | int(rest[3])
		rest = rest[4:]
		if total < 1 || idx >= total {
			return
		}
	}
	return arch, frag, idx, total, rest, true
}

type cand struct {
	r      sim.PeerRoute
	legacy bool
	mtu    int
	fits   bool
}

func better(a, b cand) bool {
	if a.fits != b.fits {
		return a.fits
	}
	if a.legacy != b.legacy {
		return !a.legacy
	}
	if a.mtu != b.mtu {
		return a.mtu > b.mtu
	}
	return a.r.PeerPort < b.r.PeerPort
}

func (e *edgeTP) frame(f flow, outer, inner sim.ArchID, payload []byte) sim.PeerFrame {
	return sim.PeerFrame{
		PacketID:       f.id,
		OuterArch:      outer,
		InnerArch:      inner,
		OuterSrcDomain: f.srcDom,
		OuterSrcHost:   f.srcHost,
		OuterDstDomain: f.dstDom,
		OuterDstHost:   f.dstHost,
		HeaderBytes:    peerHeaderBytes,
		Payload:        payload,
	}
}

// send picks the best route toward f.dstDom and emits native, tunneled, or
// fragmented frames so that every frame respects the path MTU.
func (e *edgeTP) send(f flow, inPort int) []sim.EdgeAction {
	ipv4 := f.arch == sim.ArchIPv4
	var best *cand
	for _, r := range e.cfg.Routes {
		if r.DstDomain != f.dstDom || r.PeerPort == inPort {
			continue
		}
		lk, ok := e.links[r.PeerPort]
		if !ok || (!ipv4 && !r.PeerCapable) {
			continue
		}
		legacy := r.ViaLegacy || lk.LegacyOnly
		mtu := minPos(r.PathMTU, lk.MTU)
		size := peerHeaderBytes + len(f.payload)
		if !ipv4 && legacy {
			size += shimLen(f.arch, false)
		}
		c := cand{r: r, legacy: legacy, mtu: mtu, fits: size <= mtu}
		if !c.fits && !r.PeerCapable {
			continue // legacy destination cannot reassemble; IPv4 must stay verbatim
		}
		if best == nil || better(c, *best) {
			cc := c
			best = &cc
		}
	}
	if best == nil {
		return nil
	}
	port := best.r.PeerPort
	if best.fits {
		var fr sim.PeerFrame
		switch {
		case ipv4 && best.legacy:
			fr = e.frame(f, sim.ArchIPv4, "", f.payload)
		case ipv4:
			fr = e.frame(f, sim.ArchIPv4, sim.ArchIPv4, f.payload)
		case !best.legacy:
			fr = e.frame(f, f.arch, f.arch, f.payload)
		default:
			fr = e.frame(f, sim.ArchIPv4, "", encodeShim(f.arch, false, 0, 0, f.payload))
		}
		return []sim.EdgeAction{{Kind: sim.EdgeSendPeer, PeerPort: port, Frame: fr}}
	}
	chunk := best.mtu - peerHeaderBytes - shimLen(f.arch, true)
	if chunk <= 0 {
		return nil
	}
	total := (len(f.payload) + chunk - 1) / chunk
	if total < 1 || total > 0xffff {
		return nil
	}
	out := make([]sim.EdgeAction, 0, total)
	for i := 0; i < total; i++ {
		lo, hi := i*chunk, (i+1)*chunk
		if hi > len(f.payload) {
			hi = len(f.payload)
		}
		fr := e.frame(f, sim.ArchIPv4, "", encodeShim(f.arch, true, i, total, f.payload[lo:hi]))
		out = append(out, sim.EdgeAction{Kind: sim.EdgeSendPeer, PeerPort: port, Frame: fr})
	}
	return out
}

// forwardRaw relays an opaque fragment toward its destination domain.
func (e *edgeTP) forwardRaw(inPort int, fr sim.PeerFrame) []sim.EdgeAction {
	var best *cand
	for _, r := range e.cfg.Routes {
		if r.DstDomain != fr.OuterDstDomain || r.PeerPort == inPort || !r.PeerCapable {
			continue
		}
		lk, ok := e.links[r.PeerPort]
		if !ok {
			continue
		}
		mtu := minPos(r.PathMTU, lk.MTU)
		c := cand{r: r, legacy: r.ViaLegacy || lk.LegacyOnly, mtu: mtu, fits: fr.HeaderBytes+len(fr.Payload) <= mtu}
		if !c.fits {
			continue
		}
		if best == nil || better(c, *best) {
			cc := c
			best = &cc
		}
	}
	if best == nil {
		return nil
	}
	out := fr.Clone()
	out.OuterArch = sim.ArchIPv4
	out.InnerArch = ""
	return []sim.EdgeAction{{Kind: sim.EdgeSendPeer, PeerPort: best.r.PeerPort, Frame: out}}
}

func (e *edgeTP) deliver(f flow) []sim.EdgeAction {
	if !e.archs[f.arch] || f.dstHost == "" {
		return nil
	}
	return []sim.EdgeAction{{
		Kind:     sim.EdgeDeliverHost,
		HostID:   f.dstHost,
		Arch:     f.arch,
		PacketID: f.id,
		Payload:  append([]byte(nil), f.payload...),
	}}
}

func (e *edgeTP) isLocal(d sim.DomainID) bool { return d == "" || d == e.cfg.DomainID }

func (e *edgeTP) OnHostSend(now sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	e.st.Now = int64(now)
	if arch == "" {
		arch = e.defaultArch()
	}
	if !e.archs[arch] {
		return nil
	}
	f := flow{
		id: pktID, arch: arch,
		srcDom: e.cfg.DomainID, srcHost: hostID,
		dstDom: dstDomain, dstHost: dstHost,
		payload: append([]byte(nil), payload...),
	}
	if e.isLocal(dstDomain) {
		return e.deliver(f)
	}
	return e.send(f, -1)
}

func (e *edgeTP) OnPeerPacket(now sim.Tick, peerPort int, frame sim.PeerFrame) []sim.EdgeAction {
	t := int64(now)
	e.st.Now = t
	arch := frame.InnerArch
	payload := frame.Payload
	if a, frag, idx, total, data, ok := decodeShim(frame.Payload); ok {
		if frag {
			if !e.isLocal(frame.OuterDstDomain) {
				return e.forwardRaw(peerPort, frame)
			}
			return e.reassemble(t, frame, a, idx, total, data)
		}
		arch, payload = a, data
	} else if arch == "" {
		arch = frame.OuterArch
		if arch == "" {
			arch = sim.ArchIPv4
		}
	}
	f := flow{
		id: frame.PacketID, arch: arch,
		srcDom: frame.OuterSrcDomain, srcHost: frame.OuterSrcHost,
		dstDom: frame.OuterDstDomain, dstHost: frame.OuterDstHost,
		payload: append([]byte(nil), payload...),
	}
	if !e.isLocal(frame.OuterDstDomain) {
		return e.send(f, peerPort)
	}
	return e.deliver(f)
}

func (e *edgeTP) reassemble(t int64, fr sim.PeerFrame, arch sim.ArchID, idx, total int, data []byte) []sim.EdgeAction {
	key := string(fr.OuterSrcDomain) + "|" + string(fr.OuterSrcHost) + "|" + strconv.FormatUint(fr.PacketID, 10)
	b, ok := e.st.Reasm[key]
	if !ok || b == nil || len(b.Parts) != total || b.Arch != arch {
		if !ok && len(e.st.Reasm) >= maxReasm {
			return nil
		}
		b = &reasmBuf{Arch: arch, SrcDom: fr.OuterSrcDomain, SrcHost: fr.OuterSrcHost, DstHost: fr.OuterDstHost, Parts: make([][]byte, total)}
		e.st.Reasm[key] = b
	}
	b.Exp = t + reasmTimeout
	if b.Parts[idx] == nil {
		b.Parts[idx] = append([]byte{}, data...)
		b.Got++
	}
	if b.Got < total {
		return nil
	}
	delete(e.st.Reasm, key)
	var payload []byte
	for _, p := range b.Parts {
		payload = append(payload, p...)
	}
	return e.deliver(flow{
		id: fr.PacketID, arch: b.Arch,
		srcDom: b.SrcDom, srcHost: b.SrcHost,
		dstDom: e.cfg.DomainID, dstHost: b.DstHost,
		payload: payload,
	})
}

func (e *edgeTP) OnInternalPacket(now sim.Tick, pkt sim.Packet) []sim.EdgeAction {
	e.st.Now = int64(now)
	return nil
}

func (e *edgeTP) OnTick(now sim.Tick) []sim.EdgeAction {
	t := int64(now)
	e.st.Now = t
	for k, b := range e.st.Reasm {
		if b == nil || b.Exp < t || b.Exp > t+reasmTimeout || b.Got < 0 || b.Got > len(b.Parts) {
			delete(e.st.Reasm, k)
		}
	}
	return nil
}

func (e *edgeTP) SnapshotState() []byte {
	b, err := json.Marshal(e.st)
	if err != nil {
		return nil
	}
	return b
}

func (e *edgeTP) RestoreState(data []byte) {
	var st edgeState
	if err := json.Unmarshal(data, &st); err != nil {
		e.st = edgeState{Now: e.st.Now, Reasm: map[string]*reasmBuf{}}
		return
	}
	if st.Reasm == nil {
		st.Reasm = map[string]*reasmBuf{}
	}
	for k, b := range st.Reasm {
		if b == nil || b.Got < 0 || b.Got > len(b.Parts) {
			delete(st.Reasm, k)
		}
	}
	e.st = st
}
