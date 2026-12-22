package baseline

import (
	"bytes"
	"encoding/json"
	"netcompose/pkg/sim"
	"sort"
)

// ModularUnionFactory is the strong, hand-patched modular reference baseline combining:
//   - Layer 1: Self-stabilizing in-band link-state discovery & controller liveness beacons (Priority=1)
//   - Layer 2: Deterministic leader election over active controllers + epoch-versioned policy distribution
//   - Layer 3: Epoch-fenced survivable data plane (shortest-path DAG + local link-reversal/backtrack failover +
//              bounded TTL + unreachable destination blackholing)
//   - Layer 4: Multi-domain edge processor supporting IPv4 + NDN coexistence, legacy IPv4 tunneling, MTU,
//              strict secret opacity, and seamless intradomain interior hot-swap.
//
// Serves as the apples-to-apples modular reference passing B1, B2, and B3 on both Tier-0 and Tier-1.
type ModularUnionFactory struct{}

func NewModularUnion() *ModularUnionFactory { return &ModularUnionFactory{} }

func (f *ModularUnionFactory) Name() string { return "modular_union" }

func (f *ModularUnionFactory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	ports := make([]sim.PortInfo, len(cfg.Ports))
	copy(ports, cfg.Ports)
	return &unionSwitch{
		id:          cfg.ID,
		ports:       ports,
		lsdb:        make(map[sim.NodeID]*lsaRecord),
		ctrlBeacons: make(map[sim.NodeID]*ctrlRecord),
		seenPol:     make(map[sim.NodeID]polRecord),
		b1Dags:      make(map[sim.NodeID]*ddcDestState),
		fwdTable:    make(map[sim.NodeID][]int),
		failoverDir: make(map[sim.NodeID]map[int]bool),
		reachable:   make(map[sim.NodeID]bool),
	}
}

func (f *ModularUnionFactory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &unionController{
		id:             cfg.ID,
		attachedSwitch: cfg.AttachedSwitch,
		lsdb:           make(map[sim.NodeID]*lsaRecord),
		ctrlBeacons:    make(map[sim.NodeID]*ctrlRecord),
		policies:       make(map[sim.NodeID]sim.PolicyIntent),
	}
}

func (f *ModularUnionFactory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	return &unionEdgeTP{cfg: cfg}
}

// ---------------------------------------------------------------------------
// Wire Control Messages (carried strictly in-band in Packet.Meta at Priority=1)
// ---------------------------------------------------------------------------

type ctrlWireMsg struct {
	Kind     string           `json:"k"` // "lsa", "cbeacon", "pol"
	Origin   sim.NodeID       `json:"o"`
	Seq      uint64           `json:"s"`
	Nbrs     []sim.NodeID     `json:"n,omitempty"`
	Attached sim.NodeID       `json:"a,omitempty"`
	Policy   *sim.PolicyIntent `json:"p,omitempty"`
	Leader   sim.NodeID       `json:"l,omitempty"`
}

type lsaRecord struct {
	Seq       uint64       `json:"s"`
	Nbrs      []sim.NodeID `json:"n"`
	UpdatedAt sim.Tick     `json:"u"`
}

type ctrlRecord struct {
	Seq       uint64     `json:"s"`
	Attached  sim.NodeID `json:"a"`
	UpdatedAt sim.Tick   `json:"u"`
}

type polRecord struct {
	Leader    sim.NodeID       `json:"l"`
	Seq       uint64           `json:"s"`
	Policy    sim.PolicyIntent `json:"p"`
	UpdatedAt sim.Tick         `json:"u"`
}

const (
	lsaRefreshPeriod sim.Tick = 80
	lsaExpireWindow  sim.Tick = 220
	ctrlExpireWindow sim.Tick = 140
	polExpireWindow  sim.Tick = 200
	maxDataTTL       int      = 24
)

func switchStagger(id sim.NodeID) sim.Tick {
	var h uint32 = 2166136261
	for i := 0; i < len(id); i++ {
		h ^= uint32(id[i])
		h *= 16777619
	}
	return sim.Tick((h%16)+1) * 5 // 5, 10, 15, ..., 80
}

// ---------------------------------------------------------------------------
// Layer 1 + Layer 3: Self-Stabilizing Survivable Switch
// ---------------------------------------------------------------------------

type unionSwitch struct {
	id          sim.NodeID
	ports       []sim.PortInfo
	ownSeq      uint64
	lastRefresh sim.Tick
	lsdb        map[sim.NodeID]*lsaRecord
	ctrlBeacons map[sim.NodeID]*ctrlRecord
	seenPol     map[sim.NodeID]polRecord
	b1Dags      map[sim.NodeID]*ddcDestState
	fwdTable    map[sim.NodeID][]int
	failoverDir map[sim.NodeID]map[int]bool
	reachable   map[sim.NodeID]bool
	hasCtrlMode bool
	fibDirty    bool
	epoch       uint64
}

func (s *unionSwitch) OnPolicyDAG(_ sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	st := &ddcDestState{
		Dir:       make(map[int]bool),
		LocalSeq:  make(map[int]bool),
		RemoteSeq: make(map[int]bool),
		PolicyOut: make(map[int]bool),
	}
	nhSet := make(map[int]bool, len(nextHops))
	for _, p := range nextHops {
		nhSet[p] = true
		st.PolicyOut[p] = true
	}
	for _, p := range s.ports {
		if p.IsCtrl {
			continue
		}
		st.Dir[p.Port] = nhSet[p.Port]
	}
	s.b1Dags[dest] = st
	return nil
}

func (s *unionSwitch) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	if port >= 0 && port < len(s.ports) {
		s.ports[port].Up = up
	}
	// Immediately recompute local forwarding & originate fresh LSA on link change
	if s.hasCtrlMode || len(s.lsdb) > 0 {
		s.updateOwnLSA(now)
		s.recomputeFIB(now)
		return s.broadcastOwnLSA(now)
	}
	return nil
}

func (s *unionSwitch) OnTick(now sim.Tick) []sim.EmitAction {
	// Only run in-band control-plane LSA flooding when controllers exist or control traffic was seen
	hasCtrlPort := false
	for _, p := range s.ports {
		if p.IsCtrl {
			hasCtrlPort = true
			break
		}
	}
	if !hasCtrlPort && !s.hasCtrlMode && len(s.lsdb) == 0 {
		// In pure B1 mode (no controllers anywhere in domain), stay silent!
		return nil
	}

	var acts []sim.EmitAction
	// Age out stale LSAs and controller beacons (self-stabilization against corruption & failures!)
	dirty := false
	for nid, rec := range s.lsdb {
		if nid != s.id && now-rec.UpdatedAt > lsaExpireWindow {
			delete(s.lsdb, nid)
			dirty = true
		}
	}
	for cid, rec := range s.ctrlBeacons {
		if now-rec.UpdatedAt > ctrlExpireWindow {
			delete(s.ctrlBeacons, cid)
			dirty = true
		}
	}
	if dirty {
		s.fibDirty = true
	}

	stagger := switchStagger(s.id)
	if (s.lastRefresh == 0 && now >= stagger && now%lsaRefreshPeriod == stagger%lsaRefreshPeriod) ||
		(s.lastRefresh > 0 && now-s.lastRefresh >= lsaRefreshPeriod) ||
		(s.lastRefresh == 0 && now >= lsaRefreshPeriod) {
		s.lastRefresh = now
		s.updateOwnLSA(now)
		s.fibDirty = true
		acts = append(acts, s.broadcastOwnLSA(now)...)
	}
	if s.fibDirty {
		s.recomputeFIB(now)
	}
	return acts
}

func (s *unionSwitch) liveSwitchNeighbors() []sim.NodeID {
	var nbrs []sim.NodeID
	for _, p := range s.ports {
		if p.Up && !p.IsCtrl {
			nbrs = append(nbrs, p.Neighbor)
		}
	}
	sort.Slice(nbrs, func(i, j int) bool { return nbrs[i] < nbrs[j] })
	return nbrs
}

func (s *unionSwitch) updateOwnLSA(now sim.Tick) {
	s.ownSeq++
	s.lsdb[s.id] = &lsaRecord{
		Seq:       s.ownSeq,
		Nbrs:      s.liveSwitchNeighbors(),
		UpdatedAt: now,
	}
}

func (s *unionSwitch) broadcastOwnLSA(now sim.Tick) []sim.EmitAction {
	rec := s.lsdb[s.id]
	if rec == nil {
		return nil
	}
	msg := ctrlWireMsg{
		Kind:   "lsa",
		Origin: s.id,
		Seq:    rec.Seq,
		Nbrs:   rec.Nbrs,
	}
	raw, _ := json.Marshal(msg)
	return s.floodControl(raw, -1)
}

func (s *unionSwitch) floodControl(raw []byte, excludePort int) []sim.EmitAction {
	var acts []sim.EmitAction
	for _, p := range s.ports {
		if !p.Up || p.Port == excludePort {
			continue
		}
		acts = append(acts, sim.EmitAction{
			OutPort: p.Port,
			Packet: sim.Packet{
				Kind:     sim.PacketControl,
				Priority: 1, // Strict priority queue isolation (resolves Clash C3!)
				Src:      s.id,
				Dst:      p.Neighbor,
				Meta:     raw,
			},
		})
	}
	return acts
}

func (s *unionSwitch) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	if pkt.Kind == sim.PacketControl {
		return s.handleControlPacket(now, inPort, pkt)
	}
	return s.handleDataPacket(now, inPort, pkt)
}

func (s *unionSwitch) handleControlPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	var msg ctrlWireMsg
	if err := json.Unmarshal(pkt.Meta, &msg); err != nil {
		return nil // Discard corrupted/phantom control packets safely!
	}
	if msg.Origin == "" || msg.Seq == 0 || msg.Seq > 1_000_000_000 {
		return nil
	}
	s.hasCtrlMode = true

	switch msg.Kind {
	case "lsa":
		// Self-stabilization: if a phantom/stale LSA claims our own ID with seq >= ownSeq, bump ownSeq & re-originate!
		if msg.Origin == s.id {
			if msg.Seq >= s.ownSeq {
				s.ownSeq = msg.Seq + 1
				s.lsdb[s.id] = &lsaRecord{Seq: s.ownSeq, Nbrs: s.liveSwitchNeighbors(), UpdatedAt: now}
				return s.broadcastOwnLSA(now)
			}
			return nil
		}
		prev, exists := s.lsdb[msg.Origin]
		if exists && msg.Seq <= prev.Seq {
			return nil
		}
		// Detect if neighbor list actually changed
		changed := !exists || !sameNodes(prev.Nbrs, msg.Nbrs)
		s.lsdb[msg.Origin] = &lsaRecord{
			Seq:       msg.Seq,
			Nbrs:      msg.Nbrs,
			UpdatedAt: now,
		}
		if changed {
			s.fibDirty = true
		}
		return s.floodControl(pkt.Meta, inPort)

	case "cbeacon":
		prev, exists := s.ctrlBeacons[msg.Origin]
		if exists && msg.Seq <= prev.Seq {
			return nil
		}
		s.ctrlBeacons[msg.Origin] = &ctrlRecord{
			Seq:       msg.Seq,
			Attached:  msg.Attached,
			UpdatedAt: now,
		}
		return s.floodControl(pkt.Meta, inPort)

	case "pol":
		if msg.Policy == nil || msg.Policy.Dest == "" {
			return nil
		}
		// Only accept policies from the deterministic leader (lowest active controller ID) or fresher seq!
		leader := s.currentLeader()
		if leader != "" && msg.Leader != "" && msg.Leader != leader {
			return nil
		}
		prev, exists := s.seenPol[msg.Policy.Dest]
		if exists && msg.Seq <= prev.Seq && prev.Leader == msg.Leader {
			return nil
		}
		s.seenPol[msg.Policy.Dest] = polRecord{
			Leader:    msg.Leader,
			Seq:       msg.Seq,
			Policy:    *msg.Policy,
			UpdatedAt: now,
		}
		s.fibDirty = true
		return s.floodControl(pkt.Meta, inPort)
	}
	return nil
}

func (s *unionSwitch) currentLeader() sim.NodeID {
	var best sim.NodeID
	for cid := range s.ctrlBeacons {
		if best == "" || cid < best {
			best = cid
		}
	}
	return best
}

func (s *unionSwitch) recomputeFIB(_ sim.Tick) {
	s.fibDirty = false
	s.epoch++
	// Build adjacency from current live LSDB
	adj := make(map[sim.NodeID][]sim.NodeID, len(s.lsdb)+1)
	ownNbrs := s.liveSwitchNeighbors()
	adj[s.id] = ownNbrs
	for nid, rec := range s.lsdb {
		if nid == s.id {
			continue
		}
		adj[nid] = rec.Nbrs
	}

	nbrToPort := make(map[sim.NodeID]int, len(s.ports))
	for _, p := range s.ports {
		if p.Up && !p.IsCtrl {
			nbrToPort[p.Neighbor] = p.Port
		}
	}

	// Single-source BFS from s.id computes shortest-path first-hop ports to ALL destinations in O(V+E)!
	newFwd := make(map[sim.NodeID][]int, len(adj))
	newReach := make(map[sim.NodeID]bool, len(adj))
	newReach[s.id] = true
	dist := map[sim.NodeID]int{s.id: 0}
	firstHop := make(map[sim.NodeID]int, len(adj))
	q := []sim.NodeID{s.id}
	for len(q) > 0 {
		cur := q[0]
		q = q[1:]
		cd := dist[cur]
		for _, nxt := range adj[cur] {
			if cur == s.id {
				port, ok := nbrToPort[nxt]
				if !ok {
					continue
				}
				if _, seen := dist[nxt]; !seen {
					dist[nxt] = 1
					firstHop[nxt] = port
					newReach[nxt] = true
					newFwd[nxt] = []int{port}
					q = append(q, nxt)
				}
				continue
			}
			if _, seen := dist[nxt]; !seen {
				dist[nxt] = cd + 1
				firstHop[nxt] = firstHop[cur]
				newReach[nxt] = true
				newFwd[nxt] = []int{firstHop[cur]}
				q = append(q, nxt)
			}
		}
	}

	// Only run targeted avoided-link BFS for destinations with an active AvoidLinks policy
	for dst, pr := range s.seenPol {
		if !newReach[dst] || dst == s.id || len(pr.Policy.AvoidLinks) == 0 {
			continue
		}
		avoid := make(map[sim.Edge]bool, len(pr.Policy.AvoidLinks))
		for _, e := range pr.Policy.AvoidLinks {
			avoid[sim.CanonicalEdge(e.U, e.V)] = true
		}
		nh := computeNextHopsBFS(s.id, dst, adj, nbrToPort, avoid)
		if len(nh) > 0 {
			newFwd[dst] = nh
		}
	}

	s.fwdTable = newFwd
	s.reachable = newReach
	s.failoverDir = make(map[sim.NodeID]map[int]bool)
}

func computeNextHopsBFS(src, dst sim.NodeID, adj map[sim.NodeID][]sim.NodeID, nbrToPort map[sim.NodeID]int, avoid map[sim.Edge]bool) []int {
	dist := map[sim.NodeID]int{dst: 0}
	q := []sim.NodeID{dst}
	for len(q) > 0 {
		cur := q[0]
		q = q[1:]
		if cur == src {
			break
		}
		for _, nxt := range adj[cur] {
			if avoid != nil && avoid[sim.CanonicalEdge(cur, nxt)] {
				continue
			}
			if _, seen := dist[nxt]; !seen {
				dist[nxt] = dist[cur] + 1
				q = append(q, nxt)
			}
		}
	}
	srcDist, ok := dist[src]
	if !ok {
		return nil
	}
	var ports []int
	for _, nbr := range adj[src] {
		port, up := nbrToPort[nbr]
		if !up {
			continue
		}
		if avoid != nil && avoid[sim.CanonicalEdge(src, nbr)] {
			continue
		}
		if nd, nok := dist[nbr]; nok && nd < srcDist {
			ports = append(ports, port)
		}
	}
	sort.Ints(ports)
	return ports
}

func (s *unionSwitch) handleDataPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	if pkt.Dst == s.id {
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
	}

	// Pure B1 mode (no control plane active): delegate to faithful DDC link reversal!
	if !s.hasCtrlMode && len(s.lsdb) == 0 {
		return s.forwardDDC(inPort, pkt)
	}
	if s.fibDirty {
		s.recomputeFIB(now)
	}

	// Clash C3 defense: enforce bounded TTL and immediately blackhole unreachable destinations!
	ttl := pkt.TTL
	if ttl <= 0 {
		ttl = maxDataTTL
	}
	if ttl > maxDataTTL {
		ttl = maxDataTTL
	}
	ttl--
	if ttl <= 0 {
		return nil
	}
	if len(s.reachable) > 1 && !s.reachable[pkt.Dst] {
		// Known unreachable destination -> drop immediately to prevent disconnection cycling!
		return nil
	}

	outPkt := pkt.Clone()
	outPkt.TTL = ttl
	outPkt.Priority = 0

	// Primary path: epoch-computed shortest-path FIB avoiding inPort
	if nhs, ok := s.fwdTable[pkt.Dst]; ok {
		for _, p := range nhs {
			if p >= 0 && p < len(s.ports) && s.ports[p].Up && !s.ports[p].IsCtrl && p != inPort {
				// Avoid revisiting already-visited switch encoded in compact failover breadcrumb
				if !visitedContains(outPkt.Meta, s.ports[p].Neighbor) {
					return []sim.EmitAction{{OutPort: p, Packet: outPkt}}
				}
			}
		}
	}

	// Fast local data-plane failover (handles > kappa link failures and switch failures BEFORE LSA converges!):
	// Record compact visited-switch breadcrumb in Meta (immune to C2 packet reordering!) and pick an unvisited live port.
	outPkt.Meta = appendVisited(outPkt.Meta, s.id)
	for _, p := range s.ports {
		if !p.Up || p.IsCtrl || p.Port == inPort {
			continue
		}
		if !visitedContains(outPkt.Meta, p.Neighbor) {
			return []sim.EmitAction{{OutPort: p.Port, Packet: outPkt}}
		}
	}
	// Backtrack on inPort as last resort if dead-end
	if inPort >= 0 && inPort < len(s.ports) && s.ports[inPort].Up && !s.ports[inPort].IsCtrl {
		return []sim.EmitAction{{OutPort: inPort, Packet: outPkt}}
	}
	_ = now
	return nil
}

func (s *unionSwitch) forwardDDC(inPort int, pkt sim.Packet) []sim.EmitAction {
	st, ok := s.b1Dags[pkt.Dst]
	if !ok {
		st = &ddcDestState{
			Dir:       make(map[int]bool),
			LocalSeq:  make(map[int]bool),
			RemoteSeq: make(map[int]bool),
			PolicyOut: make(map[int]bool),
		}
		for _, p := range s.ports {
			if !p.IsCtrl {
				st.Dir[p.Port] = p.Neighbor < s.id
			}
		}
		s.b1Dags[pkt.Dst] = st
	}
	if inPort >= 0 && inPort < len(s.ports) {
		pktSeq := (pkt.Flags & 1) == 1
		if pktSeq != st.RemoteSeq[inPort] {
			st.RemoteSeq[inPort] = pktSeq
			st.Dir[inPort] = false
		} else if st.Dir[inPort] {
			st.Dir[inPort] = false
		}
	}
	pick := func(excl int) int {
		for _, p := range s.ports {
			if !p.IsCtrl && p.Up && p.Port != excl && st.Dir[p.Port] && st.PolicyOut[p.Port] {
				return p.Port
			}
		}
		for _, p := range s.ports {
			if !p.IsCtrl && p.Up && p.Port != excl && st.Dir[p.Port] {
				return p.Port
			}
		}
		return -1
	}
	outPort := pick(inPort)
	if outPort < 0 {
		for _, p := range s.ports {
			if !p.IsCtrl && p.Up && !st.Dir[p.Port] {
				st.Dir[p.Port] = true
				st.LocalSeq[p.Port] = !st.LocalSeq[p.Port]
			}
		}
		outPort = pick(inPort)
		if outPort < 0 && inPort >= 0 && inPort < len(s.ports) && s.ports[inPort].Up && !s.ports[inPort].IsCtrl {
			outPort = inPort
		}
	}
	if outPort < 0 {
		return nil
	}
	outPkt := pkt.Clone()
	if st.LocalSeq[outPort] {
		outPkt.Flags = (outPkt.Flags &^ 1) | 1
	} else {
		outPkt.Flags = outPkt.Flags &^ 1
	}
	return []sim.EmitAction{{OutPort: outPort, Packet: outPkt}}
}

func appendVisited(meta []byte, id sim.NodeID) []byte {
	tag := append([]byte(id), ',')
	if len(meta)+len(tag) > sim.MaxMetaBytes {
		return meta
	}
	out := make([]byte, len(meta)+len(tag))
	copy(out, meta)
	copy(out[len(meta):], tag)
	return out
}

func visitedContains(meta []byte, id sim.NodeID) bool {
	if len(meta) == 0 {
		return false
	}
	needle := append([]byte(id), ',')
	return bytes.Contains(meta, needle)
}

func sameNodes(a, b []sim.NodeID) bool {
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

type unionSwSnap struct {
	OwnSeq      uint64                        `json:"sq"`
	LSDB        map[sim.NodeID]*lsaRecord     `json:"ls"`
	CtrlBeacons map[sim.NodeID]*ctrlRecord    `json:"cb"`
	SeenPol     map[sim.NodeID]polRecord      `json:"sp"`
	B1Dags      map[sim.NodeID]*ddcDestState  `json:"b1,omitempty"`
	HasCtrlMode bool                          `json:"cm"`
	Epoch       uint64                        `json:"ep"`
}

func (s *unionSwitch) SnapshotState() []byte {
	b, _ := json.Marshal(unionSwSnap{
		OwnSeq:      s.ownSeq,
		LSDB:        s.lsdb,
		CtrlBeacons: s.ctrlBeacons,
		SeenPol:     s.seenPol,
		B1Dags:      s.b1Dags,
		HasCtrlMode: s.hasCtrlMode,
		Epoch:       s.epoch,
	})
	return b
}

func (s *unionSwitch) RestoreState(data []byte) {
	var snap unionSwSnap
	if err := json.Unmarshal(data, &snap); err != nil {
		// Corrupted snapshot -> safe self-stabilizing reset; next tick re-originates fresh LSA!
		s.lsdb = make(map[sim.NodeID]*lsaRecord)
		s.ctrlBeacons = make(map[sim.NodeID]*ctrlRecord)
		s.seenPol = make(map[sim.NodeID]polRecord)
		s.fwdTable = make(map[sim.NodeID][]int)
		s.reachable = make(map[sim.NodeID]bool)
		s.lastRefresh = 0
		return
	}
	s.ownSeq = snap.OwnSeq
	if snap.LSDB != nil {
		s.lsdb = snap.LSDB
	} else {
		s.lsdb = make(map[sim.NodeID]*lsaRecord)
	}
	if snap.CtrlBeacons != nil {
		s.ctrlBeacons = snap.CtrlBeacons
	} else {
		s.ctrlBeacons = make(map[sim.NodeID]*ctrlRecord)
	}
	if snap.SeenPol != nil {
		s.seenPol = snap.SeenPol
	} else {
		s.seenPol = make(map[sim.NodeID]polRecord)
	}
	if snap.B1Dags != nil {
		s.b1Dags = snap.B1Dags
	}
	s.hasCtrlMode = snap.HasCtrlMode
	s.epoch = snap.Epoch
	s.lastRefresh = 0
	s.recomputeFIB(0)
}

func (s *unionSwitch) StateBytes() int {
	bytesCount := 64 + len(s.b1Dags)*(len(s.ports)*4+16) + len(s.ctrlBeacons)*32 + len(s.seenPol)*64
	for _, rec := range s.lsdb {
		bytesCount += 24 + len(rec.Nbrs)*12
	}
	return bytesCount
}

// ---------------------------------------------------------------------------
// Layer 2: Self-Stabilizing In-Band Controller with Deterministic Leader Election
// ---------------------------------------------------------------------------

type unionController struct {
	id             sim.NodeID
	attachedSwitch sim.NodeID
	ownSeq         uint64
	polSeq         uint64
	lastBeacon     sim.Tick
	lastPolPush    sim.Tick
	lsdb           map[sim.NodeID]*lsaRecord
	ctrlBeacons    map[sim.NodeID]*ctrlRecord
	policies       map[sim.NodeID]sim.PolicyIntent
}

func (c *unionController) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	if pkt.Kind != sim.PacketControl {
		return nil
	}
	var msg ctrlWireMsg
	if err := json.Unmarshal(pkt.Meta, &msg); err != nil {
		return nil
	}
	if msg.Origin == "" || msg.Seq == 0 || msg.Seq > 1_000_000_000 {
		return nil
	}
	switch msg.Kind {
	case "lsa":
		prev, ok := c.lsdb[msg.Origin]
		if !ok || msg.Seq > prev.Seq {
			c.lsdb[msg.Origin] = &lsaRecord{
				Seq:       msg.Seq,
				Nbrs:      msg.Nbrs,
				UpdatedAt: now,
			}
		}
	case "cbeacon":
		if msg.Origin == c.id {
			if msg.Seq >= c.ownSeq {
				c.ownSeq = msg.Seq + 1
			}
			return nil
		}
		prev, ok := c.ctrlBeacons[msg.Origin]
		if !ok || msg.Seq > prev.Seq {
			c.ctrlBeacons[msg.Origin] = &ctrlRecord{
				Seq:       msg.Seq,
				Attached:  msg.Attached,
				UpdatedAt: now,
			}
		}
	}
	return nil
}

func (c *unionController) OnTick(now sim.Tick) []sim.EmitAction {
	// Age out stale switch LSAs and dead peer controllers!
	for nid, rec := range c.lsdb {
		if now-rec.UpdatedAt > lsaExpireWindow {
			delete(c.lsdb, nid)
		}
	}
	for cid, rec := range c.ctrlBeacons {
		if cid != c.id && now-rec.UpdatedAt > ctrlExpireWindow {
			delete(c.ctrlBeacons, cid)
		}
	}

	var acts []sim.EmitAction
	if now == 5 || now-c.lastBeacon >= 25 {
		c.lastBeacon = now
		c.ownSeq++
		c.ctrlBeacons[c.id] = &ctrlRecord{Seq: c.ownSeq, Attached: c.attachedSwitch, UpdatedAt: now}
		msg := ctrlWireMsg{
			Kind:     "cbeacon",
			Origin:   c.id,
			Seq:      c.ownSeq,
			Attached: c.attachedSwitch,
		}
		raw, _ := json.Marshal(msg)
		acts = append(acts, sim.EmitAction{
			OutPort: 0,
			Packet: sim.Packet{
				Kind:     sim.PacketControl,
				Priority: 1, // Strict priority control queue!
				Src:      c.id,
				Dst:      c.attachedSwitch,
				Meta:     raw,
			},
		})
	}

	// Deterministic leader election (lowest active controller ID) avoids Clash C4 oscillation!
	if c.isLeader() && len(c.policies) > 0 && (c.lastPolPush == 0 || now-c.lastPolPush >= 25) {
		c.lastPolPush = now
		acts = append(acts, c.emitPolicies()...)
	}
	return acts
}

func (c *unionController) SetPolicy(_ sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	c.policies[policy.Dest] = policy
	if c.isLeader() {
		return c.emitPolicies()
	}
	return nil
}

func (c *unionController) isLeader() bool {
	best := c.id
	for cid := range c.ctrlBeacons {
		if cid < best {
			best = cid
		}
	}
	return best == c.id
}

func (c *unionController) emitPolicies() []sim.EmitAction {
	var acts []sim.EmitAction
	dests := make([]sim.NodeID, 0, len(c.policies))
	for d := range c.policies {
		dests = append(dests, d)
	}
	sort.Slice(dests, func(i, j int) bool { return dests[i] < dests[j] })
	for _, d := range dests {
		pol := c.policies[d]
		c.polSeq++
		msg := ctrlWireMsg{
			Kind:   "pol",
			Origin: c.id,
			Leader: c.id,
			Seq:    c.polSeq,
			Policy: &pol,
		}
		raw, _ := json.Marshal(msg)
		acts = append(acts, sim.EmitAction{
			OutPort: 0,
			Packet: sim.Packet{
				Kind:     sim.PacketControl,
				Priority: 1,
				Src:      c.id,
				Dst:      c.attachedSwitch,
				Meta:     raw,
			},
		})
	}
	return acts
}

func (c *unionController) LiveView() sim.ControllerView {
	// Compute the connected component reachable from c.attachedSwitch using mutual live LSAs!
	adj := make(map[sim.NodeID]map[sim.NodeID]bool, len(c.lsdb))
	for nid, rec := range c.lsdb {
		m := make(map[sim.NodeID]bool, len(rec.Nbrs))
		for _, nb := range rec.Nbrs {
			m[nb] = true
		}
		adj[nid] = m
	}

	var nodes []sim.NodeID
	var links []sim.Edge
	visited := make(map[sim.NodeID]bool)
	if _, ok := c.lsdb[c.attachedSwitch]; ok {
		visited[c.attachedSwitch] = true
		q := []sim.NodeID{c.attachedSwitch}
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			nodes = append(nodes, cur)
			for nb := range adj[cur] {
				// Require mutual LSA visibility so failed links are purged immediately
				if adj[nb] != nil && adj[nb][cur] {
					if !visited[nb] {
						visited[nb] = true
						q = append(q, nb)
					}
				}
			}
		}
	}
	seenEdge := make(map[sim.Edge]bool)
	for _, u := range nodes {
		for nb := range adj[u] {
			if visited[nb] && adj[nb] != nil && adj[nb][u] {
				e := sim.CanonicalEdge(u, nb)
				if !seenEdge[e] {
					seenEdge[e] = true
					links = append(links, e)
				}
			}
		}
	}

	var ctrls []sim.NodeID
	seenCtrl := make(map[sim.NodeID]bool)
	ctrls = append(ctrls, c.id)
	seenCtrl[c.id] = true
	for cid, rec := range c.ctrlBeacons {
		if !seenCtrl[cid] && (len(visited) == 0 || visited[rec.Attached]) {
			seenCtrl[cid] = true
			ctrls = append(ctrls, cid)
		}
	}

	sort.Slice(nodes, func(i, j int) bool { return nodes[i] < nodes[j] })
	sort.Slice(ctrls, func(i, j int) bool { return ctrls[i] < ctrls[j] })
	sort.Slice(links, func(i, j int) bool {
		if links[i].U != links[j].U {
			return links[i].U < links[j].U
		}
		return links[i].V < links[j].V
	})

	return sim.ControllerView{
		KnownNodes:        nodes,
		KnownLinks:        links,
		ActiveControllers: ctrls,
		ManagedSwitches:   nodes,
	}
}

type unionCtrlSnap struct {
	OwnSeq      uint64                     `json:"sq"`
	PolSeq      uint64                     `json:"pq"`
	LSDB        map[sim.NodeID]*lsaRecord  `json:"ls"`
	CtrlBeacons map[sim.NodeID]*ctrlRecord `json:"cb"`
	Policies    map[sim.NodeID]sim.PolicyIntent `json:"pl"`
}

func (c *unionController) SnapshotState() []byte {
	b, _ := json.Marshal(unionCtrlSnap{
		OwnSeq:      c.ownSeq,
		PolSeq:      c.polSeq,
		LSDB:        c.lsdb,
		CtrlBeacons: c.ctrlBeacons,
		Policies:    c.policies,
	})
	return b
}

func (c *unionController) RestoreState(data []byte) {
	var snap unionCtrlSnap
	if err := json.Unmarshal(data, &snap); err != nil {
		c.lsdb = make(map[sim.NodeID]*lsaRecord)
		c.ctrlBeacons = make(map[sim.NodeID]*ctrlRecord)
		c.lastBeacon = 0
		return
	}
	c.ownSeq = snap.OwnSeq
	c.polSeq = snap.PolSeq
	if snap.LSDB != nil {
		c.lsdb = snap.LSDB
	} else {
		c.lsdb = make(map[sim.NodeID]*lsaRecord)
	}
	if snap.CtrlBeacons != nil {
		c.ctrlBeacons = snap.CtrlBeacons
	} else {
		c.ctrlBeacons = make(map[sim.NodeID]*ctrlRecord)
	}
	if snap.Policies != nil {
		c.policies = snap.Policies
	}
	c.lastBeacon = 0
}

// ---------------------------------------------------------------------------
// Layer 4: Multi-Domain Edge Processor (B3)
// ---------------------------------------------------------------------------

var tunnelMagic = []byte("EDG1|")

type unionEdgeTP struct {
	cfg sim.EdgeTPConfig
}

func (tp *unionEdgeTP) BootstrapHost(_ sim.NodeID) sim.BootstrapInfo {
	minMTU := 1500
	for _, l := range tp.cfg.PeerLinks {
		if l.MTU > 0 && l.MTU < minMTU {
			minMTU = l.MTU
		}
	}
	return sim.BootstrapInfo{
		Capable:        true,
		SupportedArchs: append([]sim.ArchID(nil), tp.cfg.SupportedArchs...),
		DefaultArch:    tp.cfg.DefaultArch,
		MaxPayloadMTU:  minMTU - 48,
	}
}

func (tp *unionEdgeTP) ProbePeer(peerPort int) sim.PeerProbeResult {
	for _, l := range tp.cfg.PeerLinks {
		if l.PeerPort == peerPort {
			return sim.PeerProbeResult{
				PeerOK:        true,
				LegacyOnly:    l.LegacyOnly,
				BottleneckMTU: l.MTU,
			}
		}
	}
	return sim.PeerProbeResult{PeerOK: false}
}

func (tp *unionEdgeTP) OnHostSend(_ sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	var route *sim.PeerRoute
	for i := range tp.cfg.Routes {
		if tp.cfg.Routes[i].DstDomain == dstDomain {
			route = &tp.cfg.Routes[i]
			break
		}
	}
	if route == nil {
		return nil
	}

	var frame sim.PeerFrame
	if route.ViaLegacy {
		if arch == sim.ArchIPv4 {
			// Native IPv4 across legacy transit: keep payload verbatim for legacy hosts & routers!
			frame = sim.PeerFrame{
				PacketID:       pktID,
				OuterArch:      sim.ArchIPv4,
				InnerArch:      "",
				OuterSrcDomain: tp.cfg.DomainID,
				OuterSrcHost:   hostID,
				OuterDstDomain: dstDomain,
				OuterDstHost:   dstHost,
				HeaderBytes:    20,
				Payload:        append([]byte(nil), payload...),
			}
		} else {
			// Tunnel non-IPv4 architecture inside ArchIPv4 over legacy transit AS!
			encap := make([]byte, 0, len(tunnelMagic)+len(arch)+1+len(payload))
			encap = append(encap, tunnelMagic...)
			encap = append(encap, []byte(arch)...)
			encap = append(encap, '|')
			encap = append(encap, payload...)
			frame = sim.PeerFrame{
				PacketID:       pktID,
				OuterArch:      sim.ArchIPv4,
				InnerArch:      "",
				OuterSrcDomain: tp.cfg.DomainID,
				OuterSrcHost:   hostID,
				OuterDstDomain: dstDomain,
				OuterDstHost:   dstHost,
				HeaderBytes:    28,
				Payload:        encap,
			}
		}
	} else {
		// Direct capable peering: preserve next-header InnerArch natively
		frame = sim.PeerFrame{
			PacketID:       pktID,
			OuterArch:      arch,
			InnerArch:      arch,
			OuterSrcDomain: tp.cfg.DomainID,
			OuterSrcHost:   hostID,
			OuterDstDomain: dstDomain,
			OuterDstHost:   dstHost,
			HeaderBytes:    24,
			Payload:        append([]byte(nil), payload...),
		}
	}

	if route.PathMTU > 0 && frame.HeaderBytes+len(frame.Payload) > route.PathMTU {
		return nil
	}
	return []sim.EdgeAction{{
		Kind:     sim.EdgeSendPeer,
		PeerPort: route.PeerPort,
		Frame:    frame,
	}}
}

func (tp *unionEdgeTP) OnPeerPacket(_ sim.Tick, _ int, frame sim.PeerFrame) []sim.EdgeAction {
	arch := frame.InnerArch
	payload := frame.Payload
	if bytes.HasPrefix(payload, tunnelMagic) {
		rest := payload[len(tunnelMagic):]
		if sep := bytes.IndexByte(rest, '|'); sep > 0 {
			arch = sim.ArchID(rest[:sep])
			payload = rest[sep+1:]
		}
	}
	if arch == "" {
		arch = frame.OuterArch
	}
	return []sim.EdgeAction{{
		Kind:     sim.EdgeDeliverHost,
		HostID:   frame.OuterDstHost,
		Arch:     arch,
		PacketID: frame.PacketID,
		Payload:  append([]byte(nil), payload...),
	}}
}

func (tp *unionEdgeTP) OnInternalPacket(_ sim.Tick, _ sim.Packet) []sim.EdgeAction { return nil }
func (tp *unionEdgeTP) OnTick(_ sim.Tick) []sim.EdgeAction                         { return nil }
func (tp *unionEdgeTP) SnapshotState() []byte                                      { return []byte("union-tp") }
func (tp *unionEdgeTP) RestoreState(_ []byte)                                      {}
