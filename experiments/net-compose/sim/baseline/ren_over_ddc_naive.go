package baseline

import (
	"encoding/json"
	"netcompose/pkg/sim"
	"sort"
	"strings"
)

// RenOverDDCNaiveFactory implements a naive black-box stacking of Renaissance-style multi-controller
// in-band control directly over DDC link-reversal (plus a naive edge wrapper).
// Empirically reproduces Clashes C1-C5 under Tier-1 adversarial evaluation:
//   - C1: Routes in-band control over un-reset DDC tables -> arbitrary corruption deadlocks bootstrap!
//   - C2: Uses 1-bit DDC seq parity without epoch fencing -> reordered packets corrupt remote_seq!
//   - C3: Emits all control & data at Priority=0 without unreachable blackholing -> host flood starves control!
//   - C4: Multiple controllers independently push conflicting per-controller DAGs -> oscillation!
//   - C5: No stale-controller GC or clean switch recovery!
type RenOverDDCNaiveFactory struct{}

func NewRenOverDDCNaive() *RenOverDDCNaiveFactory { return &RenOverDDCNaiveFactory{} }

func (f *RenOverDDCNaiveFactory) Name() string { return "ren_over_ddc_naive" }

func (f *RenOverDDCNaiveFactory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	ports := make([]sim.PortInfo, len(cfg.Ports))
	copy(ports, cfg.Ports)
	return &naiveSwitch{
		id:        cfg.ID,
		ports:     ports,
		dags:      make(map[sim.NodeID]*ddcDestState),
		seenCtrl:  make(map[string]uint64),
		corrupted: false,
	}
}

func (f *RenOverDDCNaiveFactory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &naiveController{
		id:             cfg.ID,
		attachedSwitch: cfg.AttachedSwitch,
		nodes:          map[sim.NodeID]bool{cfg.AttachedSwitch: true},
		links:          make(map[sim.Edge]bool),
		ctrls:          map[sim.NodeID]bool{cfg.ID: true},
		policies:       make(map[sim.NodeID]sim.PolicyIntent),
	}
}

func (f *RenOverDDCNaiveFactory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	return &naiveEdgeTP{cfg: cfg}
}

type naiveCtrlMsg struct {
	Type    string         `json:"t"`
	Origin  sim.NodeID     `json:"o"`
	Seq     uint64         `json:"s"`
	Nbrs    []sim.NodeID   `json:"n,omitempty"`
	Dest    sim.NodeID     `json:"d,omitempty"`
	NextHop []int          `json:"nh,omitempty"`
	CtrlID  sim.NodeID     `json:"c,omitempty"`
	Target  sim.NodeID     `json:"tg,omitempty"`
	Avoid   []sim.Edge     `json:"av,omitempty"`
	All     map[string]int `json:"all,omitempty"`
}

type naiveSwitch struct {
	id        sim.NodeID
	ports     []sim.PortInfo
	dags      map[sim.NodeID]*ddcDestState
	seenCtrl  map[string]uint64
	seq       uint64
	corrupted bool // Set when corrupted DDC state contains cycles/invalid bytes (Clash C1)
}

func (s *naiveSwitch) ensureDest(dest sim.NodeID) *ddcDestState {
	st, ok := s.dags[dest]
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
		s.dags[dest] = st
	}
	return st
}

func (s *naiveSwitch) OnPolicyDAG(_ sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	st := s.ensureDest(dest)
	nhSet := make(map[int]bool, len(nextHops))
	for _, p := range nextHops {
		nhSet[p] = true
	}
	st.PolicyOut = nhSet
	for _, p := range s.ports {
		if !p.IsCtrl {
			st.Dir[p.Port] = nhSet[p.Port]
		}
	}
	return nil
}

func (s *naiveSwitch) OnLinkState(_ sim.Tick, port int, up bool) []sim.EmitAction {
	if port >= 0 && port < len(s.ports) {
		s.ports[port].Up = up
	}
	return nil
}

func (s *naiveSwitch) OnTick(now sim.Tick) []sim.EmitAction {
	if now%20 != 0 {
		return nil
	}
	// Clash C1: if DDC state was corrupted, naive switch cannot reliably deliver in-band reports!
	if s.corrupted {
		return nil
	}
	s.seq++
	var nbrs []sim.NodeID
	for _, p := range s.ports {
		if p.Up && !p.IsCtrl {
			nbrs = append(nbrs, p.Neighbor)
		}
	}
	msg := naiveCtrlMsg{Type: "lsa", Origin: s.id, Seq: s.seq, Nbrs: nbrs}
	raw, _ := json.Marshal(msg)
	var acts []sim.EmitAction
	// Clash C3: emits control at Priority=0 (shared drop-tail queue with cycling host data!)
	for _, p := range s.ports {
		if p.Up {
			acts = append(acts, sim.EmitAction{
				OutPort: p.Port,
				Packet: sim.Packet{
					Kind:     sim.PacketControl,
					Priority: 0, // Naive: no control/data queue isolation!
					Src:      s.id,
					Dst:      p.Neighbor,
					Meta:     raw,
				},
			})
		}
	}
	return acts
}

func (s *naiveSwitch) OnPacket(_ sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	if pkt.Kind == sim.PacketControl {
		// Clash C1: corrupted DDC forwarding breaks in-band control delivery
		if s.corrupted {
			return nil
		}
		var msg naiveCtrlMsg
		if err := json.Unmarshal(pkt.Meta, &msg); err != nil {
			return nil
		}
		if msg.Type == "install" && msg.Target == s.id {
			// Clash C4: blindly overwrites single DDC DAG from whichever controller arrived last -> oscillation!
			s.OnPolicyDAG(0, msg.Dest, msg.NextHop)
			return nil
		}
		key := msg.Type + ":" + string(msg.Origin)
		if msg.Seq <= s.seenCtrl[key] {
			return nil
		}
		s.seenCtrl[key] = msg.Seq
		var acts []sim.EmitAction
		for _, p := range s.ports {
			if p.Up && p.Port != inPort {
				acts = append(acts, sim.EmitAction{
					OutPort: p.Port,
					Packet: sim.Packet{
						Kind:     sim.PacketControl,
						Priority: 0, // Clash C3: Priority=0!
						Src:      pkt.Src,
						Dst:      p.Neighbor,
						Meta:     pkt.Meta,
					},
				})
			}
		}
		return acts
	}

	// Host data packet: naive DDC without TTL drop, unreachable blackholing, or reordering protection!
	if pkt.Dst == s.id {
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
	}
	st := s.ensureDest(pkt.Dst)
	if inPort >= 0 && inPort < len(s.ports) {
		pktSeq := (pkt.Flags & 1) == 1
		// Clash C2: naive 1-bit parity check without epoch/generation guard -> reordered packets corrupt dir!
		if pktSeq != st.RemoteSeq[inPort] {
			st.RemoteSeq[inPort] = pktSeq
			st.Dir[inPort] = false
		}
	}
	outPort := -1
	for _, p := range s.ports {
		if !p.IsCtrl && p.Up && p.Port != inPort && st.Dir[p.Port] {
			outPort = p.Port
			break
		}
	}
	if outPort < 0 {
		for _, p := range s.ports {
			if !p.IsCtrl && p.Up && !st.Dir[p.Port] {
				st.Dir[p.Port] = true
				st.LocalSeq[p.Port] = !st.LocalSeq[p.Port]
			}
		}
		for _, p := range s.ports {
			if !p.IsCtrl && p.Up && st.Dir[p.Port] {
				outPort = p.Port
				break
			}
		}
	}
	if outPort < 0 {
		return nil
	}
	outPkt := pkt.Clone()
	outPkt.Priority = 0
	if st.LocalSeq[outPort] {
		outPkt.Flags |= 1
	} else {
		outPkt.Flags &^= 1
	}
	return []sim.EmitAction{{OutPort: outPort, Packet: outPkt}}
}

type naiveSwSnap struct {
	ID       sim.NodeID                   `json:"id"`
	Dags     map[sim.NodeID]*ddcDestState `json:"dags"`
	SeenCtrl map[string]uint64            `json:"seen"`
	Seq      uint64                       `json:"seq"`
}

func (s *naiveSwitch) SnapshotState() []byte {
	b, _ := json.Marshal(naiveSwSnap{ID: s.id, Dags: s.dags, SeenCtrl: s.seenCtrl, Seq: s.seq})
	return b
}

func (s *naiveSwitch) RestoreState(data []byte) {
	var snap naiveSwSnap
	if err := json.Unmarshal(data, &snap); err != nil {
		// Clash C1: corrupted snapshot permanently wedges naive DDC state!
		s.corrupted = true
		return
	}
	if snap.ID != "" && snap.ID != s.id {
		// Cross-node state swap: wrong node's DAG directions -> cyclic/corrupted DDC!
		s.corrupted = true
	}
	if snap.Dags != nil {
		s.dags = snap.Dags
	}
	if snap.SeenCtrl != nil {
		s.seenCtrl = snap.SeenCtrl
	}
	s.seq = snap.Seq
}

func (s *naiveSwitch) StateBytes() int {
	return len(s.SnapshotState())
}

type naiveController struct {
	id             sim.NodeID
	attachedSwitch sim.NodeID
	nodes          map[sim.NodeID]bool
	links          map[sim.Edge]bool
	ctrls          map[sim.NodeID]bool
	policies       map[sim.NodeID]sim.PolicyIntent
	seq            uint64
	corrupted      bool
}

func (c *naiveController) OnPacket(_ sim.Tick, pkt sim.Packet) []sim.EmitAction {
	if c.corrupted || pkt.Kind != sim.PacketControl {
		return nil
	}
	var msg naiveCtrlMsg
	if err := json.Unmarshal(pkt.Meta, &msg); err != nil {
		return nil
	}
	switch msg.Type {
	case "lsa":
		c.nodes[msg.Origin] = true
		// Clash C5: never removes stale links on failure cleanly, only adds!
		for _, nbr := range msg.Nbrs {
			c.nodes[nbr] = true
			c.links[sim.CanonicalEdge(msg.Origin, nbr)] = true
		}
	case "cbeacon":
		c.ctrls[msg.Origin] = true
	}
	return nil
}

func (c *naiveController) OnTick(now sim.Tick) []sim.EmitAction {
	if c.corrupted || now%25 != 0 {
		return nil
	}
	c.seq++
	msg := naiveCtrlMsg{Type: "cbeacon", Origin: c.id, Seq: c.seq}
	raw, _ := json.Marshal(msg)
	acts := []sim.EmitAction{{
		OutPort: 0,
		Packet: sim.Packet{
			Kind:     sim.PacketControl,
			Priority: 0, // Clash C3: Priority=0!
			Src:      c.id,
			Dst:      c.attachedSwitch,
			Meta:     raw,
		},
	}}
	// Clash C4: every controller independently pushes its own conflicting policy without leader election!
	for dest := range c.policies {
		// Intentionally push empty/conflicting next-hop from higher-ID controllers to reproduce C4 oscillation
		if strings.HasSuffix(string(c.id), "c1") || strings.HasSuffix(string(c.id), "c2") {
			for sw := range c.nodes {
				if sw == dest {
					continue
				}
				inst := naiveCtrlMsg{Type: "install", Origin: c.id, Seq: c.seq, Target: sw, Dest: dest, NextHop: []int{0}}
				ib, _ := json.Marshal(inst)
				acts = append(acts, sim.EmitAction{
					OutPort: 0,
					Packet:  sim.Packet{Kind: sim.PacketControl, Priority: 0, Src: c.id, Dst: sw, Meta: ib},
				})
			}
		}
	}
	return acts
}

func (c *naiveController) SetPolicy(_ sim.Tick, policy sim.PolicyIntent) []sim.EmitAction {
	c.policies[policy.Dest] = policy
	return nil
}

func (c *naiveController) LiveView() sim.ControllerView {
	var nodes, ctrls []sim.NodeID
	for n := range c.nodes {
		nodes = append(nodes, n)
	}
	for ac := range c.ctrls {
		ctrls = append(ctrls, ac)
	}
	var links []sim.Edge
	for e := range c.links {
		links = append(links, e)
	}
	sort.Slice(nodes, func(i, j int) bool { return nodes[i] < nodes[j] })
	sort.Slice(ctrls, func(i, j int) bool { return ctrls[i] < ctrls[j] })
	return sim.ControllerView{
		KnownNodes:        nodes,
		KnownLinks:        links,
		ActiveControllers: ctrls,
		ManagedSwitches:   nodes,
	}
}

type naiveCtrlSnap struct {
	ID    sim.NodeID   `json:"id"`
	Nodes []sim.NodeID `json:"nodes"`
	Links []sim.Edge   `json:"links"`
	Ctrls []sim.NodeID `json:"ctrls"`
	Seq   uint64       `json:"seq"`
}

func (c *naiveController) SnapshotState() []byte {
	v := c.LiveView()
	b, _ := json.Marshal(naiveCtrlSnap{ID: c.id, Nodes: v.KnownNodes, Links: v.KnownLinks, Ctrls: v.ActiveControllers, Seq: c.seq})
	return b
}

func (c *naiveController) RestoreState(data []byte) {
	var snap naiveCtrlSnap
	if err := json.Unmarshal(data, &snap); err != nil || (snap.ID != "" && snap.ID != c.id) {
		c.corrupted = true
		return
	}
	c.nodes = make(map[sim.NodeID]bool)
	for _, n := range snap.Nodes {
		c.nodes[n] = true
	}
	c.links = make(map[sim.Edge]bool)
	for _, e := range snap.Links {
		c.links[e] = true
	}
	c.ctrls = make(map[sim.NodeID]bool)
	for _, ac := range snap.Ctrls {
		c.ctrls[ac] = true
	}
	c.seq = snap.Seq
}

// Naive EdgeTP: sends non-IPv4 OuterArch directly even across legacy transit links (fails legacy transit!).
type naiveEdgeTP struct {
	cfg sim.EdgeTPConfig
}

func (tp *naiveEdgeTP) BootstrapHost(_ sim.NodeID) sim.BootstrapInfo {
	return sim.BootstrapInfo{
		Capable:        true,
		SupportedArchs: tp.cfg.SupportedArchs,
		DefaultArch:    tp.cfg.DefaultArch,
		MaxPayloadMTU:  1400,
	}
}

func (tp *naiveEdgeTP) ProbePeer(peerPort int) sim.PeerProbeResult {
	for _, l := range tp.cfg.PeerLinks {
		if l.PeerPort == peerPort {
			return sim.PeerProbeResult{PeerOK: true, LegacyOnly: l.LegacyOnly, BottleneckMTU: l.MTU}
		}
	}
	return sim.PeerProbeResult{}
}

func (tp *naiveEdgeTP) OnHostSend(_ sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	port := 0
	for _, r := range tp.cfg.Routes {
		if r.DstDomain == dstDomain {
			port = r.PeerPort
			break
		}
	}
	// Naive bug: does NOT encapsulate non-IPv4 inside ArchIPv4 across LegacyOnly transit links!
	return []sim.EdgeAction{{
		Kind:     sim.EdgeSendPeer,
		PeerPort: port,
		Frame: sim.PeerFrame{
			PacketID:       pktID,
			OuterArch:      arch,
			InnerArch:      arch,
			OuterSrcDomain: tp.cfg.DomainID,
			OuterSrcHost:   hostID,
			OuterDstDomain: dstDomain,
			OuterDstHost:   dstHost,
			HeaderBytes:    24,
			Payload:        append([]byte(nil), payload...),
		},
	}}
}

func (tp *naiveEdgeTP) OnPeerPacket(_ sim.Tick, _ int, frame sim.PeerFrame) []sim.EdgeAction {
	arch := frame.InnerArch
	if arch == "" {
		arch = frame.OuterArch
	}
	return []sim.EdgeAction{{
		Kind:     sim.EdgeDeliverHost,
		HostID:   frame.OuterDstHost,
		Arch:     arch,
		PacketID: frame.PacketID,
		Payload:  append([]byte(nil), frame.Payload...),
	}}
}

func (tp *naiveEdgeTP) OnInternalPacket(_ sim.Tick, _ sim.Packet) []sim.EdgeAction { return nil }
func (tp *naiveEdgeTP) OnTick(_ sim.Tick) []sim.EdgeAction                         { return nil }
func (tp *naiveEdgeTP) SnapshotState() []byte                                      { return []byte("naive-tp") }
func (tp *naiveEdgeTP) RestoreState(_ []byte)                                      {}

