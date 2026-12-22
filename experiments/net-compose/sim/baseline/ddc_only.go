package baseline

import (
	"encoding/json"
	"netcompose/pkg/sim"
	"sort"
)

// DDCOnlyFactory implements a faithful DDC (Liu et al., NSDI '13) link-reversal data plane.
// It satisfies B1 (survivable connectivity under arbitrary link/switch failures without a control plane)
// and intentionally has NO self-stabilizing in-band control plane (fails B2 corruption/recovery/control).
type DDCOnlyFactory struct{}

func NewDDCOnly() *DDCOnlyFactory { return &DDCOnlyFactory{} }

func (f *DDCOnlyFactory) Name() string { return "ddc_only" }

func (f *DDCOnlyFactory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	ports := make([]sim.PortInfo, len(cfg.Ports))
	copy(ports, cfg.Ports)
	return &ddcSwitch{
		id:    cfg.ID,
		ports: ports,
		dags:  make(map[sim.NodeID]*ddcDestState),
	}
}

func (f *DDCOnlyFactory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &noopController{id: cfg.ID}
}

func (f *DDCOnlyFactory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	return nil
}

type ddcDestState struct {
	Dir       map[int]bool `json:"dir"`       // true = out, false = in
	LocalSeq  map[int]bool `json:"local_seq"` // 1-bit local reversal parity
	RemoteSeq map[int]bool `json:"remote_seq"`
	PolicyOut map[int]bool `json:"policy_out"` // preferred policy out-ports
}

type ddcSwitch struct {
	id    sim.NodeID
	ports []sim.PortInfo
	dags  map[sim.NodeID]*ddcDestState
}

func (s *ddcSwitch) ensureDest(dest sim.NodeID) *ddcDestState {
	st, ok := s.dags[dest]
	if !ok {
		st = &ddcDestState{
			Dir:       make(map[int]bool),
			LocalSeq:  make(map[int]bool),
			RemoteSeq: make(map[int]bool),
			PolicyOut: make(map[int]bool),
		}
		// Default orientation by NodeID order when no policy DAG installed yet
		for _, p := range s.ports {
			if p.IsCtrl {
				continue
			}
			st.Dir[p.Port] = p.Neighbor < s.id
		}
		s.dags[dest] = st
	}
	return st
}

func (s *ddcSwitch) OnPolicyDAG(_ sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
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
		st.LocalSeq[p.Port] = false
		st.RemoteSeq[p.Port] = false
	}
	s.dags[dest] = st
	return nil
}

func (s *ddcSwitch) OnLinkState(_ sim.Tick, port int, up bool) []sim.EmitAction {
	if port >= 0 && port < len(s.ports) {
		s.ports[port].Up = up
	}
	return nil
}

func (s *ddcSwitch) OnTick(_ sim.Tick) []sim.EmitAction { return nil }

func (s *ddcSwitch) OnPacket(_ sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	if pkt.Kind != sim.PacketData {
		return nil
	}
	if pkt.Dst == s.id {
		return []sim.EmitAction{{DeliverLocal: true, Packet: pkt}}
	}
	st := s.ensureDest(pkt.Dst)

	// DDC remote_seq / stale-outlink update on incoming physical port
	if inPort >= 0 && inPort < len(s.ports) {
		pktSeq := (pkt.Flags & 1) == 1
		if pktSeq != st.RemoteSeq[inPort] {
			st.RemoteSeq[inPort] = pktSeq
			st.Dir[inPort] = false // neighbor reversed link toward us -> link is now 'in'
		} else if st.Dir[inPort] {
			// Packet arrived on an 'out' link with matching remote_seq: stale outlink bounce!
			// Keep link as 'out' and bounce back if we have no other outlink, or reverse.
			st.Dir[inPort] = false
		}
	}

	// Pick an active outgoing link (preferring policy out-ports first, excluding inPort when possible)
	outPort := s.pickOutPort(st, inPort)
	if outPort < 0 {
		// Dead-end! Perform DDC full link reversal: flip all live 'in' links to 'out' and toggle local_seq
		for _, p := range s.ports {
			if p.IsCtrl || !p.Up {
				continue
			}
			if !st.Dir[p.Port] {
				st.Dir[p.Port] = true
				st.LocalSeq[p.Port] = !st.LocalSeq[p.Port]
			}
		}
		// Pick an out-port (preferring != inPort first, then inPort as last resort bounce)
		outPort = s.pickOutPort(st, inPort)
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

func (s *ddcSwitch) pickOutPort(st *ddcDestState, excludePort int) int {
	// Pass 1: active policy out-port != excludePort
	for _, p := range s.ports {
		if p.IsCtrl || !p.Up || p.Port == excludePort {
			continue
		}
		if st.Dir[p.Port] && st.PolicyOut[p.Port] {
			return p.Port
		}
	}
	// Pass 2: any active out-port != excludePort
	for _, p := range s.ports {
		if p.IsCtrl || !p.Up || p.Port == excludePort {
			continue
		}
		if st.Dir[p.Port] {
			return p.Port
		}
	}
	return -1
}

type ddcSnap struct {
	Dags map[sim.NodeID]*ddcDestState `json:"dags"`
}

func (s *ddcSwitch) SnapshotState() []byte {
	b, _ := json.Marshal(ddcSnap{Dags: s.dags})
	return b
}

func (s *ddcSwitch) RestoreState(data []byte) {
	var snap ddcSnap
	if err := json.Unmarshal(data, &snap); err == nil && snap.Dags != nil {
		s.dags = snap.Dags
	} else {
		// Corrupted bytes: corrupt existing directions into a random/broken state
		for _, st := range s.dags {
			for k := range st.Dir {
				st.Dir[k] = false
				st.LocalSeq[k] = !st.LocalSeq[k]
			}
		}
	}
}

func (s *ddcSwitch) StateBytes() int {
	keys := make([]string, 0, len(s.dags))
	for k := range s.dags {
		keys = append(keys, string(k))
	}
	sort.Strings(keys)
	return len(keys) * (len(s.ports)*4 + 16)
}

type noopController struct {
	id sim.NodeID
}

func (c *noopController) OnPacket(_ sim.Tick, _ sim.Packet) []sim.EmitAction        { return nil }
func (c *noopController) OnTick(_ sim.Tick) []sim.EmitAction                        { return nil }
func (c *noopController) SetPolicy(_ sim.Tick, _ sim.PolicyIntent) []sim.EmitAction { return nil }
func (c *noopController) LiveView() sim.ControllerView                              { return sim.ControllerView{} }
func (c *noopController) SnapshotState() []byte                                     { return []byte("noop") }
func (c *noopController) RestoreState(_ []byte)                                     {}
