package candidate

import "netcompose/pkg/sim"

// Factory is the candidate InteriorFactory entry point compiled into cmd/net-eval.
type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

// NewFactory returns a new candidate InteriorFactory instance.
func NewFactory() sim.InteriorFactory {
	return &Factory{}
}

func (f *Factory) Name() string { return "candidate_stub" }

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	return &stubSwitch{id: cfg.ID}
}

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return &stubController{id: cfg.ID}
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	return &stubEdgeTP{cfg: cfg}
}

type stubSwitch struct{ id sim.NodeID }

func (s *stubSwitch) OnPacket(_ sim.Tick, _ int, _ sim.Packet) []sim.EmitAction      { return nil }
func (s *stubSwitch) OnLinkState(_ sim.Tick, _ int, _ bool) []sim.EmitAction         { return nil }
func (s *stubSwitch) OnTick(_ sim.Tick) []sim.EmitAction                             { return nil }
func (s *stubSwitch) OnPolicyDAG(_ sim.Tick, _ sim.NodeID, _ []int) []sim.EmitAction { return nil }
func (s *stubSwitch) SnapshotState() []byte                                          { return nil }
func (s *stubSwitch) RestoreState(_ []byte)                                          {}
func (s *stubSwitch) StateBytes() int                                                { return 0 }

type stubController struct{ id sim.NodeID }

func (c *stubController) OnPacket(_ sim.Tick, _ sim.Packet) []sim.EmitAction        { return nil }
func (c *stubController) OnTick(_ sim.Tick) []sim.EmitAction                        { return nil }
func (c *stubController) SetPolicy(_ sim.Tick, _ sim.PolicyIntent) []sim.EmitAction { return nil }
func (c *stubController) LiveView() sim.ControllerView                              { return sim.ControllerView{} }
func (c *stubController) SnapshotState() []byte                                     { return nil }
func (c *stubController) RestoreState(_ []byte)                                     {}

type stubEdgeTP struct{ cfg sim.EdgeTPConfig }

func (tp *stubEdgeTP) BootstrapHost(_ sim.NodeID) sim.BootstrapInfo                  { return sim.BootstrapInfo{} }
func (tp *stubEdgeTP) ProbePeer(_ int) sim.PeerProbeResult                           { return sim.PeerProbeResult{} }
func (tp *stubEdgeTP) OnHostSend(_ sim.Tick, _ uint64, _ sim.NodeID, _ sim.ArchID, _ sim.DomainID, _ sim.NodeID, _ []byte) []sim.EdgeAction {
	return nil
}
func (tp *stubEdgeTP) OnPeerPacket(_ sim.Tick, _ int, _ sim.PeerFrame) []sim.EdgeAction { return nil }
func (tp *stubEdgeTP) OnInternalPacket(_ sim.Tick, _ sim.Packet) []sim.EdgeAction       { return nil }
func (tp *stubEdgeTP) OnTick(_ sim.Tick) []sim.EdgeAction                               { return nil }
func (tp *stubEdgeTP) SnapshotState() []byte                                            { return nil }
func (tp *stubEdgeTP) RestoreState(_ []byte)                                            {}
