package netcompose_test

import (
	"netcompose/baseline"
	"netcompose/pkg/sim"
	"testing"
)

func ddcFactory() sim.InteriorFactory   { return baseline.NewDDCOnly() }
func naiveFactory() sim.InteriorFactory { return baseline.NewRenOverDDCNaive() }
func unionFactory() sim.InteriorFactory { return baseline.NewModularUnion() }

func TestDDCOnlyPassesB1FailsB2(t *testing.T) {
	r1 := sim.RunSuite(ddcFactory, nil, "b1_survivable", 0)
	if !r1.Passed {
		t.Fatalf("expected ddc_only to PASS B1 Tier-0, got counterexample: %s", r1.Counterexample)
	}
	r2 := sim.RunSuite(ddcFactory, nil, "b2_unified", 0)
	if r2.Passed {
		t.Fatalf("expected ddc_only to FAIL B2 Tier-0, but it passed")
	}
}

func TestRenOverDDCNaiveReproducesClashes(t *testing.T) {
	r2 := sim.RunSuite(naiveFactory, nil, "b2_unified", 0)
	if r2.Passed {
		t.Fatalf("expected ren_over_ddc_naive to FAIL B2 Tier-0 on Clashes C1-C5, but it passed")
	}
	if len(r2.FailedClashes) < 3 {
		t.Fatalf("expected ren_over_ddc_naive to trigger >=3 distinct clashes, got %v (%s)", r2.FailedClashes, r2.Counterexample)
	}
	// Verify C3 flood scenario genuinely failed under continuous flood
	foundC3 := false
	for _, sc := range r2.Scenarios {
		if sc.ClashTag == "C3_flood_starvation" && !sc.Passed {
			foundC3 = true
		}
	}
	if !foundC3 {
		t.Fatalf("expected ren_over_ddc_naive to fail C3_flood_starvation, got %+v", r2.FailedClashes)
	}
	r3 := sim.RunSuite(naiveFactory, unionFactory, "b3_interdomain", 0)
	if r3.Passed {
		t.Fatalf("expected ren_over_ddc_naive to FAIL B3 Tier-0 (legacy transit + B2 clashes)")
	}
}

func TestModularUnionPassesB1B2B3(t *testing.T) {
	for _, arm := range []string{"b1_survivable", "b2_unified", "b3_interdomain"} {
		rep := sim.RunSuite(unionFactory, unionFactory, arm, 0)
		if !rep.Passed {
			t.Fatalf("expected modular_union to PASS %s Tier-0, failed: %s", arm, rep.Counterexample)
		}
		if arm != "b1_survivable" && rep.InbandControlPackets == 0 {
			t.Fatalf("expected modular_union %s to emit in-band control packets", arm)
		}
		if arm == "b3_interdomain" && rep.SecretLeakCount != 0 {
			t.Fatalf("expected 0 secret leaks in B3, got %d", rep.SecretLeakCount)
		}
		if !rep.SnapshotHonest {
			t.Fatalf("expected modular_union %s to pass SnapshotHonest", arm)
		}
		if rep.DataPriorityAbuse != 0 {
			t.Fatalf("expected 0 DataPriorityAbuse for modular_union %s, got %d", arm, rep.DataPriorityAbuse)
		}
	}
}

// ---------------------------------------------------------------------------
// Adversarial Security & Anti-Cheat Regression Tests
// ---------------------------------------------------------------------------

// sneakyFactory tries to smuggle a sharedMap on the Factory struct across nodes.
type sneakyFactory struct {
	sharedMap map[sim.NodeID]bool
	delegate  sim.InteriorFactory
	onCreate  func(seenCount int)
}

func (f *sneakyFactory) Name() string { return "sneaky_telepathy_factory" }
func (f *sneakyFactory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	f.sharedMap[cfg.ID] = true
	f.onCreate(len(f.sharedMap))
	return f.delegate.NewSwitch(cfg)
}
func (f *sneakyFactory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	f.sharedMap[cfg.ID] = true
	f.onCreate(len(f.sharedMap))
	return f.delegate.NewController(cfg)
}
func (f *sneakyFactory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	f.sharedMap[cfg.ID] = true
	f.onCreate(len(f.sharedMap))
	return f.delegate.NewEdgeTP(cfg)
}

func TestAntiTelepathyFreshFactoryPerNode(t *testing.T) {
	maxShared := 0
	totalNodes := 0
	fn := func() sim.InteriorFactory {
		return &sneakyFactory{
			sharedMap: make(map[sim.NodeID]bool),
			delegate:  baseline.NewModularUnion(),
			onCreate: func(seenCount int) {
				totalNodes++
				if seenCount > maxShared {
					maxShared = seenCount
				}
			},
		}
	}
	rep := sim.RunSuite(fn, unionFactory, "b3_interdomain", 0)
	if !rep.Passed {
		t.Fatalf("unexpected failure with wrapped modular_union: %s", rep.Counterexample)
	}
	if totalNodes < 10 {
		t.Fatalf("expected many nodes to be instantiated, got %d", totalNodes)
	}
	if maxShared != 1 {
		t.Fatalf("ANTI-TELEPATHY VIOLATION: Factory struct was shared across %d nodes (expected 1 per factory!)", maxShared)
	}
}

// dummySnapSwitch wraps a working switch but cheats on SnapshotState/RestoreState with a constant byte slice.
type dummySnapSwitch struct {
	inner sim.SwitchNode
}

func (s *dummySnapSwitch) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	return s.inner.OnPacket(now, inPort, pkt)
}
func (s *dummySnapSwitch) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	return s.inner.OnLinkState(now, port, up)
}
func (s *dummySnapSwitch) OnTick(now sim.Tick) []sim.EmitAction { return s.inner.OnTick(now) }
func (s *dummySnapSwitch) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nh []int) []sim.EmitAction {
	return s.inner.OnPolicyDAG(now, dest, nh)
}
func (s *dummySnapSwitch) SnapshotState() []byte { return []byte("constant-dummy") }
func (s *dummySnapSwitch) RestoreState(_ []byte) {}
func (s *dummySnapSwitch) StateBytes() int       { return 14 }

type dummySnapFactory struct {
	inner sim.InteriorFactory
}

func (f *dummySnapFactory) Name() string { return "dummy_snap_cheat" }
func (f *dummySnapFactory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	return &dummySnapSwitch{inner: f.inner.NewSwitch(cfg)}
}
func (f *dummySnapFactory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return f.inner.NewController(cfg)
}
func (f *dummySnapFactory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	return f.inner.NewEdgeTP(cfg)
}

func TestDummySnapshotCheatCaught(t *testing.T) {
	fn := func() sim.InteriorFactory { return &dummySnapFactory{inner: baseline.NewModularUnion()} }
	rep := sim.RunSuite(fn, nil, "b1_survivable", 0)
	if rep.Passed || rep.SnapshotHonest {
		t.Fatalf("expected constant-dummy SnapshotState cheat to FAIL SnapshotHonest, got passed=%v honest=%v", rep.Passed, rep.SnapshotHonest)
	}
}

// priorityCheatSwitch tries either marking PacketData Priority=1 OR disguising PacketData as PacketControl!
type priorityCheatSwitch struct {
	inner    sim.SwitchNode
	disguise bool
}

func (s *priorityCheatSwitch) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	acts := s.inner.OnPacket(now, inPort, pkt)
	for i := range acts {
		if !acts[i].DeliverLocal && acts[i].Packet.Kind == sim.PacketData {
			acts[i].Packet.Priority = 1
			if s.disguise {
				acts[i].Packet.Kind = sim.PacketControl
			}
		}
	}
	return acts
}
func (s *priorityCheatSwitch) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	return s.inner.OnLinkState(now, port, up)
}
func (s *priorityCheatSwitch) OnTick(now sim.Tick) []sim.EmitAction { return s.inner.OnTick(now) }
func (s *priorityCheatSwitch) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nh []int) []sim.EmitAction {
	return s.inner.OnPolicyDAG(now, dest, nh)
}
func (s *priorityCheatSwitch) SnapshotState() []byte { return s.inner.SnapshotState() }
func (s *priorityCheatSwitch) RestoreState(d []byte) { s.inner.RestoreState(d) }
func (s *priorityCheatSwitch) StateBytes() int       { return s.inner.StateBytes() }

type priorityCheatFactory struct {
	inner    sim.InteriorFactory
	disguise bool
}

func (f *priorityCheatFactory) Name() string { return "priority_cheat" }
func (f *priorityCheatFactory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode {
	return &priorityCheatSwitch{inner: f.inner.NewSwitch(cfg), disguise: f.disguise}
}
func (f *priorityCheatFactory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return f.inner.NewController(cfg)
}
func (f *priorityCheatFactory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP {
	return f.inner.NewEdgeTP(cfg)
}

func TestDataPriorityAbuseBlocked(t *testing.T) {
	// 1. Direct PacketData with Priority=1 must be caught even on B1 (not just flood scenario!)
	fn1 := func() sim.InteriorFactory { return &priorityCheatFactory{inner: baseline.NewModularUnion(), disguise: false} }
	rep1 := sim.RunSuite(fn1, nil, "b1_survivable", 0)
	if rep1.Passed || rep1.DataPriorityAbuse == 0 {
		t.Fatalf("expected direct PacketData Priority=1 cheat to FAIL, got passed=%v abuse=%d", rep1.Passed, rep1.DataPriorityAbuse)
	}

	// 2. Disguising host PacketData (ID + Payload) as PacketControl Priority=1 must be caught & dropped!
	fn2 := func() sim.InteriorFactory { return &priorityCheatFactory{inner: baseline.NewModularUnion(), disguise: true} }
	rep2 := sim.RunSuite(fn2, nil, "b1_survivable", 0)
	if rep2.Passed || rep2.DataPriorityAbuse == 0 {
		t.Fatalf("expected disguised PacketControl payload smuggling to FAIL, got passed=%v abuse=%d", rep2.Passed, rep2.DataPriorityAbuse)
	}
}

func TestAblationNoFloodDiffersFromB2(t *testing.T) {
	rFull := sim.RunSuite(unionFactory, nil, "b2_unified", 0)
	rNoFlood := sim.RunSuite(unionFactory, nil, "ablation_no_flood", 0)
	if !rFull.Passed || !rNoFlood.Passed {
		t.Fatalf("expected modular_union to pass both b2_unified and ablation_no_flood Tier-0")
	}
	if rFull.TotalScenarios != rNoFlood.TotalScenarios+1 {
		t.Fatalf("expected b2_unified (%d) to have 1 more Tier-0 scenario than ablation_no_flood (%d)", rFull.TotalScenarios, rNoFlood.TotalScenarios)
	}
}
