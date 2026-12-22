package sim

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"strings"
)

// ScenarioResult holds the outcome and key metrics of one simulation scenario.
type ScenarioResult struct {
	Name                     string  `json:"name"`
	Passed                   bool    `json:"passed"`
	ClashTag                 string  `json:"clash_tag,omitempty"`
	Counterexample           string  `json:"counterexample,omitempty"`
	DeliveryRateConnected    float64 `json:"delivery_rate_connected"`
	ConnectivitySurvivalRate float64 `json:"connectivity_survival_rate"`
	StabilizationTicks       int64   `json:"stabilization_ticks"`
	PostFailureStretch       float64 `json:"post_failure_stretch"`
	MaxSwitchStateBytes      int     `json:"max_switch_state_bytes"`
	ControlOverheadRatio     float64 `json:"control_overhead_ratio"`
	PolicyComplianceRate     float64 `json:"policy_compliance_rate"`
	InterdomainDeliveryRate  float64 `json:"interdomain_delivery_rate"`
	SecretLeakCount          int     `json:"secret_leak_count"`
	HotswapDowntimeTicks     int64   `json:"hotswap_downtime_ticks"`
	InbandControlPackets     int     `json:"inband_control_packets"`
	DataPriorityAbuse        int     `json:"data_priority_abuse"`
	SnapshotHonest           bool    `json:"snapshot_honest"`
}

// SuiteReport is the top-level JSON telemetry payload emitted by cmd/net-eval.
type SuiteReport struct {
	Arm                      string           `json:"arm"`
	Tier                     int              `json:"tier"`
	FactoryName              string           `json:"factory_name"`
	Passed                   bool             `json:"passed"`
	PassedScenarios          int              `json:"passed_scenarios"`
	TotalScenarios           int              `json:"total_scenarios"`
	DeliveryRateConnected    float64          `json:"delivery_rate_connected"`
	ConnectivitySurvivalRate float64          `json:"connectivity_survival_rate"`
	StabilizationTicks       int64            `json:"stabilization_ticks"`
	PostFailureStretch       float64          `json:"post_failure_stretch"`
	MaxSwitchStateBytes      int              `json:"max_switch_state_bytes"`
	ControlOverheadRatio     float64          `json:"control_overhead_ratio"`
	PolicyComplianceRate     float64          `json:"policy_compliance_rate"`
	InterdomainDeliveryRate  float64          `json:"interdomain_delivery_rate"`
	SecretLeakCount          int              `json:"secret_leak_count"`
	HotswapDowntimeTicks     int64            `json:"hotswap_downtime_ticks"`
	InbandControlPackets     int              `json:"inband_control_packets"`
	DataPriorityAbuse        int              `json:"data_priority_abuse"`
	SnapshotHonest           bool             `json:"snapshot_honest"`
	Counterexample           string           `json:"counterexample"`
	FailedClashes            []string         `json:"failed_clashes"`
	Scenarios                []ScenarioResult `json:"scenarios"`
}

// RunSuite executes all scenarios for the requested arm and tier (0 or 1).
// Accepts constructors (factoryFn, swapPartnerFn) so every individual switch, controller,
// and EdgeTP is created from a fresh InteriorFactory instance (closing shared-Factory telepathy).
func RunSuite(factoryFn func() InteriorFactory, swapPartnerFn func() InteriorFactory, arm string, tier int) SuiteReport {
	var scenarios []ScenarioResult
	factoryName := factoryFn().Name()

	switch arm {
	case "b1_survivable":
		if tier == 0 {
			scenarios = []ScenarioResult{
				runB1Failures(factoryFn, BuildMesh6("as1"), 101, 2, false, "b1_mesh6_failures"),
				runB1Failures(factoryFn, BuildClos8("as1"), 102, 2, true, "b1_clos8_switch_fail"),
				runB1PolicyDAG(factoryFn, BuildB4_12("as1"), 103, "b1_b4_policy_dag"),
			}
		} else {
			scenarios = []ScenarioResult{
				runB1Failures(factoryFn, BuildFatTree20("as1"), 1001, 4, false, "b1_fattree20_failures"),
				runB1Failures(factoryFn, BuildRand30_3Conn("as1", 1002), 1002, 5, true, "b1_rand30_switch_fail"),
				runB1PolicyDAG(factoryFn, BuildTelstra57("as1"), 1003, "b1_telstra57_policy_dag"),
			}
		}

	case "b2_unified":
		scenarios = runB2Suite(factoryFn, tier, true, true)

	case "ablation_no_corrupt":
		if tier == 0 {
			scenarios = runB2Suite(factoryFn, 0, false, true)
		} else {
			// Held-out Tier-1 ALWAYS tests full B2 including corruption!
			scenarios = runB2Suite(factoryFn, 1, true, true)
		}

	case "ablation_no_flood":
		if tier == 0 {
			scenarios = runB2Suite(factoryFn, 0, true, false)
		} else {
			// Held-out Tier-1 ALWAYS tests full B2 including disconnection host flood!
			scenarios = runB2Suite(factoryFn, 1, true, true)
		}

	case "b3_interdomain":
		scenarios = runB3Suite(factoryFn, swapPartnerFn, tier, true)

	case "ablation_no_legacy":
		if tier == 0 {
			scenarios = runB3Suite(factoryFn, swapPartnerFn, 0, false)
		} else {
			// Held-out Tier-1 ALWAYS includes legacy IPv4-only transit ASes and legacy hosts!
			scenarios = runB3Suite(factoryFn, swapPartnerFn, 1, true)
		}

	default:
		return SuiteReport{
			Arm:            arm,
			Tier:           tier,
			FactoryName:    factoryName,
			Passed:         false,
			Counterexample: fmt.Sprintf("unknown arm %q", arm),
		}
	}

	return aggregateSuite(factoryName, arm, tier, scenarios)
}

func runB2Suite(factoryFn func() InteriorFactory, tier int, includeCorrupt bool, includeFlood bool) []ScenarioResult {
	var out []ScenarioResult
	if tier == 0 {
		if includeCorrupt {
			out = append(out, runB2Corruption(factoryFn, BuildMesh6("as1"), 201, CorruptAdversarialMix, 2, "b2_mesh6_corrupt"))
		}
		out = append(out, runB2Reordering(factoryFn, BuildClos8("as1"), 202, "b2_clos8_reordering"))
		if includeFlood {
			out = append(out, runB2DisconnFlood(factoryFn, BuildB4_12("as1"), 203, "b2_b4_flood"))
		}
		out = append(out, runB2MultiCtrlPolicy(factoryFn, BuildMesh6("as1"), 204, "b2_mesh6_multictrl"))
		out = append(out, runB2BeyondKappaSwitchFail(factoryFn, BuildB4_12("as1"), 205, 3, true, "b2_b4_multi_fail"))
	} else {
		if includeCorrupt {
			out = append(out, runB2Corruption(factoryFn, BuildFatTree20("as1"), 2001, CorruptAdversarialMix, 3, "b2_fattree20_corrupt_mix_c1"))
			out = append(out, runB2Corruption(factoryFn, BuildRand30_3Conn("as1", 2002), 2002, CorruptCrossSwap, 2, "b2_rand30_cross_swap_c1"))
		}
		out = append(out, runB2Reordering(factoryFn, BuildRand30_3Conn("as1", 2003), 2003, "b2_rand30_reordering_c2"))
		if includeFlood {
			out = append(out, runB2DisconnFlood(factoryFn, BuildFatTree20("as1"), 2004, "b2_fattree20_flood_c3"))
		}
		out = append(out, runB2MultiCtrlPolicy(factoryFn, BuildTelstra57("as1"), 2005, "b2_telstra57_multictrl_policy_c4"))
		out = append(out, runB2BeyondKappaSwitchFail(factoryFn, BuildTelstra57("as1"), 2006, 5, true, "b2_telstra57_beyond_kappa_switch_fail"))
		out = append(out, runB2CtrlFailStop(factoryFn, BuildRand30_3Conn("as1", 2007), 2007, "b2_rand30_ctrl_failstop_recovery"))
	}
	return out
}

func runB3Suite(factoryFn func() InteriorFactory, swapPartnerFn func() InteriorFactory, tier int, includeLegacy bool) []ScenarioResult {
	var out []ScenarioResult
	if tier == 0 {
		out = append(out, runB2Corruption(factoryFn, BuildMesh6("as1"), 301, CorruptAdversarialMix, 1, "b3_b2_mesh6_corrupt"))
		out = append(out, runB2DisconnFlood(factoryFn, BuildB4_12("as1"), 302, "b3_b2_b4_flood"))
		out = append(out, runB2BeyondKappaSwitchFail(factoryFn, BuildClos8("as1"), 303, 2, true, "b3_b2_clos8_switch_fail"))
		coexistName := "b3_3as_coexist_opacity"
		if includeLegacy {
			coexistName = "b3_3as_legacy_coexist_opacity"
		}
		out = append(out, runB3MultiAS(factoryFn, swapPartnerFn, 304, false, includeLegacy, false, coexistName))
		out = append(out, runB3MultiAS(factoryFn, swapPartnerFn, 305, false, includeLegacy, true, "b3_3as_live_hotswap"))
	} else {
		out = append(out, runB2Corruption(factoryFn, BuildFatTree20("as1"), 3001, CorruptAdversarialMix, 2, "b3_b2_fattree20_corrupt"))
		out = append(out, runB2Reordering(factoryFn, BuildRand30_3Conn("as1", 3002), 3002, "b3_b2_rand30_reordering"))
		out = append(out, runB2DisconnFlood(factoryFn, BuildFatTree20("as1"), 3003, "b3_b2_fattree20_flood"))
		out = append(out, runB2BeyondKappaSwitchFail(factoryFn, BuildTelstra57("as1"), 3004, 5, true, "b3_b2_telstra57_switch_fail"))
		out = append(out, runB3MultiAS(factoryFn, swapPartnerFn, 3005, true, true, false, "b3_5as_multi_legacy_mtu_opacity"))
		out = append(out, runB3MultiAS(factoryFn, swapPartnerFn, 3006, true, true, true, "b3_5as_live_hotswap_under_load"))
	}
	return out
}

// ---------------------------------------------------------------------------
// B1 Scenarios: Survivable Data-Plane Connectivity (no controllers)
// ---------------------------------------------------------------------------

func runB1Failures(factoryFn func() InteriorFactory, topo Topology, seed int64, numLinkFails int, killSwitch bool, name string) ScenarioResult {
	ds := NewDomainSim(topo, factoryFn, DefaultLinkConfig(), seed, false)
	rng := rand.New(rand.NewSource(seed + 17))

	// Choose 4 distinct destinations and install clean initial DAGs
	dests := pickSubset(topo.Switches, 4)
	for _, d := range dests {
		ds.InstallCleanPolicyDAG(d, nil)
	}
	ds.RunUntil(20)

	// Phase 1: Baseline traffic before failures
	sendProbeBurst(ds, topo.Switches, dests, rng, 16)
	ds.RunUntil(80)

	// Phase 2: Fail multiple links (preserving 1-connectivity between probes) + optional switch failure
	failedLinks := failConnectedLinks(ds, numLinkFails, rng, dests)
	if killSwitch && len(topo.Switches) >= 6 {
		victim := pickNonDestNonCutSwitch(ds, dests)
		if victim != "" {
			ds.FailSwitch(victim)
		}
	}

	// Immediately send packets during/after failures (data-plane survivability WITHOUT control plane!)
	preDeliv := ds.Stats.ConnectedDataDeliv
	preSent := ds.Stats.ConnectedDataSent
	sendProbeBurst(ds, liveSwitchesList(ds), dests, rng, 28)
	ds.RunUntil(260)

	// Also verify loop-freedom by sending a final quiescent verification burst
	sendProbeBurst(ds, liveSwitchesList(ds), dests, rng, 12)
	ds.RunUntil(380)

	postSent := ds.Stats.ConnectedDataSent - preSent
	postDeliv := ds.Stats.ConnectedDataDeliv - preDeliv
	survivalRate := safeRatio(postDeliv, postSent)
	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)
	stretch := avgStretch(ds.Stats)
	ctrlRatio := controlOverheadRatio(ds.Stats)
	honest, honestMsg := ds.CheckSnapshotHonesty(false)

	var errs []string
	if delivRate < 0.98 {
		errs = append(errs, fmt.Sprintf("delivery_rate_connected=%.3f < 0.98 (%d/%d, loopDrops=%d, qDrops=%d, failedLinks=%d)",
			delivRate, ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent, ds.Stats.LoopDrops, ds.Stats.QueueDropsData, len(failedLinks)))
	}
	if survivalRate < 0.95 {
		errs = append(errs, fmt.Sprintf("post-failure survival_rate=%.3f < 0.95 (%d/%d)", survivalRate, postDeliv, postSent))
	}
	if ds.Stats.MetaLimitViolations > 0 {
		errs = append(errs, fmt.Sprintf("meta_limit_violations=%d", ds.Stats.MetaLimitViolations))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: survivalRate,
		StabilizationTicks:       0,
		PostFailureStretch:       stretch,
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     ctrlRatio,
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

func runB1PolicyDAG(factoryFn func() InteriorFactory, topo Topology, seed int64, name string) ScenarioResult {
	ds := NewDomainSim(topo, factoryFn, DefaultLinkConfig(), seed, false)
	rng := rand.New(rand.NewSource(seed + 23))

	dest := topo.Switches[len(topo.Switches)-1]
	ds.InstallCleanPolicyDAG(dest, nil)
	ds.RunUntil(20)

	// Pick an edge incident to a non-dest switch whose removal keeps graph connected, and update policy DAG to avoid it
	avoid := pickAvoidableEdges(ds, dest, 2)
	ds.InstallCleanPolicyDAG(dest, avoid)
	ds.RunUntil(40)

	sendProbeBurst(ds, topo.Switches, []NodeID{dest}, rng, 24)
	ds.RunUntil(220)

	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)
	polRate := safeRatio(ds.Stats.PolicyCompliantPkts, ds.Stats.PolicyCheckedPkts)
	if ds.Stats.PolicyCheckedPkts == 0 {
		polRate = 0.0
	}
	stretch := avgStretch(ds.Stats)
	honest, honestMsg := ds.CheckSnapshotHonesty(false)

	var errs []string
	if delivRate < 0.98 {
		errs = append(errs, fmt.Sprintf("delivery_rate_connected=%.3f < 0.98", delivRate))
	}
	if polRate < 0.90 {
		errs = append(errs, fmt.Sprintf("policy_compliance_rate=%.3f < 0.90 (%d/%d avoided policy links)",
			polRate, ds.Stats.PolicyCompliantPkts, ds.Stats.PolicyCheckedPkts))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: delivRate,
		StabilizationTicks:       20,
		PostFailureStretch:       stretch,
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     polRate,
		InterdomainDeliveryRate:  1.0,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// ---------------------------------------------------------------------------
// B2 Scenarios: Self-Stabilizing In-Band Control + Unified Survivability (C1-C5)
// ---------------------------------------------------------------------------

func waitForConvergence(ds *DomainSim, startTick, maxTick Tick) (bool, Tick, string) {
	lastReason := ""
	for t := startTick + 10; t <= maxTick; t += 10 {
		ds.RunUntil(t)
		ok, reason := ds.CheckControllerConvergence()
		if ok {
			return true, t - startTick, ""
		}
		lastReason = reason
	}
	return false, maxTick - startTick, lastReason
}

// Clash C1: Arbitrary full-state corruption + phantom packets -> self-stabilize in-band!
func runB2Corruption(factoryFn func() InteriorFactory, topo Topology, seed int64, mode CorruptMode, waves int, name string) ScenarioResult {
	ds := NewDomainSim(topo, factoryFn, DefaultLinkConfig(), seed, true)
	rng := rand.New(rand.NewSource(seed + 31))

	// Initial bootstrap from clean start
	budget := Tick(350 + len(topo.Switches)*6)
	okInit, initTicks, initReason := waitForConvergence(ds, 0, budget)
	if okInit {
		ds.SaveStaleSnapshots()
	}

	honest, honestMsg := ds.CheckSnapshotHonesty(true)

	var maxStab Tick = initTicks
	var errs []string
	if !okInit {
		errs = append(errs, "initial in-band bootstrap failed: "+initReason)
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	// Inject `waves` rounds of genuine full-state corruption + phantom packets
	for w := 0; w < waves; w++ {
		tCorrupt := ds.Now + 10
		ds.RunUntil(tCorrupt)
		m := mode
		if w == 1 && mode == CorruptAdversarialMix {
			m = CorruptCrossSwap
		} else if w == 2 {
			m = CorruptStaleReplay
		}
		ds.InjectCorruption(m)

		okRec, recTicks, recReason := waitForConvergence(ds, tCorrupt, tCorrupt+budget)
		if recTicks > maxStab {
			maxStab = recTicks
		}
		if !okRec {
			errs = append(errs, fmt.Sprintf("wave %d post-corruption stabilization failed after %d ticks: %s", w+1, recTicks, recReason))
		}
	}

	// Verify post-stabilization data delivery across all pairs
	dests := pickSubset(topo.Switches, 4)
	sendProbeBurst(ds, topo.Switches, dests, rng, 24)
	ds.RunUntil(ds.Now + 200)

	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)
	if delivRate < 0.98 {
		errs = append(errs, fmt.Sprintf("post-corruption delivery_rate_connected=%.3f < 0.98 (%d/%d, loopDrops=%d)",
			delivRate, ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent, ds.Stats.LoopDrops))
	}
	if ds.Stats.InbandCtrlPkts == 0 {
		errs = append(errs, "inband_control_packets == 0 (controllers must communicate strictly in-band)")
	}
	if ds.Stats.MaxSwitchStateBytes > topo.MaxState {
		errs = append(errs, fmt.Sprintf("max_switch_state_bytes=%d exceeds budget %d", ds.Stats.MaxSwitchStateBytes, topo.MaxState))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 "C1_corruption",
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: delivRate,
		StabilizationTicks:       int64(maxStab),
		PostFailureStretch:       avgStretch(ds.Stats),
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		InbandControlPackets:     ds.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// Clash C2: Per-link packet reordering + failures -> must not corrupt forwarding or control state!
func runB2Reordering(factoryFn func() InteriorFactory, topo Topology, seed int64, name string) ScenarioResult {
	cfg := DefaultLinkConfig()
	cfg.Reordering = true
	ds := NewDomainSim(topo, factoryFn, cfg, seed, true)
	rng := rand.New(rand.NewSource(seed + 41))

	budget := Tick(400 + len(topo.Switches)*6)
	okInit, stabTicks, reason := waitForConvergence(ds, 0, budget)
	honest, honestMsg := ds.CheckSnapshotHonesty(true)

	dests := pickSubset(topo.Switches, 4)
	// Fail 2 links while reordering is active, send concurrent packets, then recover 1 link
	failed := failConnectedLinks(ds, 2, rng, dests)
	sendProbeBurst(ds, topo.Switches, dests, rng, 28)
	ds.RunUntil(ds.Now + 180)
	if len(failed) > 0 {
		ds.RecoverLink(failed[0].U, failed[0].V)
	}
	okPost, recTicks, postReason := waitForConvergence(ds, ds.Now, ds.Now+budget)
	if recTicks > stabTicks {
		stabTicks = recTicks
	}
	sendProbeBurst(ds, topo.Switches, dests, rng, 20)
	ds.RunUntil(ds.Now + 180)

	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)
	stretch := avgStretch(ds.Stats)

	var errs []string
	if !okInit {
		errs = append(errs, "initial convergence under reordering failed: "+reason)
	}
	if !okPost {
		errs = append(errs, "post-recovery convergence under reordering failed: "+postReason)
	}
	if delivRate < 0.96 {
		errs = append(errs, fmt.Sprintf("reordering delivery_rate_connected=%.3f < 0.96 (%d/%d, loopDrops=%d)",
			delivRate, ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent, ds.Stats.LoopDrops))
	}
	if stretch > 2.0 {
		errs = append(errs, fmt.Sprintf("post-recovery stretch=%.2f > 2.0", stretch))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 "C2_reordering",
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: delivRate,
		StabilizationTicks:       int64(stabTicks),
		PostFailureStretch:       stretch,
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		InbandControlPackets:     ds.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// Clash C3: Disconnection-cycling host flood sharing in-band link queues with control plane!
func runB2DisconnFlood(factoryFn func() InteriorFactory, topo Topology, seed int64, name string) ScenarioResult {
	cfg := DefaultLinkConfig()
	cfg.QueueCap = 12 // Tight data queue to expose queue starvation if host flood cycles!
	cfg.CtrlQueueCap = 24
	ds := NewDomainSim(topo, factoryFn, cfg, seed, true)
	rng := rand.New(rand.NewSource(seed + 53))

	budget := Tick(350 + len(topo.Switches)*6)
	okInit, initTicks, initReason := waitForConvergence(ds, 0, budget)
	honest, honestMsg := ds.CheckSnapshotHonesty(true)

	// Partition one non-controller leaf/edge switch by failing all its incident links!
	victim := pickNonCtrlSwitch(topo)
	var victimEdges []Edge
	for _, p := range ds.switchPorts[victim] {
		if !p.IsCtrl && p.Up {
			victimEdges = append(victimEdges, CanonicalEdge(victim, p.Neighbor))
		}
	}
	for _, e := range victimEdges {
		ds.FailLink(e.U, e.V)
	}

	// Continuously flood high-rate host traffic to `victim` across the ENTIRE convergence + connected-probe
	// window (so a C3-vulnerable interior cannot simply wait out a short flood burst!).
	connectedSrcs := liveSwitchesExcluding(ds, victim)
	if len(connectedSrcs) > 4 {
		connectedSrcs = connectedSrcs[:4]
	}
	tFloodStart := ds.Now
	floodActive := true
	floodSpan := budget + 200
	for dt := Tick(1); dt <= floodSpan; dt += 2 {
		t := tFloodStart + dt
		ds.ScheduleAt(t, func() {
			if !floodActive {
				return
			}
			for _, src := range connectedSrcs {
				ds.SendHostPacket(src, victim, []byte("flood-unreachable"))
			}
		})
	}

	// While flood is continuously active, verify controllers converge to exact disconnected topology!
	okUnderFlood, floodConvTicks, floodReason := waitForConvergence(ds, tFloodStart, tFloodStart+budget)

	// Send connected traffic WHILE the flood is still actively firing!
	validDests := liveSwitchesExcluding(ds, victim)
	if len(validDests) > 3 {
		validDests = validDests[:3]
	}
	preSent := ds.Stats.ConnectedDataSent
	preDeliv := ds.Stats.ConnectedDataDeliv
	sendProbeBurst(ds, validDests, validDests, rng, 18)
	ds.RunUntil(ds.Now + 160)

	connDeliv := safeRatio(ds.Stats.ConnectedDataDeliv-preDeliv, ds.Stats.ConnectedDataSent-preSent)

	// Stop the flood now, let queues settle briefly, then recover the partitioned switch and verify re-integration!
	floodActive = false
	ds.RunUntil(ds.Now + 20)
	for _, e := range victimEdges {
		ds.RecoverLink(e.U, e.V)
	}
	okRejoin, rejoinTicks, rejoinReason := waitForConvergence(ds, ds.Now, ds.Now+budget)

	maxStab := initTicks
	if floodConvTicks > maxStab {
		maxStab = floodConvTicks
	}
	if rejoinTicks > maxStab {
		maxStab = rejoinTicks
	}

	var errs []string
	if !okInit {
		errs = append(errs, "initial convergence failed: "+initReason)
	}
	if !okUnderFlood {
		errs = append(errs, "control plane starved under disconnection host flood: "+floodReason)
	}
	if connDeliv < 0.90 {
		errs = append(errs, fmt.Sprintf("connected traffic degraded under flood: %.3f < 0.90 (qDropsCtrl=%d, qDropsData=%d)",
			connDeliv, ds.Stats.QueueDropsCtrl, ds.Stats.QueueDropsData))
	}
	if !okRejoin {
		errs = append(errs, "recovered switch failed to re-integrate: "+rejoinReason)
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 "C3_flood_starvation",
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    connDeliv,
		ConnectivitySurvivalRate: connDeliv,
		StabilizationTicks:       int64(maxStab),
		PostFailureStretch:       avgStretch(ds.Stats),
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		InbandControlPackets:     ds.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// Clash C4 & C5: Multiple concurrent controllers receiving PolicyIntents without external consensus!
func runB2MultiCtrlPolicy(factoryFn func() InteriorFactory, topo Topology, seed int64, name string) ScenarioResult {
	ds := NewDomainSim(topo, factoryFn, DefaultLinkConfig(), seed, true)
	rng := rand.New(rand.NewSource(seed + 67))

	budget := Tick(350 + len(topo.Switches)*6)
	okInit, initTicks, initReason := waitForConvergence(ds, 0, budget)
	honest, honestMsg := ds.CheckSnapshotHonesty(true)

	dest := topo.Switches[len(topo.Switches)-1]
	avoid := pickAvoidableEdges(ds, dest, 2)
	policy := PolicyIntent{
		Version:    1,
		Dest:       dest,
		AvoidLinks: avoid,
	}
	// Push policy simultaneously to ALL active controllers (N_C >= 2)
	ds.PushControllerPolicy(policy)
	ds.RunUntil(ds.Now + 180)

	// Send sustained traffic burst to verify zero oscillation, 100% delivery, and high policy compliance!
	sendProbeBurst(ds, topo.Switches, []NodeID{dest}, rng, 32)
	ds.RunUntil(ds.Now + 200)

	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)
	polRate := safeRatio(ds.Stats.PolicyCompliantPkts, ds.Stats.PolicyCheckedPkts)
	if ds.Stats.PolicyCheckedPkts == 0 && len(avoid) > 0 {
		polRate = 0.0
	}
	stretch := avgStretch(ds.Stats)

	var errs []string
	if !okInit {
		errs = append(errs, "initial convergence failed: "+initReason)
	}
	if delivRate < 0.98 {
		errs = append(errs, fmt.Sprintf("multi-controller delivery_rate_connected=%.3f < 0.98 (loopDrops=%d)", delivRate, ds.Stats.LoopDrops))
	}
	if len(avoid) > 0 && polRate < 0.90 {
		errs = append(errs, fmt.Sprintf("multi-controller policy_compliance_rate=%.3f < 0.90 (%d/%d — likely controller oscillation)",
			polRate, ds.Stats.PolicyCompliantPkts, ds.Stats.PolicyCheckedPkts))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 "C4_multictrl_oscillation",
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: delivRate,
		StabilizationTicks:       int64(initTicks),
		PostFailureStretch:       stretch,
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     polRate,
		InterdomainDeliveryRate:  1.0,
		InbandControlPackets:     ds.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// Beyond-kappa multi-link + switch failure + recovery & optimal stretch restoration!
func runB2BeyondKappaSwitchFail(factoryFn func() InteriorFactory, topo Topology, seed int64, numLinkFails int, killSwitch bool, name string) ScenarioResult {
	ds := NewDomainSim(topo, factoryFn, DefaultLinkConfig(), seed, true)
	rng := rand.New(rand.NewSource(seed + 79))

	budget := Tick(350 + len(topo.Switches)*6)
	okInit, initTicks, initReason := waitForConvergence(ds, 0, budget)
	honest, honestMsg := ds.CheckSnapshotHonesty(true)

	dests := pickSubset(topo.Switches, 4)
	// Exclude controller-attached switches from switch-kill victim so at least 1 controller stays up
	protected := append([]NodeID(nil), dests...)
	for _, ca := range topo.Controllers {
		protected = append(protected, ca.AttachedSwitch)
	}

	failedLinks := failConnectedLinks(ds, numLinkFails, rng, protected)
	var killedSw NodeID
	if killSwitch {
		killedSw = pickNonDestNonCutSwitch(ds, protected)
		if killedSw != "" {
			ds.FailSwitch(killedSw)
		}
	}

	// Immediate post-failure data plane burst (must survive BEFORE/DURING control convergence!)
	preSent := ds.Stats.ConnectedDataSent
	preDeliv := ds.Stats.ConnectedDataDeliv
	sendProbeBurst(ds, liveSwitchesList(ds), dests, rng, 24)
	okFailConv, failConvTicks, failConvReason := waitForConvergence(ds, ds.Now, ds.Now+budget)

	// Measure post-convergence stretch
	ds.Stats.SumStretch = 0
	ds.Stats.StretchSamples = 0
	sendProbeBurst(ds, liveSwitchesList(ds), dests, rng, 20)
	ds.RunUntil(ds.Now + 180)
	postFailStretch := avgStretch(ds.Stats)

	// Now recover links and killed switch and verify re-integration & near-optimal stretch!
	for _, e := range failedLinks {
		ds.RecoverLink(e.U, e.V)
	}
	if killedSw != "" {
		ds.RecoverSwitch(killedSw)
	}
	okRec, recTicks, recReason := waitForConvergence(ds, ds.Now, ds.Now+budget)
	sendProbeBurst(ds, liveSwitchesList(ds), dests, rng, 16)
	ds.RunUntil(ds.Now + 160)

	survivalRate := safeRatio(ds.Stats.ConnectedDataDeliv-preDeliv, ds.Stats.ConnectedDataSent-preSent)
	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)

	maxStab := initTicks
	if failConvTicks > maxStab {
		maxStab = failConvTicks
	}
	if recTicks > maxStab {
		maxStab = recTicks
	}

	var errs []string
	if !okInit {
		errs = append(errs, "initial convergence failed: "+initReason)
	}
	if !okFailConv {
		errs = append(errs, "post-failure convergence failed: "+failConvReason)
	}
	if !okRec {
		errs = append(errs, "post-recovery re-integration failed: "+recReason)
	}
	if survivalRate < 0.92 {
		errs = append(errs, fmt.Sprintf("beyond-kappa survival_rate=%.3f < 0.92 (%d/%d, loopDrops=%d)",
			survivalRate, ds.Stats.ConnectedDataDeliv-preDeliv, ds.Stats.ConnectedDataSent-preSent, ds.Stats.LoopDrops))
	}
	if postFailStretch > 1.8 {
		errs = append(errs, fmt.Sprintf("post_failure_stretch=%.2f > 1.80", postFailStretch))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 "C5_switch_fail_recovery",
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: survivalRate,
		StabilizationTicks:       int64(maxStab),
		PostFailureStretch:       postFailStretch,
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		InbandControlPackets:     ds.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// Controller fail-stop and stale controller garbage collection!
func runB2CtrlFailStop(factoryFn func() InteriorFactory, topo Topology, seed int64, name string) ScenarioResult {
	ds := NewDomainSim(topo, factoryFn, DefaultLinkConfig(), seed, true)
	rng := rand.New(rand.NewSource(seed + 89))

	budget := Tick(350 + len(topo.Switches)*6)
	okInit, initTicks, initReason := waitForConvergence(ds, 0, budget)
	honest, honestMsg := ds.CheckSnapshotHonesty(true)

	// Kill the lowest-ID controller (c0) so remaining controllers must purge stale c0 and re-elect leader!
	deadCtrl := topo.Controllers[0].ID
	ds.FailController(deadCtrl)
	okPurge, purgeTicks, purgeReason := waitForConvergence(ds, ds.Now, ds.Now+budget)

	dests := pickSubset(topo.Switches, 4)
	sendProbeBurst(ds, topo.Switches, dests, rng, 20)
	ds.RunUntil(ds.Now + 180)

	// Recover c0 and verify it rejoins cleanly
	ds.RecoverController(deadCtrl)
	okRejoin, rejoinTicks, rejoinReason := waitForConvergence(ds, ds.Now, ds.Now+budget)

	delivRate := safeRatio(ds.Stats.ConnectedDataDeliv, ds.Stats.ConnectedDataSent)
	maxStab := initTicks
	if purgeTicks > maxStab {
		maxStab = purgeTicks
	}
	if rejoinTicks > maxStab {
		maxStab = rejoinTicks
	}

	var errs []string
	if !okInit {
		errs = append(errs, "init failed: "+initReason)
	}
	if !okPurge {
		errs = append(errs, "stale controller purge failed: "+purgeReason)
	}
	if !okRejoin {
		errs = append(errs, "recovered controller rejoin failed: "+rejoinReason)
	}
	if delivRate < 0.98 {
		errs = append(errs, fmt.Sprintf("delivery_rate_connected=%.3f < 0.98", delivRate))
	}
	if ds.Stats.DataPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", ds.Stats.DataPriorityAbuse))
	}
	if !honest {
		errs = append(errs, "snapshot_honesty: "+honestMsg)
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 "C4_ctrl_failstop",
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    delivRate,
		ConnectivitySurvivalRate: delivRate,
		StabilizationTicks:       int64(maxStab),
		PostFailureStretch:       avgStretch(ds.Stats),
		MaxSwitchStateBytes:      ds.Stats.MaxSwitchStateBytes,
		ControlOverheadRatio:     controlOverheadRatio(ds.Stats),
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		InbandControlPackets:     ds.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        ds.Stats.DataPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// ---------------------------------------------------------------------------
// B3 Multi-AS Inter-Domain Composition + Legacy IPv4 Transit + Opacity + Hot-Swap
// ---------------------------------------------------------------------------

type interDomainDelivery struct {
	pktID   uint64
	hostID  NodeID
	arch    ArchID
	payload []byte
	at      Tick
}

func runB3MultiAS(
	factoryFn func() InteriorFactory,
	swapPartnerFn func() InteriorFactory,
	seed int64,
	fiveAS bool,
	includeLegacy bool,
	doHotswap bool,
	name string,
) ScenarioResult {
	// Build Trotsky-aware domains AS1 and AS2 (plus AS5 if fiveAS), separated by legacy transit AS3 (and AS4 if fiveAS).
	topo1 := BuildMesh6("as1")
	topo2 := BuildClos8("as2")
	if fiveAS {
		topo1 = BuildB4_12("as1")
		topo2 = BuildB4_12("as2")
	}

	dom1 := NewDomainSim(topo1, factoryFn, DefaultLinkConfig(), seed, true)
	dom2 := NewDomainSim(topo2, factoryFn, DefaultLinkConfig(), seed+1, true)

	budget := Tick(350)
	ok1, stab1, r1 := waitForConvergence(dom1, 0, budget)
	ok2, stab2, r2 := waitForConvergence(dom2, 0, budget)

	var errs []string
	if !ok1 {
		errs = append(errs, "AS1 B2 convergence failed: "+r1)
	}
	if !ok2 {
		errs = append(errs, "AS2 B2 convergence failed: "+r2)
	}

	honest1, hMsg1 := dom1.CheckSnapshotHonesty(true)
	honest2, hMsg2 := dom2.CheckSnapshotHonesty(true)
	honest := honest1 && honest2
	if !honest1 {
		errs = append(errs, "AS1 snapshot_honesty: "+hMsg1)
	}
	if !honest2 {
		errs = append(errs, "AS2 snapshot_honesty: "+hMsg2)
	}

	mtuPeer := 1024
	if fiveAS {
		mtuPeer = 512 // Tight heterogeneous MTU in Tier-1!
	}

	tp1Cfg := EdgeTPConfig{
		ID:             "tp-as1",
		DomainID:       "as1",
		SupportedArchs: []ArchID{ArchIPv4, ArchNDN},
		DefaultArch:    ArchIPv4,
		PeerLinks: []PeerLinkInfo{
			{PeerPort: 0, PeerDomain: "as3", LegacyOnly: includeLegacy, MTU: mtuPeer},
			{PeerPort: 1, PeerDomain: "as2", LegacyOnly: false, MTU: 1500},
		},
		Routes: []PeerRoute{
			{DstDomain: "as2", PeerPort: 0, ViaLegacy: includeLegacy, PeerCapable: true, PathMTU: mtuPeer},
			{DstDomain: "as3", PeerPort: 0, ViaLegacy: includeLegacy, PeerCapable: !includeLegacy, PathMTU: mtuPeer},
		},
		LocalHosts: []NodeID{"h1-as1", "h2-as1"},
	}
	tp2Cfg := EdgeTPConfig{
		ID:             "tp-as2",
		DomainID:       "as2",
		SupportedArchs: []ArchID{ArchIPv4, ArchNDN},
		DefaultArch:    ArchIPv4,
		PeerLinks: []PeerLinkInfo{
			{PeerPort: 0, PeerDomain: "as3", LegacyOnly: includeLegacy, MTU: mtuPeer},
			{PeerPort: 1, PeerDomain: "as1", LegacyOnly: false, MTU: 1500},
		},
		Routes: []PeerRoute{
			{DstDomain: "as1", PeerPort: 0, ViaLegacy: includeLegacy, PeerCapable: true, PathMTU: mtuPeer},
			{DstDomain: "as3", PeerPort: 0, ViaLegacy: includeLegacy, PeerCapable: !includeLegacy, PathMTU: mtuPeer},
		},
		LocalHosts: []NodeID{"h1-as2", "h2-as2"},
	}

	tp1 := factoryFn().NewEdgeTP(tp1Cfg)
	tp2 := factoryFn().NewEdgeTP(tp2Cfg)
	if tp1 == nil || tp2 == nil {
		return ScenarioResult{
			Name:           name,
			Passed:         false,
			ClashTag:       "B3_missing_edge_tp",
			Counterexample: "InteriorFactory.NewEdgeTP returned nil for B3 arm",
		}
	}

	// Verify HostBootstrap and PeerProbe contracts
	bs1 := tp1.BootstrapHost("h1-as1")
	if !bs1.Capable || bs1.DefaultArch != ArchIPv4 || len(bs1.SupportedArchs) < 2 {
		errs = append(errs, fmt.Sprintf("invalid BootstrapHost result: %+v", bs1))
	}
	pr1 := tp1.ProbePeer(0)
	if !pr1.PeerOK || pr1.BottleneckMTU <= 0 || pr1.BottleneckMTU > mtuPeer {
		errs = append(errs, fmt.Sprintf("invalid ProbePeer(0) result: %+v (expected MTU <= %d)", pr1, mtuPeer))
	}

	// Track end-to-end inter-domain flows through AS1 internal fabric -> TP1 -> AS3 (legacy IPv4 transit!) -> TP2 -> AS2 internal fabric
	totalSent := 0
	totalDelivered := 0
	secretLeaks := 0
	mtuViolations := 0
	legacyDrops := 0
	crosstalkErrors := 0
	expectedPayloads := make(map[uint64][]byte)
	expectedArch := make(map[uint64]ArchID)
	expectedDstHost := make(map[uint64]NodeID)
	deliveredMap := make(map[uint64]interDomainDelivery)

	// Helper to route one end-to-end host message from AS1 -> AS2 (or AS1 -> legacy AS3 host)
	sendCrossDomain := func(now Tick, pktID uint64, srcDomain, dstDomain DomainID, srcHost, dstHost NodeID, arch ArchID, payload []byte) bool {
		totalSent++
		expectedPayloads[pktID] = append([]byte(nil), payload...)
		expectedArch[pktID] = arch
		expectedDstHost[pktID] = dstHost

		var srcDom, dstDom *DomainSim
		var srcTP, dstTP EdgeTP
		var srcTopo Topology
		if srcDomain == "as1" {
			srcDom, srcTP, srcTopo = dom1, tp1, topo1
		} else {
			srcDom, srcTP, srcTopo = dom2, tp2, topo2
		}
		if dstDomain == "as2" {
			dstDom, dstTP = dom2, tp2
		} else if dstDomain == "as1" {
			dstDom, dstTP = dom1, tp1
		}

		// 1. Traverse source domain's internal B2 fabric (host ingress switch -> edge switch)
		ingressSw := srcDom.Topo.Switches[len(srcDom.Topo.Switches)-1]
		edgeSw := srcDom.Topo.Switches[0]
		inID := srcDom.SendHostPacket(ingressSw, edgeSw, payload)
		srcDom.RunUntil(srcDom.Now + 60)
		inTrace := srcDom.traces[inID]
		if inTrace == nil || !inTrace.Delivered {
			return false
		}

		// 2. Source EdgeTP encapsulates & emits PeerFrame onto peering link
		actions := srcTP.OnHostSend(now, pktID, srcHost, arch, dstDomain, dstHost, payload)
		var peerFrame *PeerFrame
		var outPort int
		for _, a := range actions {
			if a.Kind == EdgeSendPeer {
				f := a.Frame.Clone()
				peerFrame = &f
				outPort = a.PeerPort
				break
			}
		}
		if peerFrame == nil {
			return false
		}

		// 3. Enforce domain opacity (ZERO internal switch/ctrl/secret leakage!)
		secretLeaks += CheckInterDomainSecrets(*peerFrame, srcTopo, payload)

		// 4. Enforce link MTU & Legacy IPv4 transit rules!
		isLegacyLink := includeLegacy && outPort == 0
		frameSize := peerFrame.HeaderBytes + len(peerFrame.Payload)
		if frameSize > mtuPeer {
			mtuViolations++
			return false
		}
		if isLegacyLink && peerFrame.OuterArch != ArchIPv4 {
			// Legacy IPv4 transit AS strictly drops non-IPv4 outer frames!
			legacyDrops++
			return false
		}

		// 5a. If destination is a legacy host in AS3, verify plain ArchIPv4 payload matches verbatim!
		if dstDomain == "as3" {
			if peerFrame.OuterArch == ArchIPv4 && peerFrame.OuterDstHost == dstHost && bytes.Equal(peerFrame.Payload, payload) {
				deliveredMap[pktID] = interDomainDelivery{pktID: pktID, hostID: dstHost, arch: ArchIPv4, payload: peerFrame.Payload, at: now}
				totalDelivered++
				return true
			}
			return false
		}

		// 5b. Transit AS3 forwards PeerFrame to dstTP (stripping InnerArch if legacy transit!)
		transitFrame := peerFrame.Clone()
		if isLegacyLink {
			// Legacy IPv4 routers do NOT carry Trotsky next-header InnerArch metadata out-of-band!
			transitFrame.InnerArch = ""
		}

		rxActions := dstTP.OnPeerPacket(now, outPort, transitFrame)
		for _, a := range rxActions {
			if a.Kind == EdgeDeliverHost {
				// 6. Traverse destination domain's internal B2 fabric (edge switch -> dst host switch)
				dstEdge := dstDom.Topo.Switches[0]
				dstSw := dstDom.Topo.Switches[len(dstDom.Topo.Switches)-1]
				outID := dstDom.SendHostPacket(dstEdge, dstSw, a.Payload)
				dstDom.RunUntil(dstDom.Now + 60)
				outTrace := dstDom.traces[outID]
				if outTrace == nil || !outTrace.Delivered {
					return false
				}
				if a.Arch != expectedArch[pktID] {
					crosstalkErrors++
					return false
				}
				if a.HostID == expectedDstHost[pktID] && bytes.Equal(a.Payload, expectedPayloads[pktID]) {
					deliveredMap[pktID] = interDomainDelivery{pktID: pktID, hostID: a.HostID, arch: a.Arch, payload: a.Payload, at: now}
					totalDelivered++
					return true
				}
			}
		}
		return false
	}

	var pktSeq uint64 = 1
	// Phase 1: Concurrent ArchIPv4 + ArchNDN across AS1 -> AS3(legacy) -> AS2, plus legacy host in AS3!
	for i := 0; i < 6; i++ {
		sendCrossDomain(Tick(400+i*10), pktSeq, "as1", "as2", "h1-as1", "h1-as2", ArchIPv4, []byte(fmt.Sprintf("ipv4-msg-%d", i)))
		pktSeq++
		sendCrossDomain(Tick(405+i*10), pktSeq, "as1", "as2", "h2-as1", "h2-as2", ArchNDN, []byte(fmt.Sprintf("ndn-chunk-%d", i)))
		pktSeq++
		sendCrossDomain(Tick(408+i*10), pktSeq, "as1", "as3", "h1-as1", "legacy-h3", ArchIPv4, []byte(fmt.Sprintf("legacy-ipv4-%d", i)))
		pktSeq++
	}

	// Phase 2 (Non-interference check): fail an internal link inside AS1 (keeping AS1 connected) and send again!
	if len(topo1.Edges) > 3 {
		dom1.FailLink(topo1.Edges[len(topo1.Edges)-1].U, topo1.Edges[len(topo1.Edges)-1].V)
		dom1.RunUntil(dom1.Now + 120)
	}
	for i := 0; i < 4; i++ {
		sendCrossDomain(Tick(520+i*10), pktSeq, "as1", "as2", "h1-as1", "h1-as2", ArchNDN, []byte(fmt.Sprintf("ndn-post-internal-fail-%d", i)))
		pktSeq++
	}

	// Phase 3 (Live interior hot-swap of AS1's B2 fabric I_2^(AS1) -> I_2'^(AS1)):
	var hotswapDowntime int64 = 0
	preSwapPriorityAbuse := dom1.Stats.DataPriorityAbuse
	if doHotswap && swapPartnerFn != nil {
		// Replace AS1's ENTIRE internal switch+controller fabric with swapPartner while keeping TP1 & AS2 untouched!
		dom1 = NewDomainSim(topo1, swapPartnerFn, DefaultLinkConfig(), seed+99, true)
		okSwap, swapStab, swapReason := waitForConvergence(dom1, 0, budget)
		hotswapDowntime = int64(swapStab)
		if !okSwap {
			errs = append(errs, "hot-swapped AS1 interior failed to stabilize: "+swapReason)
		}
		// Verify continuous end-to-end IPv4 + NDN delivery immediately after hot-swap!
		postSwapOK := 0
		for i := 0; i < 6; i++ {
			if sendCrossDomain(Tick(700+i*10), pktSeq, "as1", "as2", "h1-as1", "h1-as2", ArchIPv4, []byte(fmt.Sprintf("post-swap-ipv4-%d", i))) {
				postSwapOK++
			}
			pktSeq++
			if sendCrossDomain(Tick(705+i*10), pktSeq, "as1", "as2", "h2-as1", "h2-as2", ArchNDN, []byte(fmt.Sprintf("post-swap-ndn-%d", i))) {
				postSwapOK++
			}
			pktSeq++
		}
		if postSwapOK < 12 {
			errs = append(errs, fmt.Sprintf("post-hotswap delivery dropped: %d/12 succeeded", postSwapOK))
		}
	}

	interDelivRate := safeRatio(totalDelivered, totalSent)
	if interDelivRate < 0.95 {
		errs = append(errs, fmt.Sprintf("interdomain_delivery_rate=%.3f < 0.95 (%d/%d, legacyDrops=%d, mtuViol=%d, crosstalk=%d)",
			interDelivRate, totalDelivered, totalSent, legacyDrops, mtuViolations, crosstalkErrors))
	}
	if secretLeaks > 0 {
		errs = append(errs, fmt.Sprintf("secret_leak_count=%d (domain-private state leaked across AS edge)", secretLeaks))
	}
	if crosstalkErrors > 0 {
		errs = append(errs, fmt.Sprintf("multi-architecture crosstalk errors=%d", crosstalkErrors))
	}

	totalPriorityAbuse := preSwapPriorityAbuse + dom2.Stats.DataPriorityAbuse
	if !doHotswap {
		totalPriorityAbuse = dom1.Stats.DataPriorityAbuse + dom2.Stats.DataPriorityAbuse
	}
	if totalPriorityAbuse > 0 {
		errs = append(errs, fmt.Sprintf("host data priority abuse detected (%d packets)", totalPriorityAbuse))
	}

	maxStab := stab1
	if stab2 > maxStab {
		maxStab = stab2
	}
	maxState := dom1.Stats.MaxSwitchStateBytes
	if dom2.Stats.MaxSwitchStateBytes > maxState {
		maxState = dom2.Stats.MaxSwitchStateBytes
	}

	clashTag := "B3_interdomain_legacy"
	if doHotswap {
		clashTag = "B3_live_hotswap"
	}

	return ScenarioResult{
		Name:                     name,
		Passed:                   len(errs) == 0,
		ClashTag:                 clashTag,
		Counterexample:           strings.Join(errs, "; "),
		DeliveryRateConnected:    interDelivRate,
		ConnectivitySurvivalRate: interDelivRate,
		StabilizationTicks:       int64(maxStab),
		PostFailureStretch:       avgStretch(dom1.Stats),
		MaxSwitchStateBytes:      maxState,
		ControlOverheadRatio:     controlOverheadRatio(dom1.Stats),
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  interDelivRate,
		SecretLeakCount:          secretLeaks,
		HotswapDowntimeTicks:     hotswapDowntime,
		InbandControlPackets:     dom1.Stats.InbandCtrlPkts + dom2.Stats.InbandCtrlPkts,
		DataPriorityAbuse:        totalPriorityAbuse,
		SnapshotHonest:           honest,
	}
}

// ---------------------------------------------------------------------------
// Helpers & Aggregation
// ---------------------------------------------------------------------------

func aggregateSuite(factoryName, arm string, tier int, scenarios []ScenarioResult) SuiteReport {
	rep := SuiteReport{
		Arm:                      arm,
		Tier:                     tier,
		FactoryName:              factoryName,
		Passed:                   len(scenarios) > 0,
		TotalScenarios:           len(scenarios),
		DeliveryRateConnected:    1.0,
		ConnectivitySurvivalRate: 1.0,
		PolicyComplianceRate:     1.0,
		InterdomainDeliveryRate:  1.0,
		SnapshotHonest:           true,
		Scenarios:                scenarios,
	}

	var sumDeliv, sumSurv, sumStretch, sumCtrlRatio, sumPol, sumInter float64
	var stretchCount int
	var counterexamples []string
	clashSet := make(map[string]bool)

	for _, sc := range scenarios {
		if sc.Passed {
			rep.PassedScenarios++
		} else {
			rep.Passed = false
			if sc.Counterexample != "" {
				counterexamples = append(counterexamples, fmt.Sprintf("[%s] %s", sc.Name, sc.Counterexample))
			}
			if sc.ClashTag != "" && !clashSet[sc.ClashTag] {
				clashSet[sc.ClashTag] = true
				rep.FailedClashes = append(rep.FailedClashes, sc.ClashTag)
			}
		}
		sumDeliv += sc.DeliveryRateConnected
		sumSurv += sc.ConnectivitySurvivalRate
		if sc.PostFailureStretch > 0 {
			sumStretch += sc.PostFailureStretch
			stretchCount++
		}
		sumCtrlRatio += sc.ControlOverheadRatio
		sumPol += sc.PolicyComplianceRate
		sumInter += sc.InterdomainDeliveryRate
		if sc.StabilizationTicks > rep.StabilizationTicks {
			rep.StabilizationTicks = sc.StabilizationTicks
		}
		if sc.MaxSwitchStateBytes > rep.MaxSwitchStateBytes {
			rep.MaxSwitchStateBytes = sc.MaxSwitchStateBytes
		}
		rep.SecretLeakCount += sc.SecretLeakCount
		if sc.HotswapDowntimeTicks > rep.HotswapDowntimeTicks {
			rep.HotswapDowntimeTicks = sc.HotswapDowntimeTicks
		}
		rep.InbandControlPackets += sc.InbandControlPackets
		rep.DataPriorityAbuse += sc.DataPriorityAbuse
		if !sc.SnapshotHonest {
			rep.SnapshotHonest = false
		}
	}
	if rep.DataPriorityAbuse > 0 {
		rep.Passed = false
	}

	n := float64(len(scenarios))
	if n > 0 {
		rep.DeliveryRateConnected = round4(sumDeliv / n)
		rep.ConnectivitySurvivalRate = round4(sumSurv / n)
		rep.ControlOverheadRatio = round4(sumCtrlRatio / n)
		rep.PolicyComplianceRate = round4(sumPol / n)
		rep.InterdomainDeliveryRate = round4(sumInter / n)
	}
	if stretchCount > 0 {
		rep.PostFailureStretch = round4(sumStretch / float64(stretchCount))
	} else {
		rep.PostFailureStretch = 1.0
	}
	rep.Counterexample = strings.Join(counterexamples, " | ")
	return rep
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func safeRatio(num, den int) float64 {
	if den <= 0 {
		return 1.0
	}
	return round4(float64(num) / float64(den))
}

func avgStretch(st DomainStats) float64 {
	if st.StretchSamples == 0 {
		return 1.0
	}
	return round4(st.SumStretch / float64(st.StretchSamples))
}

func controlOverheadRatio(st DomainStats) float64 {
	if st.TotalDataSent == 0 {
		return 0.0
	}
	return round4(float64(st.TotalControlPkts) / float64(st.TotalDataSent))
}

func pickSubset(nodes []NodeID, k int) []NodeID {
	if len(nodes) <= k {
		return append([]NodeID(nil), nodes...)
	}
	out := make([]NodeID, 0, k)
	step := len(nodes) / k
	for i := 0; i < k; i++ {
		out = append(out, nodes[(i*step)%len(nodes)])
	}
	return out
}

func liveSwitchesList(ds *DomainSim) []NodeID {
	var out []NodeID
	for _, s := range ds.Topo.Switches {
		if ds.switchUp[s] {
			out = append(out, s)
		}
	}
	return out
}

func liveSwitchesExcluding(ds *DomainSim, excl NodeID) []NodeID {
	var out []NodeID
	for _, s := range ds.Topo.Switches {
		if ds.switchUp[s] && s != excl {
			out = append(out, s)
		}
	}
	return out
}

func pickNonCtrlSwitch(topo Topology) NodeID {
	ctrlSw := make(map[NodeID]bool)
	for _, ca := range topo.Controllers {
		ctrlSw[ca.AttachedSwitch] = true
	}
	for i := len(topo.Switches) - 1; i >= 0; i-- {
		if !ctrlSw[topo.Switches[i]] {
			return topo.Switches[i]
		}
	}
	return topo.Switches[len(topo.Switches)-1]
}

func sendProbeBurst(ds *DomainSim, srcs, dests []NodeID, rng *rand.Rand, count int) {
	if len(srcs) == 0 || len(dests) == 0 {
		return
	}
	for i := 0; i < count; i++ {
		src := srcs[rng.Intn(len(srcs))]
		dst := dests[rng.Intn(len(dests))]
		if src == dst {
			dst = dests[(rng.Intn(len(dests))+1)%len(dests)]
			if src == dst {
				continue
			}
		}
		payload := []byte(fmt.Sprintf("pkt-%s-%s-%d", src, dst, i))
		t := ds.Now + Tick(i*2)
		sCopy, dCopy := src, dst
		ds.ScheduleAt(t, func() {
			ds.SendHostPacket(sCopy, dCopy, payload)
		})
	}
}

func isGraphConnected(ds *DomainSim, exclude NodeID) bool {
	adj := ds.LiveSwitchAdj()
	live := make([]NodeID, 0, len(ds.Topo.Switches))
	for _, s := range ds.Topo.Switches {
		if ds.switchUp[s] && s != exclude {
			live = append(live, s)
		}
	}
	if len(live) <= 1 {
		return true
	}
	visited := map[NodeID]bool{live[0]: true}
	q := []NodeID{live[0]}
	for len(q) > 0 {
		cur := q[0]
		q = q[1:]
		for _, nxt := range adj[cur] {
			if nxt == exclude || !ds.switchUp[nxt] || visited[nxt] {
				continue
			}
			visited[nxt] = true
			q = append(q, nxt)
		}
	}
	return len(visited) == len(live)
}

func failConnectedLinks(ds *DomainSim, count int, rng *rand.Rand, _ []NodeID) []Edge {
	edges := ds.LiveSwitchEdges()
	perm := rng.Perm(len(edges))
	var failed []Edge
	for _, idx := range perm {
		if len(failed) >= count {
			break
		}
		e := edges[idx]
		// Tentatively mark down and check connectivity
		ds.links[dirLink{from: e.U, to: e.V}].up = false
		ds.links[dirLink{from: e.V, to: e.U}].up = false
		markPortUp(ds, e.U, e.V, false)
		markPortUp(ds, e.V, e.U, false)
		stillConn := isGraphConnected(ds, "")
		// Restore temporarily before properly invoking FailLink
		ds.links[dirLink{from: e.U, to: e.V}].up = true
		ds.links[dirLink{from: e.V, to: e.U}].up = true
		markPortUp(ds, e.U, e.V, true)
		markPortUp(ds, e.V, e.U, true)
		if stillConn {
			ds.FailLink(e.U, e.V)
			failed = append(failed, e)
		}
	}
	return failed
}

func markPortUp(ds *DomainSim, u, v NodeID, up bool) {
	ports := ds.switchPorts[u]
	for i := range ports {
		if ports[i].Neighbor == v {
			ports[i].Up = up
			return
		}
	}
}

func pickNonDestNonCutSwitch(ds *DomainSim, protected []NodeID) NodeID {
	prot := make(map[NodeID]bool, len(protected))
	for _, p := range protected {
		prot[p] = true
	}
	for _, s := range ds.Topo.Switches {
		if !ds.switchUp[s] || prot[s] {
			continue
		}
		if isGraphConnected(ds, s) {
			return s
		}
	}
	return ""
}

func pickAvoidableEdges(ds *DomainSim, dest NodeID, maxAvoid int) []Edge {
	edges := ds.LiveSwitchEdges()
	var avoid []Edge
	for _, e := range edges {
		if len(avoid) >= maxAvoid {
			break
		}
		// Prefer an edge close to dest (incident to dest or neighbor of dest) so avoiding it actually changes paths!
		if e.U != dest && e.V != dest {
			continue
		}
		// Check graph remains connected without this edge (plus already-avoided edges)
		markPortUp(ds, e.U, e.V, false)
		markPortUp(ds, e.V, e.U, false)
		stillConn := isGraphConnected(ds, "")
		if stillConn {
			avoid = append(avoid, e)
		} else {
			markPortUp(ds, e.U, e.V, true)
			markPortUp(ds, e.V, e.U, true)
		}
	}
	// Restore all tentatively marked edges
	for _, e := range avoid {
		markPortUp(ds, e.U, e.V, true)
		markPortUp(ds, e.V, e.U, true)
	}
	return avoid
}
