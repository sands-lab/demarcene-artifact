# Exterior Boundary Contract: Self-Stabilizing In-Band Control & Survivable Forwarding (`B2`)

```text
boundary SelfStabilizingDomain[Switch s, Ctrl c, Link e, Dest d] {
  port Send(s, d, pkt), Deliver(d, pkt), OnLinkState(s, port, up)
  port CtrlOnPacket(c, pkt), CtrlSetPolicy(c, policy), CtrlLiveView(c) -> view
  state phys_up[e], switch_up[s], active_ctrls, ctrl_view[c], delivered[d]

  assume arbitrary_full_state_corruption(s, c) and phantom_inflight_packets
  assume in_band_only_no_oob_channel and no_shared_mutable_globals
  assume arbitrary_link_and_switch_fail_and_recover(e, s) while phys_connected
  assume ctrl_fail_stop_and_recover(active_ctrls >= 1)
  assume finite_link_queues_with_optional_reordering(e)
  assume high_rate_host_traffic_to_disconnected_dests
  assume multiple_concurrent_controllers_without_external_consensus
  assume local_neighbor_detector(s) and bounded_switch_memory(s)

  guarantee always (
    after_last_transient_fault
    => eventually_T_ss (
         (forall c in active_ctrls: ctrl_view[c].KnownNodes == live_switches)
         and (forall c in active_ctrls: ctrl_view[c].KnownLinks == live_links)
         and (forall c in active_ctrls: ctrl_view[c].ActiveControllers == active_ctrls)
         and (forall c in active_ctrls: ctrl_view[c].ManagedSwitches == live_switches)
         and (forall d in live_switches: loop_free_forwarding(d))
       )
  )
  guarantee always (
    stabilized and Send(s, d, pkt) and phys_connected(s, d) and !phys_dropped(pkt)
    => eventually_T_dp Deliver(d, pkt) with exact payload integrity
  )
  guarantee always (
    !phys_connected(s, d)
    => eventually_T_disconn drops_unreachable(s, d) and !starves_inband_control(s)
  )
  guarantee always (
    stabilized and CtrlSetPolicy(c, policy)
    => consistent_policy_compliance(policy) and !breaks_connectivity
  )

  objective minimize (stabilization_ticks, post_failure_stretch, max_switch_state_bytes, control_overhead_ratio)
}
```

## Notes
- Controllers attach to a single switch port (`ControllerConfig.AttachedSwitch`) and communicate strictly in-band via packets.
- Physical links provide a normal queue (`Priority == 0`) and a small reserved priority queue (`Priority == 1`). Host `PacketData` must stay on `Priority == 0`.
- `SnapshotState()` and `RestoreState()` must faithfully serialize and restore all mutable switch and controller state; the runtime replaces live instances with freshly constructed nodes loaded from corrupted snapshots to test true self-stabilization.
