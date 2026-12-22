# Exterior Boundary Contract: Single-Domain Survivable Forwarding (`B1`)

```text
boundary SurvivableDataPlane[Switch s, Link e, Dest d] {
  port Send(s, d, pkt), Deliver(d, pkt), OnLinkState(s, port, up), OnPolicyDAG(s, d, next_hops)
  state phys_up[e], switch_up[s], delivered[d]

  assume arbitrary_link_and_switch_fail(e, s) while phys_connected(src, d)
  assume async_bounded_fifo_links(e) and local_neighbor_detector(s)
  assume clean_initial_policy_dag(d) and bounded_switch_memory(s)
  assume in_band_only_no_shared_globals

  guarantee always (
    Send(s, d, pkt) and phys_connected(s, d) and !phys_dropped(pkt)
    => eventually_T_dp Deliver(d, pkt) with exact payload integrity
  )
  guarantee always (
    quiescent_after(t) and phys_connected_all(d)
    => eventually_T_stab loop_free_forwarding(d)
  )
  guarantee always (
    OnPolicyDAG(s, d, next_hops) and valid_target_dag(d)
    => !breaks_connectivity(d) and complies_with_policy_dag(d)
  )

  objective minimize (post_failure_stretch, max_switch_state_bytes, control_overhead_ratio)
}
```

## Notes
- Switches receive strictly local port information (`SwitchConfig.Ports`) and local link up/down notifications (`OnLinkState`).
- No controller is active in this boundary; survivability under multi-link and switch failures must hold purely in the forwarding plane.
- `SnapshotState()` and `RestoreState()` must faithfully serialize and restore internal switch state.
