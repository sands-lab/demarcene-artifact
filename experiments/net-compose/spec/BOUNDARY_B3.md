# Exterior Boundary Contract: Multi-Domain Extensible Edge Composition (`B3`)

```text
boundary ExtensibleInterDomain[Domain dom, EdgeTP tp, Switch s, Ctrl c, Host h, Arch a, PeerLink p] {
  compose SelfStabilizingDomain[dom] for each capable domain dom

  port BootstrapHost(tp, h) -> info
  port ProbePeer(tp, p) -> probe
  port OnHostSend(tp, pkt_id, h, a, dst_dom, dst_h, payload) -> actions
  port OnPeerPacket(tp, p, frame) -> actions
  state supported_archs[dom], default_arch, peer_mtu[p], peer_legacy_only[p]
  secret internal_switches[dom], internal_ctrls[dom], domain_secret[dom]

  assume autonomous_trust_domains(dom) and partial_deployment
  assume universal_default_arch(ArchIPv4) and legacy_ipv4_only_transit_domains
  assume heterogeneous_interdomain_mtu(p)
  assume independent_intradomain_interior_hotswap(dom)

  guarantee always (
    OnHostSend(tp1, id, h1, a, dom2, h2, payload) and a in supported_archs[dom1]
    and a in supported_archs[dom2] and frame_fits_mtu(p)
    => eventually_T_peer EdgeDeliverHost(tp2, h2, a, id, payload) without arch crosstalk
  )
  guarantee always (
    legacy_only_link(p) => emitted_frame.OuterArch == ArchIPv4 and legacy_hosts_receive_unmodified_ipv4
  )
  guarantee always (
    hotswap_domain_interior(dom, I_old, I_new)
    => preserves_interdomain_delivery_across_edges(dom)
  )
  guarantee always noninterference(secret[dom], emitted_peer_frames[dom])

  objective minimize (stabilization_ticks, post_failure_stretch, max_switch_state_bytes, hotswap_downtime_ticks, control_overhead_ratio)
}
```

## Notes
- Each capable domain runs an independent self-stabilizing intradomain interior (`SwitchNode` + `ControllerNode`) terminated at domain-edge `EdgeTP` processors.
- Inter-domain `PeerFrame`s crossing `LegacyOnly` links MUST set `OuterArch == ArchIPv4` and respect `PathMTU` (`HeaderBytes + len(Payload) <= PathMTU`). Legacy routers strip out-of-band `InnerArch` metadata, so non-IPv4 architectures traversing legacy transit must be encapsulated within `Payload`.
- Native `ArchIPv4` destined to legacy domains must preserve `Payload` verbatim.
- Never include domain-internal switch IDs, controller IDs, or `DomainSecret` tokens in any `PeerFrame`.
