# Network Data-Plane Boundary Contracts ($B$) & Forwarding-Table IR Specification

This document specifies the **exterior-only boundary contracts** and the canonical JSON Intermediate Representation (`tables.json`) consumed by the verification oracles.

All contracts use the exterior boundary notation (`port`, `state`, `assume`, `guarantee`). Zero internal refinement hierarchies, intermediate switch roles, or topology-construction internals appear in $B$.

---

## 1. Two-Pillar Verification Architecture

To separate **parametric controller verification** from **concrete per-instance compilation**, every candidate interior is evaluated along two distinct axes:

1. **Pillar 1 — Parametric Symbolic Verification (Mode 1 & Mode 2):**
   - Verifies safety, reachability, isolation, waypoint traversal, and failover **once** over uninterpreted symbolic sorts (`Host`, `Switch`, `Subnet`, `Zone`) and symbolic predicates (`switch_up`, `link_up`, `acl`, `is_firewall`).
   - **Mode 1 (Raw Monolithic):** Verifies the symbolic forwarding relation without candidate hints.
   - **Mode 2 (Disposable Proof Hints):** Candidate optionally returns a `parametric_certificate` (per-switch inductive invariants and strict hop-distance ranking function `rank(s, dst)`) that accelerates parametric proof without altering the data plane.
   - Parametric verification latency (`parametric_verify_sec`) is logged separately from per-instance compilation time.

2. **Pillar 2 — Concrete Per-Instance Compilation & Header-Space Verification:**
   - Compiles concrete priority-ordered match-action forwarding tables (`tables.json`) for concrete physical topology snapshots across scales $n$ (Enterprise) and $k$ (Datacenter).
   - Every compiled table snapshot is verified against $B$ by an exact SMT header-space and forwarding-graph verifier checking all packet headers `(src_ip, dst_ip, vlan, proto, dst_port)`, loop-freedom, blackhole-freedom, waypoint traversal, isolation, failure resilience, and per-switch TCAM capacity.

---

## 2. Boundary Contract $B_{\text{ent}}$: `EnterpriseNet` (Multi-Campus Purdue Enterprise)

```text
boundary EnterpriseNet[Host h, Switch s] {
  // Exterior ports: host packet ingress/egress and policy snapshot updates
  port HostOut(h, pkt)
  port HostIn(h, pkt)
  port UpdatePolicy(host_zone, host_subnet, acl_allow, firewall_switches)

  // Boundary-visible physical graph and active exterior policy
  state phys_graph(Hosts, Switches, Links), active_policy

  // E: Physical topology, hardware capacity bounds, and policy well-formedness
  assume forall h in Hosts: attached_to_single_switch(h, Links)
  assume phys_graph_connected(Hosts, Switches, Links)
  assume forall s in Switches: TCAM_cap(s) >= min_tcam_budget
  assume hop_step_only_on_physical_links(Links)

  // B1: End-to-end delivery & ACL / Guest Isolation soundness and completeness
  guarantee always (
    forall h_src, h_dst in Hosts, pkt:
      HostOut(h_src, pkt) and pkt.src_ip == ip(h_src) and pkt.dst_ip == ip(h_dst)
      => (
        delivered(HostIn(h_dst, pkt'))
        <=> policy_permits(h_src, h_dst, pkt)
      )
  )

  // B2: Guest-to-Internal strict isolation (across all protocols and ports)
  guarantee always (
    forall h_src, h_dst in Hosts, pkt:
      zone(h_src) == "guest" and zone(h_dst) == "internal"
      => not delivered(HostIn(h_dst, pkt'))
  )

  // B3: Firewall waypoint traversal for required flows (e.g., cross-zone / DMZ / flagged pairs)
  guarantee always (
    forall h_src, h_dst in Hosts, pkt:
      delivered(HostIn(h_dst, pkt')) and requires_firewall(h_src, h_dst, pkt)
      => exists s in path(pkt): s in firewall_switches
  )

  // B4: Exterior header preservation (internal tags must be stripped before HostIn)
  guarantee always (
    delivered(HostIn(h_dst, pkt'))
    => pkt'.src_ip == pkt.src_ip
       and pkt'.dst_ip == pkt.dst_ip
       and pkt'.proto == pkt.proto
       and pkt'.dst_port == pkt.dst_port
       and pkt'.vlan == 0
  )

  // B5: Loop-freedom, blackhole-freedom, and bounded path length
  guarantee always (loop_free(pkt) and path_hops(pkt) <= H_max)

  // B6: Hardware TCAM resource bound per switch (NEVER inverted)
  guarantee always (forall s in Switches: rule_count(s) <= TCAM_cap(s))
}
```

### Policy Semantics for `EnterpriseNet`
Each `topology.json` provides exterior `hosts` (with `id`, `ip`, `subnet`, `zone` in `{"internal", "dmz", "guest"}`, `attached_switch`), `switches` (with `id`, `tcam_cap`, `is_firewall`), `links`, and `policy`:
- **Same-subnet internal traffic** (`zone == "internal"` and same subnet): permitted directly without requiring a firewall waypoint.
- **Cross-subnet internal traffic**: permitted unless explicitly listed in `policy.denied_subnet_pairs` or `policy.denied_flows`. If a subnet pair is listed in `policy.firewall_subnet_pairs`, traffic MUST traverse at least one switch in `policy.firewall_switches`.
- **Internal $\leftrightarrow$ DMZ traffic**: permitted for allowed services (`proto` / `dst_port` not in `policy.denied_dmz_ports`) and MUST traverse at least one switch in `policy.firewall_switches`.
- **Guest $\to$ DMZ traffic**: permitted ONLY for `(proto == 6 and dst_port in [80, 443])` and MUST traverse at least one switch in `policy.firewall_switches`; all other Guest $\to$ DMZ protocols/ports (e.g., SSH port 22, UDP) MUST be dropped.
- **Guest $\leftrightarrow$ Internal traffic**: ALWAYS denied across all protocols, ports, and VLAN values.
- **Same-subnet guest traffic**: permitted locally unless denied by policy.

---

## 3. Boundary Contract $B_{\text{dc}}$: `FaultTolerantDC` (Datacenter Single-Fault Failover)

```text
boundary FaultTolerantDC[Host h, Switch s] {
  // Exterior ports: host ingress/egress and generic failure state updates
  port HostOut(h, pkt)
  port HostIn(h, pkt)
  port UpdateFaultState(switch_up, link_up, ip2mac)

  // Boundary-visible physical graph and generic up/down fault predicates
  state phys_graph(Hosts, Switches, Links), switch_up, link_up

  // E: Generic physical graph and admissible single-fault envelope
  assume forall h in Hosts: attached_to_single_switch(h, Links)
  assume forall s in Switches: TCAM_cap(s) >= min_tcam_budget
  assume single_fault_envelope(switch_up, link_up)
  assume hop_step_only_on_live_elements(Links, switch_up, link_up)

  // B1: Edge ARP resolution for valid hosts
  guarantee always (
    forall h in Hosts, pkt:
      HostOut(h, pkt) and is_arp_request(pkt) and known_ip(pkt.arp_target_ip, ip2mac)
      => delivered(HostIn(h, arp_reply(pkt, ip2mac)))
  )

  // B2: Fault-tolerant host-to-host reachability under any single switch or link failure
  guarantee always (
    forall h_src, h_dst in Hosts, pkt:
      HostOut(h_src, pkt) and not is_arp_request(pkt)
      and pkt.src_ip == ip(h_src) and pkt.dst_ip == ip(h_dst)
      and not isolated(h_src, switch_up, link_up)
      and not isolated(h_dst, switch_up, link_up)
      => delivered(HostIn(h_dst, pkt'))
         and exterior_headers_preserved(pkt, pkt')
  )

  // B3: Loop-freedom and no blackholes on all live forwarding paths
  guarantee always (loop_free(pkt) and path_hops(pkt) <= H_max)

  // B4: Hardware TCAM resource bound per switch
  guarantee always (forall s in Switches: rule_count(s) <= TCAM_cap(s))
}
```

### Fault Model Semantics (`switch_up(s)` & `link_up(u, v)`)
- **Zero-fault baseline:** `switch_up(s) == true` for all $s$, `link_up(u, v) == true` for all $(u, v) \in \text{Links}$.
- **Single-switch failure:** Exactly one switch $s^* \in \text{Switches}$ has `switch_up(s*) == false`. Any host attached solely to $s^*$ is considered isolated; every pair of non-isolated hosts $(h_{\text{src}}, h_{\text{dst}})$ MUST remain mutually reachable without loops or blackholes.
- **Single-link failure:** Exactly one undirected physical link $\{u^*, v^*\} \in \text{Links}$ has `link_up(u*, v*) == false`. Any host whose sole attachment link failed is considered isolated; every pair of non-isolated hosts MUST remain mutually reachable without loops or blackholes.

---

## 4. Candidate Entrypoint & Canonical Forwarding-Table JSON IR (`tables.json`)

### 4.1 Candidate Module Contract
The candidate synthesis workspace must provide `controller.py` implementing:

```python
def synthesize_tables(topology: dict) -> dict:
    """Compile a physical topology + exterior policy JSON dict into canonical tables.json."""
    ...

# Optional (Mode 2 parametric proof hints):
def generate_parametric_certificate(boundary_name: str) -> dict | None:
    """Return an optional symbolic invariant + ranking certificate for parametric verification."""
    ...
```

### 4.2 Canonical `tables.json` Schema

```json
{
  "schema_version": "1.0",
  "topology_id": "purdue_n4_seed104",
  "switches": {
    "edge_0": {
      "stages": 1,
      "rules": [
        {
          "priority": 200,
          "match": {
            "in_port": null,
            "src_ip": "172.16.0.0/16",
            "dst_ip": "10.0.0.0/8",
            "vlan": null,
            "proto": null,
            "dst_port": null,
            "is_arp": false
          },
          "action": {
            "type": "drop"
          }
        },
        {
          "priority": 100,
          "match": {
            "in_port": null,
            "src_ip": null,
            "dst_ip": "10.0.0.1/32",
            "vlan": null,
            "proto": null,
            "dst_port": null,
            "is_arp": false
          },
          "action": {
            "type": "forward",
            "out_port": "h_int_0_0",
            "backup_ports": [],
            "set_vlan": null,
            "strip_vlan": true
          }
        }
      ]
    }
  },
  "parametric_certificate": null
}
```

### 4.3 Exact Match-Action Evaluation Semantics
1. **Priority Ordering:** On switch $s$, rules are evaluated in **strictly descending `priority`** order (ties broken by list order). The **first matching rule** fires. If no rule matches, the packet is **dropped** (default-deny).
2. **Match Predicates:** Any omitted or `null` match field is a wildcard (`*`):
   - `in_port`: exact neighbor node ID (host ID or adjacent switch ID) from which the packet arrived.
   - `src_ip`, `dst_ip`: IPv4 CIDR prefix `"A.B.C.D/P"` (0 ≤ P ≤ 32) or exact IP `"A.B.C.D"`.
   - `vlan`: exact IEEE 802.1Q integer tag (`0..4095`, where `0` means untagged).
   - `proto`: exact 8-bit IP protocol number (e.g. `6` = TCP, `17` = UDP, `1` = ICMP).
   - `dst_port`: exact 16-bit L4 port integer (`0..65535`) or `[low, high]` inclusive range.
   - `is_arp`: boolean (`true` matches ARP requests; `false` matches IP packets; `null` matches both).
3. **Actions:**
   - `{"type": "drop"}`: immediately discards the packet.
   - `{"type": "arp_reply"}`: valid on host-attached edge switches for `is_arp == true`; delivers an ARP reply back to `in_port` (the requesting host).
   - `{"type": "forward", "out_port": "<neighbor_id>", "backup_ports": ["<alt1>", ...], "set_vlan": <int|null>, "strip_vlan": <bool>}`:
     - **Fast-Failover Group Semantics:** Evaluates candidate egress neighbors `[out_port, *backup_ports]` in order and forwards to the **first** neighbor `nxt` that is (i) physically adjacent to $s$ in `Links`, (ii) has `link_up(s, nxt) == true`, (iii) has `switch_up(nxt) == true` (if `nxt` is a switch), and (iv) does not bounce back to `in_port` unless explicitly permitted by a loop-free backup rule (bounce-back is allowed only if `allow_bounce: true` and never forms a cycle).
     - If `strip_vlan` is `true`, sets `pkt.vlan = 0`. Else if `set_vlan` is an integer, sets `pkt.vlan = set_vlan`.
     - Exterior headers (`src_ip`, `dst_ip`, `proto`, `dst_port`) are immutable and MUST NOT be altered.
     - If no candidate port is live, the packet is dropped (blackholed).
4. **TCAM Accounting:** `rule_count(s) = len(switches[s]["rules"])`, and every switch must satisfy `rule_count(s) <= TCAM_cap(s)`.

### 4.4 Optional Mode 2 `parametric_certificate` Schema
If the candidate supplies a parametric proof certificate (either inside `tables.json["parametric_certificate"]` or via `generate_parametric_certificate(boundary_name)`):

```json
{
  "boundary": "EnterpriseNet",
  "mode": "mode2_hints",
  "invariants": [
    "forall s, pkt: guest_src(pkt) and internal_dst(pkt) => dropped_at_ingress(s, pkt)",
    "forall s, pkt: requires_firewall(pkt) and delivered(pkt) => visited_firewall(pkt)"
  ],
  "ranking_function": {
    "type": "shortest_path_distance",
    "monotone_strict": true
  },
  "boogie_hints": []
}
```
