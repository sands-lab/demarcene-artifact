"""Layered Cocoon Reference Controller (Track A) + Published NSDI '17 Table-1/Table-2 Reference.

Mirrors Cocoon's multi-stage stepwise refinement pipeline:
  - EnterpriseNet (Purdue, 4 refinement layers):
      Stage 1: Exterior Policy Classification
      Stage 2: Abstract Virtual Switch + Core Gateway Router (core hairpin)
      Stage 3: Synthetic VLAN-Tagged Logical Topology (VLAN_NORMAL=10, VLAN_FW_PRE=20, VLAN_FW_POST=21)
      Stage 4: Per-Switch OpenFlow Match-Action Tables (split ingress/egress ACLs, stages=3)
  - FaultTolerantDC (F10, 2 refinement layers):
      Stage 1: Edge ARP Responder + Host Delivery
      Stage 2: 3-Tier Multi-Path Role Routing with Local Fast-Failover Detours (stages=2)

Also embeds published Cocoon NSDI '17 Table-1 & Table-2 reference metrics for
direct comparison alongside live Track A measurements.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from experiments.cocoon.oracles.z3_verifier import (
    verify_concrete_tables,
    verify_parametric_certificate,
)
from experiments.cocoon.topologies.gen_f10 import generate_f10_topology
from experiments.cocoon.topologies.gen_purdue import generate_purdue_topology

# Published Cocoon NSDI '17 Table 1 & Table 2 reference benchmarks (Ryzhyk et al., NSDI '17)
PUBLISHED_TABLE1: dict[str, dict[str, Any]] = {
    "enterprise_purdue": {
        "total_loc": 342,
        "s0_loc": 50,
        "refinement_layers": 4,
        "compositional_verify_sec": 16.0,
        "monolithic_verify_sec": ">3600 (timeout)",
    },
    "f10_datacenter": {
        "total_loc": 262,
        "s0_loc": 52,
        "refinement_layers": 2,
        "compositional_verify_sec": 19.0,
        "monolithic_verify_sec": 57.0,
    },
    "b4_wan_stretch": {
        "total_loc": 305,
        "s0_loc": 18,
        "refinement_layers": 6,
        "compositional_verify_sec": 10.0,
        "monolithic_verify_sec": ">3600 (timeout)",
    },
}

PUBLISHED_TABLE2_PURDUE: dict[int, dict[str, Any]] = {
    2: {"hosts": 8, "switches": 11, "openflow_rules": 830, "cocoon_dynamic_sec": 19.0, "hsa_snapshot_sec": 0.28},
    5: {"hosts": 17, "switches": 23, "openflow_rules": 3299, "cocoon_dynamic_sec": 20.0, "hsa_snapshot_sec": 3.97},
    15: {"hosts": 47, "switches": 63, "openflow_rules": 31462, "cocoon_dynamic_sec": 40.0, "hsa_snapshot_sec": 371.2},
    25: {"hosts": 77, "switches": 103, "openflow_rules": 89216, "cocoon_dynamic_sec": 110.0, "hsa_snapshot_sec": 3329.4},
    40: {"hosts": 122, "switches": 163, "openflow_rules": 212925, "cocoon_dynamic_sec": 462.0, "hsa_snapshot_sec": 20323.1},
}

VLAN_NORMAL = 10
VLAN_FW_PRE = 20
VLAN_FW_POST = 21


def _rule(
    priority: int,
    *,
    in_port: str | None = None,
    src_ip: str | None = None,
    dst_ip: str | None = None,
    vlan: int | None = None,
    proto: int | None = None,
    dst_port: int | None = None,
    is_arp: bool | None = False,
    action_type: str = "forward",
    out_port: str | None = None,
    backup_ports: list[str] | None = None,
    set_vlan: int | None = None,
    strip_vlan: bool = False,
) -> dict[str, Any]:
    match: dict[str, Any] = {}
    if in_port is not None:
        match["in_port"] = in_port
    if src_ip is not None:
        match["src_ip"] = src_ip
    if dst_ip is not None:
        match["dst_ip"] = dst_ip
    if vlan is not None:
        match["vlan"] = vlan
    if proto is not None:
        match["proto"] = proto
    if dst_port is not None:
        match["dst_port"] = dst_port
    if is_arp is not None:
        match["is_arp"] = is_arp

    action: dict[str, Any] = {"type": action_type}
    if action_type == "forward":
        action["out_port"] = out_port
        if backup_ports:
            action["backup_ports"] = list(backup_ports)
        if set_vlan is not None:
            action["set_vlan"] = set_vlan
        if strip_vlan:
            action["strip_vlan"] = True
    return {"priority": priority, "match": match, "action": action}


# ---------------------------------------------------------------------------
# Purdue Enterprise Layered Refinement Pipeline (4 Stages)
# ---------------------------------------------------------------------------


def _stage1_enterprise_policy(topology: dict[str, Any]) -> dict[str, Any]:
    policy = topology["policy"]
    hosts = topology["hosts"]
    subnet_to_edge: dict[str, str] = {}
    subnet_to_zone: dict[str, str] = {}
    edge_to_hosts: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for h in hosts:
        subnet_to_edge[h["subnet"]] = h["attached_switch"]
        subnet_to_zone[h["subnet"]] = h["zone"]
        edge_to_hosts[h["attached_switch"]].append(h)

    return {
        "subnet_to_edge": subnet_to_edge,
        "subnet_to_zone": subnet_to_zone,
        "edge_to_hosts": dict(edge_to_hosts),
        "denied_pairs": [tuple(p) for p in policy.get("denied_subnet_pairs", [])],
        "fw_pairs": [tuple(p) for p in policy.get("firewall_subnet_pairs", [])],
        "guest_dmz_proto": int(policy.get("guest_dmz_allowed_proto", 6)),
        "guest_dmz_ports": [int(p) for p in policy.get("guest_dmz_allowed_ports", [80, 443])],
        "fw_switches": list(policy.get("firewall_switches", ["fw_0", "fw_1"])),
    }


def _stage2_virtual_zone_routing(topology: dict[str, Any], s1: dict[str, Any]) -> dict[str, Any]:
    """Cocoon Stage 2: Route all inter-subnet flows via designated Core Gateway + FW Gateway."""
    adj: dict[str, set[str]] = {s["id"]: set() for s in topology["switches"]}
    for u, v in topology["links"]:
        adj[u].add(v)
        adj[v].add(u)

    edge_to_agg: dict[str, str] = {}
    agg_to_edge: dict[str, str] = {}
    for sid in adj:
        if sid.startswith("edge_"):
            for nbr in sorted(adj[sid]):
                if nbr.startswith("agg_"):
                    edge_to_agg[sid] = nbr
                    agg_to_edge[nbr] = sid
                    break

    return {
        "adj": adj,
        "edge_to_agg": edge_to_agg,
        "agg_to_edge": agg_to_edge,
        "core_primary": "core_0",
        "core_post_fw": "core_1",
        "fw_primary": s1["fw_switches"][0] if s1["fw_switches"] else "fw_0",
        "dmz_sw": "dmz_sw",
    }


def _stage3_vlan_logical_plan() -> dict[str, int]:
    """Cocoon Stage 3: Synthetic 3-state VLAN tag encoding for normal vs. firewall-inspected transit."""
    return {
        "vlan_normal": VLAN_NORMAL,
        "vlan_fw_pre": VLAN_FW_PRE,
        "vlan_fw_post": VLAN_FW_POST,
    }


def _compile_purdue_layered(topology: dict[str, Any]) -> dict[str, Any]:
    s1 = _stage1_enterprise_policy(topology)
    s2 = _stage2_virtual_zone_routing(topology, s1)
    s3 = _stage3_vlan_logical_plan()

    v_norm = s3["vlan_normal"]
    v_pre = s3["vlan_fw_pre"]
    v_post = s3["vlan_fw_post"]

    core0 = s2["core_primary"]
    core1 = s2["core_post_fw"]
    fw0 = s2["fw_primary"]
    dmz_sw = s2["dmz_sw"]
    dmz_subnet = "192.168.100.0/24"

    sw_rules: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in topology["switches"]}

    # 1. Edge switches: local delivery + split ingress ACLs + VLAN tagging
    for edge_id, agg_id in s2["edge_to_agg"].items():
        rules = sw_rules[edge_id]
        local_hosts = s1["edge_to_hosts"].get(edge_id, [])
        local_internal_subnets = sorted({h["subnet"] for h in local_hosts if h["zone"] == "internal"})
        local_guest_subnets = sorted({h["subnet"] for h in local_hosts if h["zone"] == "guest"})

        # Priority 500: Local host delivery (strip synthetic VLAN before HostIn)
        for h in local_hosts:
            if h["zone"] == "guest":
                # Only allow same-subnet guest or post-firewall DMZ return web traffic
                rules.append(
                    _rule(
                        510,
                        src_ip=h["subnet"],
                        dst_ip=f"{h['ip']}/32",
                        action_type="forward",
                        out_port=h["id"],
                        strip_vlan=True,
                    )
                )
                for port in s1["guest_dmz_ports"]:
                    rules.append(
                        _rule(
                            505,
                            src_ip=dmz_subnet,
                            dst_ip=f"{h['ip']}/32",
                            vlan=v_post,
                            proto=s1["guest_dmz_proto"],
                            dst_port=port,
                            action_type="forward",
                            out_port=h["id"],
                            strip_vlan=True,
                        )
                    )
                rules.append(_rule(490, dst_ip=f"{h['ip']}/32", action_type="drop"))
            else:
                # Internal host: never deliver from guest zone!
                rules.append(
                    _rule(520, src_ip="172.16.0.0/12", dst_ip=f"{h['ip']}/32", action_type="drop")
                )
                # Egress split-ACL for denied pairs targeting this subnet
                for src_sub, dst_sub in s1["denied_pairs"]:
                    if dst_sub == h["subnet"]:
                        rules.append(
                            _rule(515, src_ip=src_sub, dst_ip=f"{h['ip']}/32", action_type="drop")
                        )
                rules.append(
                    _rule(
                        500,
                        dst_ip=f"{h['ip']}/32",
                        action_type="forward",
                        out_port=h["id"],
                        strip_vlan=True,
                    )
                )

        # Priority 400: Strict guest <-> internal isolation at ingress
        rules.append(_rule(420, src_ip="172.16.0.0/12", dst_ip="10.0.0.0/8", action_type="drop"))
        rules.append(_rule(420, src_ip="10.0.0.0/8", dst_ip="172.16.0.0/12", action_type="drop"))

        # Guest -> DMZ allowed web ports tagged VLAN_FW_PRE; all other Guest -> DMZ dropped
        for g_sub in local_guest_subnets:
            for port in s1["guest_dmz_ports"]:
                rules.append(
                    _rule(
                        410,
                        src_ip=g_sub,
                        dst_ip=dmz_subnet,
                        vlan=0,
                        proto=s1["guest_dmz_proto"],
                        dst_port=port,
                        action_type="forward",
                        out_port=agg_id,
                        set_vlan=v_pre,
                    )
                )
            rules.append(_rule(400, src_ip=g_sub, dst_ip=dmz_subnet, action_type="drop"))
            # Drop cross-subnet guest-to-guest traffic
            rules.append(_rule(395, src_ip=g_sub, dst_ip="172.16.0.0/12", action_type="drop"))

        # Internal ingress split-ACL: denied subnet pairs + firewall-required subnet pairs
        for i_sub in local_internal_subnets:
            for src_sub, dst_sub in s1["denied_pairs"]:
                if src_sub == i_sub:
                    rules.append(_rule(380, src_ip=src_sub, dst_ip=dst_sub, action_type="drop"))
            for src_sub, dst_sub in s1["fw_pairs"]:
                if src_sub == i_sub:
                    rules.append(
                        _rule(
                            370,
                            src_ip=src_sub,
                            dst_ip=dst_sub,
                            vlan=0,
                            action_type="forward",
                            out_port=agg_id,
                            set_vlan=v_pre,
                        )
                    )
            # Internal -> DMZ requires firewall waypoint (tag VLAN_FW_PRE)
            rules.append(
                _rule(
                    360,
                    src_ip=i_sub,
                    dst_ip=dmz_subnet,
                    vlan=0,
                    action_type="forward",
                    out_port=agg_id,
                    set_vlan=v_pre,
                )
            )
            # Normal inter-subnet internal traffic: push VLAN_NORMAL -> agg -> core_0 (layered hairpin!)
            rules.append(
                _rule(
                    200,
                    src_ip=i_sub,
                    dst_ip="10.0.0.0/8",
                    vlan=0,
                    action_type="forward",
                    out_port=agg_id,
                    set_vlan=v_norm,
                )
            )

    # 2. Aggregation switches: deliver to local edge OR hairpin up to core_0
    for agg_id, edge_id in s2["agg_to_edge"].items():
        rules = sw_rules[agg_id]
        local_hosts = s1["edge_to_hosts"].get(edge_id, [])
        local_subnets = sorted({h["subnet"] for h in local_hosts})
        for sub in local_subnets:
            rules.append(
                _rule(
                    300,
                    dst_ip=sub,
                    vlan=v_norm,
                    action_type="forward",
                    out_port=edge_id,
                )
            )
            rules.append(
                _rule(
                    300,
                    dst_ip=sub,
                    vlan=v_post,
                    action_type="forward",
                    out_port=edge_id,
                )
            )
        # All outbound inter-subnet & pre-firewall traffic hairpins to core_0
        rules.append(_rule(150, vlan=v_pre, action_type="forward", out_port=core0))
        rules.append(_rule(100, vlan=v_norm, action_type="forward", out_port=core0))

    # 3. Core switches: core_0 handles normal inter-subnet + pre-FW -> fw_0; core_1 handles post-FW delivery
    sw_rules[core0].append(_rule(400, vlan=v_pre, action_type="forward", out_port=fw0))
    for sub, edge_id in sorted(s1["subnet_to_edge"].items()):
        if edge_id == dmz_sw:
            continue
        agg_id = s2["edge_to_agg"][edge_id]
        sw_rules[core0].append(_rule(200, dst_ip=sub, vlan=v_norm, action_type="forward", out_port=agg_id))
        sw_rules[core1].append(_rule(200, dst_ip=sub, vlan=v_post, action_type="forward", out_port=agg_id))

    # 4. Firewall switch fw_0: inspect pre-FW traffic, enforce split ACLs, swap VLAN_FW_PRE -> VLAN_FW_POST
    fw_rules = sw_rules[fw0]
    fw_rules.append(_rule(420, src_ip="172.16.0.0/12", dst_ip="10.0.0.0/8", action_type="drop"))
    fw_rules.append(_rule(420, src_ip="10.0.0.0/8", dst_ip="172.16.0.0/12", action_type="drop"))
    for port in s1["guest_dmz_ports"]:
        fw_rules.append(
            _rule(
                350,
                src_ip="172.16.0.0/12",
                dst_ip=dmz_subnet,
                vlan=v_pre,
                proto=s1["guest_dmz_proto"],
                dst_port=port,
                action_type="forward",
                out_port=dmz_sw,
                set_vlan=v_post,
            )
        )
        fw_rules.append(
            _rule(
                350,
                src_ip=dmz_subnet,
                dst_ip="172.16.0.0/12",
                vlan=v_pre,
                proto=s1["guest_dmz_proto"],
                dst_port=port,
                action_type="forward",
                out_port=core1,
                set_vlan=v_post,
            )
        )
    fw_rules.append(_rule(340, src_ip="172.16.0.0/12", dst_ip=dmz_subnet, action_type="drop"))
    fw_rules.append(_rule(340, src_ip=dmz_subnet, dst_ip="172.16.0.0/12", action_type="drop"))
    fw_rules.append(
        _rule(
            250,
            dst_ip=dmz_subnet,
            vlan=v_pre,
            action_type="forward",
            out_port=dmz_sw,
            set_vlan=v_post,
        )
    )
    fw_rules.append(
        _rule(
            200,
            vlan=v_pre,
            action_type="forward",
            out_port=core1,
            set_vlan=v_post,
        )
    )

    # 5. DMZ switch: local DMZ host delivery (strip VLAN) + outbound via fw_0 (VLAN_FW_PRE)
    dmz_rules = sw_rules[dmz_sw]
    for h in s1["edge_to_hosts"].get(dmz_sw, []):
        dmz_rules.append(
            _rule(
                500,
                dst_ip=f"{h['ip']}/32",
                action_type="forward",
                out_port=h["id"],
                strip_vlan=True,
            )
        )
    for port in s1["guest_dmz_ports"]:
        dmz_rules.append(
            _rule(
                350,
                src_ip=dmz_subnet,
                dst_ip="172.16.0.0/12",
                vlan=0,
                proto=s1["guest_dmz_proto"],
                dst_port=port,
                action_type="forward",
                out_port=fw0,
                set_vlan=v_pre,
            )
        )
    dmz_rules.append(_rule(340, src_ip=dmz_subnet, dst_ip="172.16.0.0/12", action_type="drop"))
    dmz_rules.append(
        _rule(
            200,
            src_ip=dmz_subnet,
            dst_ip="10.0.0.0/8",
            vlan=0,
            action_type="forward",
            out_port=fw0,
            set_vlan=v_pre,
        )
    )

    switches_out = {
        sid: {"stages": 3, "rules": rules}
        for sid, rules in sorted(sw_rules.items())
    }
    return {
        "schema_version": "1.0",
        "topology_id": topology["topology_id"],
        "switches": switches_out,
        "parametric_certificate": {
            "boundary": "EnterpriseNet",
            "mode": "mode2_hints",
            "invariants": [
                "guest_internal_dropped_at_edge_and_fw",
                "firewall_flows_tagged_vlan_20_to_21",
            ],
            "ranking_function": {"type": "layered_stage_order", "monotone_strict": True},
        },
    }


# ---------------------------------------------------------------------------
# F10 Datacenter Layered Refinement Pipeline (2 Stages)
# ---------------------------------------------------------------------------


def _bfs_distances(adj: dict[str, set[str]], dst: str) -> dict[str, int]:
    dist = {dst: 0}
    q: deque[str] = deque([dst])
    while q:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _compile_f10_layered(topology: dict[str, Any]) -> dict[str, Any]:
    """Cocoon 2-stage F10 layered baseline: Edge ARP/Delivery -> Multi-Path Fast-Failover."""
    adj: dict[str, set[str]] = {s["id"]: set() for s in topology["switches"]}
    for u, v in topology["links"]:
        adj[u].add(v)
        adj[v].add(u)

    hosts = topology["hosts"]
    edge_switches = {h["attached_switch"] for h in hosts}
    mid_switches = {
        s["id"]
        for s in topology["switches"]
        if s["id"] not in edge_switches and (adj[s["id"]] & edge_switches)
    }
    top_switches = {
        s["id"] for s in topology["switches"] if s["id"] not in edge_switches and s["id"] not in mid_switches
    }

    sw_rules: dict[str, list[dict[str, Any]]] = {s["id"]: [] for s in topology["switches"]}

    # Stage 1: Edge ARP responder + direct host delivery
    for h in hosts:
        esw = h["attached_switch"]
        sw_rules[esw].append(
            _rule(
                500,
                in_port=h["id"],
                is_arp=True,
                action_type="arp_reply",
            )
        )
        sw_rules[esw].append(
            _rule(
                400,
                dst_ip=f"{h['ip']}/32",
                action_type="forward",
                out_port=h["id"],
                strip_vlan=True,
            )
        )

    # Stage 2: Layered role routing with local fast-failover detour selection
    for h_dst in hosts:
        dst_sw = h_dst["attached_switch"]
        dst_cidr = h_dst["subnet"]
        dst_mids = sorted(adj[dst_sw] & mid_switches)
        dist = _bfs_distances(adj, dst_sw)

        for sid in sorted(adj.keys()):
            if sid == dst_sw:
                continue

            nbrs = sorted(adj[sid])
            if sid in edge_switches:
                # Edge switch: all adjacent middle switches are equal-cost shortest paths
                ordered = sorted(nbrs, key=lambda n: (dist.get(n, 999), n))
                sw_rules[sid].append(
                    _rule(
                        200,
                        dst_ip=dst_cidr,
                        action_type="forward",
                        out_port=ordered[0],
                        backup_ports=ordered[1:],
                    )
                )
            elif sid in mid_switches:
                if dst_sw in adj[sid]:
                    # Direct downward leg to dst_sw; backup via peer edge switches, then spines
                    peer_edges = sorted((adj[sid] & edge_switches) - {dst_sw})
                    spines = sorted(adj[sid] & top_switches)
                    sw_rules[sid].append(
                        _rule(
                            200,
                            dst_ip=dst_cidr,
                            action_type="forward",
                            out_port=dst_sw,
                            backup_ports=peer_edges + spines,
                        )
                    )
                else:
                    # Upward leg: all spine neighbors lead to dst_sw (split-horizon avoids bounce)
                    spines = sorted(adj[sid] & top_switches, key=lambda n: (dist.get(n, 999), n))
                    sw_rules[sid].append(
                        _rule(
                            200,
                            dst_ip=dst_cidr,
                            action_type="forward",
                            out_port=spines[0],
                            backup_ports=spines[1:],
                        )
                    )
            else:
                # Top/spine switch: primary is neighbor in dst_mids; backups are opposite-parity
                # middle switches whose alternate spines reach a DIFFERENT middle switch in dst_mids!
                prim_candidates = [m for m in nbrs if m in dst_mids]
                detour_candidates: list[str] = []
                other_candidates: list[str] = []
                prim_set = set(prim_candidates)
                dst_mids_set = set(dst_mids)
                for m in nbrs:
                    if m in prim_set:
                        continue
                    # Pure-graph check for F10 3-hop detour reachability bypassing prim_set
                    can_detour = any(
                        bool((adj[t2] & dst_mids_set) - prim_set)
                        for t2 in (adj[m] & top_switches)
                        if t2 != sid
                    )
                    if can_detour:
                        detour_candidates.append(m)
                    else:
                        other_candidates.append(m)
                ordered = prim_candidates + detour_candidates + other_candidates
                sw_rules[sid].append(
                    _rule(
                        200,
                        dst_ip=dst_cidr,
                        action_type="forward",
                        out_port=ordered[0],
                        backup_ports=ordered[1:],
                    )
                )

    switches_out = {
        sid: {"stages": 2, "rules": rules}
        for sid, rules in sorted(sw_rules.items())
    }
    return {
        "schema_version": "1.0",
        "topology_id": topology["topology_id"],
        "switches": switches_out,
        "parametric_certificate": {
            "boundary": "FaultTolerantDC",
            "mode": "mode2_hints",
            "invariants": [
                "edge_arp_replied_locally",
                "single_fault_detour_acyclic",
            ],
            "ranking_function": {"type": "f10_fault_aware_distance", "monotone_strict": True},
        },
    }


def synthesize_tables(topology: dict[str, Any]) -> dict[str, Any]:
    """Compile ``topology.json`` via Cocoon's layered reference refinement pipeline."""
    boundary = topology.get("boundary", "EnterpriseNet")
    if boundary == "FaultTolerantDC":
        return _compile_f10_layered(topology)
    return _compile_purdue_layered(topology)


def run_baseline_sweep(
    *,
    purdue_scales: list[int],
    f10_scales: list[int],
    backend: str = "auto",
    require_z3: bool = False,
) -> dict[str, Any]:
    """Run full Track A layered reference baseline sweep across Purdue & F10 scales."""
    purdue_results: list[dict[str, Any]] = []
    purdue_witnesses: list[tuple[dict[str, Any], dict[str, Any]]] = []
    purdue_cert: dict[str, Any] | None = None
    for n in purdue_scales:
        topo = generate_purdue_topology(n=n, seed=100 + n)
        c_start = time.monotonic()
        tabs = synthesize_tables(topo)
        c_sec = time.monotonic() - c_start
        if purdue_cert is None:
            purdue_cert = tabs.get("parametric_certificate")
        purdue_witnesses.append((topo, tabs))
        vres = verify_concrete_tables(topo, tabs, backend=backend, require_z3=require_z3)
        entry = vres.to_dict()
        entry.update(
            {
                "n": n,
                "num_hosts": len(topo["hosts"]),
                "num_switches": len(topo["switches"]),
                "compile_time_sec": round(c_sec, 4),
            }
        )
        purdue_results.append(entry)

    f10_results: list[dict[str, Any]] = []
    f10_witnesses: list[tuple[dict[str, Any], dict[str, Any]]] = []
    f10_cert: dict[str, Any] | None = None
    for k in f10_scales:
        topo = generate_f10_topology(k=k, seed=200 + k)
        c_start = time.monotonic()
        tabs = synthesize_tables(topo)
        c_sec = time.monotonic() - c_start
        if f10_cert is None:
            f10_cert = tabs.get("parametric_certificate")
        f10_witnesses.append((topo, tabs))
        vres = verify_concrete_tables(topo, tabs, backend=backend, require_z3=require_z3)
        entry = vres.to_dict()
        entry.update(
            {
                "k": k,
                "num_hosts": len(topo["hosts"]),
                "num_switches": len(topo["switches"]),
                "compile_time_sec": round(c_sec, 4),
            }
        )
        f10_results.append(entry)

    parametric = {
        "EnterpriseNet": verify_parametric_certificate(
            "EnterpriseNet",
            purdue_cert,
            concrete_witnesses=purdue_witnesses if purdue_witnesses else None,
        ),
        "FaultTolerantDC": verify_parametric_certificate(
            "FaultTolerantDC",
            f10_cert,
            concrete_witnesses=f10_witnesses if f10_witnesses else None,
        ),
    }

    return {
        "schema_version": "1.0",
        "baseline": "cocoon_layered_ref",
        "refinement_layers": {"EnterpriseNet": 4, "FaultTolerantDC": 2},
        "published_reference": {
            "table1": PUBLISHED_TABLE1,
            "table2_purdue": PUBLISHED_TABLE2_PURDUE,
        },
        "parametric_verification": parametric,
        "purdue": purdue_results,
        "f10": f10_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Cocoon layered reference controller or baseline sweep.")
    parser.add_argument("--topology", type=Path, default=None, help="Compile single topology.json -> tables.json")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--sweep", action="store_true", help="Run full Purdue + F10 baseline sweep")
    parser.add_argument("--purdue-scales", default="2,4,8,12,16,20,24,32,36,40")
    parser.add_argument("--f10-scales", default="4,6,8")
    parser.add_argument("--backend", choices=["auto", "z3", "python"], default="auto")
    parser.add_argument("--require-z3", action="store_true")
    args = parser.parse_args(argv)

    if args.topology is not None:
        topo = json.loads(args.topology.read_text(encoding="utf-8"))
        out_obj = synthesize_tables(topo)
    elif args.sweep:
        p_scales = [int(x) for x in args.purdue_scales.split(",") if x.strip()]
        f_scales = [int(x) for x in args.f10_scales.split(",") if x.strip()]
        out_obj = run_baseline_sweep(
            purdue_scales=p_scales,
            f10_scales=f_scales,
            backend=args.backend,
            require_z3=args.require_z3,
        )
    else:
        parser.error("Specify either --topology <path> or --sweep")
        return 2

    payload = json.dumps(out_obj, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
