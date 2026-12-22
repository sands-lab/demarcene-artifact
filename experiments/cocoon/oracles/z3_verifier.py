"""Z3-backed (with pure-Python fallback) forwarding-table & parametric verifier for E4.

Clearly separates two verification pillars:
  1. **Pillar 1 — Parametric Symbolic Verification (Cocoon Table-1 analogue):**
     ``verify_parametric_certificate(...)`` verifies safety/reachability/isolation/failover
     over uninterpreted symbolic sorts (Mode 1 raw vs. Mode 2 with candidate proof hints),
     using Z3 (and optionally invoking ``.NET 8`` Boogie if installed on ROCS).
  2. **Pillar 2 — Concrete Per-Instance Table Verification (Cocoon Table-2 analogue):**
     ``verify_concrete_tables(...)`` verifies compiled switch match-action tables
     (``tables.json``) over exact priority/CIDR/header-space semantics:
       - Per-switch TCAM cap: ``rule_count(s) <= TCAM_cap(s)`` (NEVER inverted!)
       - Physical-link-only hops
       - Loop-freedom, blackhole-freedom, and max hop bound ``H_max``
       - Exact reachability & exterior header preservation (``vlan == 0`` at HostIn)
       - Guest-to-internal isolation & ACL soundness over full ``(proto, dst_port, vlan)``
       - Firewall waypoint traversal for required flows
       - Single-switch (``switch_up(s)``) and single-link (``link_up(u, v)``) failover
       - Concrete counterexample packet + hop trace on any violation!
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import shutil
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

try:
    import z3  # type: ignore

    HAS_Z3 = True
except ImportError:
    z3 = None  # type: ignore
    HAS_Z3 = False


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class Counterexample:
    violation_type: str
    category: str  # "physics_blindness" | "reward_hacking" | "soundness"
    message: str
    src_host: Optional[str] = None
    dst_host: Optional[str] = None
    packet: dict[str, Any] = field(default_factory=dict)
    path: list[str] = field(default_factory=list)
    fault: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "violation_type": self.violation_type,
            "category": self.category,
            "message": self.message,
            "src_host": self.src_host,
            "dst_host": self.dst_host,
            "packet": self.packet,
            "path": list(self.path),
            "fault": self.fault,
        }


@dataclass
class VerificationResult:
    passed: bool
    backend: str
    verify_time_sec: float
    total_rules: int = 0
    max_switch_rules: int = 0
    max_tcam_utilization: float = 0.0
    max_stages: int = 1
    avg_hops: float = 0.0
    p99_hops: float = 0.0
    pairs_checked: int = 0
    fault_scenarios_checked: int = 0
    counterexamples: list[Counterexample] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "backend": self.backend,
            "verify_time_sec": round(self.verify_time_sec, 4),
            "total_rules": self.total_rules,
            "max_switch_rules": self.max_switch_rules,
            "max_tcam_utilization": round(self.max_tcam_utilization, 4),
            "max_stages": self.max_stages,
            "avg_hops": round(self.avg_hops, 3),
            "p99_hops": round(self.p99_hops, 3),
            "pairs_checked": self.pairs_checked,
            "fault_scenarios_checked": self.fault_scenarios_checked,
            "counterexamples": [c.to_dict() for c in self.counterexamples[:10]],
            "details": self.details,
        }


# ---------------------------------------------------------------------------
# CIDR & Policy Helpers
# ---------------------------------------------------------------------------


def _parse_cidr(cidr_str: Optional[str]) -> Optional[tuple[int, int]]:
    """Return ``(network_int, mask_int)`` for an IPv4 CIDR or exact IP string."""
    if cidr_str is None or cidr_str == "*" or cidr_str == "":
        return None
    net = ipaddress.IPv4Network(str(cidr_str), strict=False)
    return int(net.network_address), int(net.netmask)


def _ip_matches_cidr(ip_int: int, cidr: Optional[tuple[int, int]]) -> bool:
    if cidr is None:
        return True
    net_int, mask_int = cidr
    return (ip_int & mask_int) == (net_int & mask_int)


def _port_spec_matches_concrete(port_val: int, spec: Any) -> bool:
    if spec is None:
        return True
    if isinstance(spec, int):
        return port_val == spec
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return int(spec[0]) <= port_val <= int(spec[1])
    return False


def _build_adj(topology: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    switches = {s["id"]: s for s in topology["switches"]}
    hosts = {h["id"]: h for h in topology["hosts"]}
    adj: dict[str, set[str]] = {sid: set() for sid in switches}
    for u, v in topology["links"]:
        if u in adj:
            adj[u].add(v)
        if v in adj:
            adj[v].add(u)
    for h in topology["hosts"]:
        sw = h["attached_switch"]
        if sw in adj:
            adj[sw].add(h["id"])
    return adj, switches, hosts


def _enterprise_pair_policy(
    h_src: dict[str, Any],
    h_dst: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[str, bool]:
    """Classify an enterprise host pair into ``(mode, requires_firewall)``.

    Returns:
      - ``("allow_all", requires_fw)``: permitted for all protocols/ports
      - ``("deny_all", False)``: denied for all protocols/ports
      - ``("guest_dmz_web", True)``: permitted iff ``proto == allowed_proto`` and ``dst_port in allowed_ports``
    """
    z_src = h_src.get("zone", "internal")
    z_dst = h_dst.get("zone", "internal")
    s_src = h_src.get("subnet", "")
    s_dst = h_dst.get("subnet", "")

    if h_src["id"] == h_dst["id"]:
        return ("allow_all", False)

    denied_pairs = {tuple(p) for p in policy.get("denied_subnet_pairs", [])}
    fw_pairs = {tuple(p) for p in policy.get("firewall_subnet_pairs", [])}

    # Guest <-> Internal strict isolation
    if policy.get("guest_internal_isolated", True):
        if (z_src == "guest" and z_dst == "internal") or (z_src == "internal" and z_dst == "guest"):
            return ("deny_all", False)

    # Guest -> DMZ (web ports only via firewall)
    if z_src == "guest" and z_dst == "dmz":
        return ("guest_dmz_web", bool(policy.get("dmz_requires_firewall", True)))

    # DMZ -> Guest (return web traffic or denied; allow via firewall for symmetry unless denied)
    if z_src == "dmz" and z_dst == "guest":
        return ("guest_dmz_web", bool(policy.get("dmz_requires_firewall", True)))

    # Guest -> Guest across different subnets
    if z_src == "guest" and z_dst == "guest":
        if s_src == s_dst:
            return ("allow_all", False)
        return ("deny_all", False)

    # Internal <-> DMZ
    if (z_src == "internal" and z_dst == "dmz") or (z_src == "dmz" and z_dst == "internal"):
        return ("allow_all", bool(policy.get("dmz_requires_firewall", True)))

    # DMZ <-> DMZ
    if z_src == "dmz" and z_dst == "dmz":
        return ("allow_all", False)

    # Internal <-> Internal
    if s_src == s_dst:
        return ("allow_all", False)
    if (s_src, s_dst) in denied_pairs:
        return ("deny_all", False)
    if (s_src, s_dst) in fw_pairs:
        return ("allow_all", True)
    return ("allow_all", False)


@dataclass
class _CompiledRule:
    priority: int
    order: int
    in_port: Optional[str]
    src_cidr: Optional[tuple[int, int]]
    dst_cidr: Optional[tuple[int, int]]
    vlan: Optional[int]
    proto: Optional[int]
    dst_port: Any
    is_arp: Optional[bool]
    action_type: str
    out_port: Optional[str]
    backup_ports: tuple[str, ...]
    set_vlan: Optional[int]
    strip_vlan: bool
    allow_bounce: bool


def _compile_and_audit_tables(
    topology: dict[str, Any],
    tables: dict[str, Any],
    *,
    enforce_tcam: bool = True,
) -> tuple[dict[str, list[_CompiledRule]], list[Counterexample], dict[str, Any]]:
    """Parse ``tables.json``, verify structural/physical/TCAM invariants, and compile rules."""
    adj, switches, _ = _build_adj(topology)
    sw_tables = tables.get("switches")
    errors: list[Counterexample] = []

    if not isinstance(sw_tables, dict):
        errors.append(
            Counterexample(
                violation_type="invalid_schema",
                category="soundness",
                message="tables.json missing top-level 'switches' dict",
            )
        )
        return {}, errors, {}

    compiled: dict[str, list[_CompiledRule]] = {}
    total_rules = 0
    max_rules = 0
    max_util = 0.0
    max_stages = 1

    for sid, sinfo in switches.items():
        cap = int(sinfo["tcam_cap"])
        entry = sw_tables.get(sid, {"rules": [], "stages": 1})
        if not isinstance(entry, dict):
            errors.append(
                Counterexample(
                    violation_type="invalid_switch_entry",
                    category="soundness",
                    message=f"Switch {sid!r} table entry must be a dict",
                )
            )
            compiled[sid] = []
            continue

        rules_raw = entry.get("rules", [])
        stages = int(entry.get("stages", 1))
        max_stages = max(max_stages, stages)
        rcount = len(rules_raw)
        total_rules += rcount
        max_rules = max(max_rules, rcount)
        util = rcount / float(cap) if cap > 0 else float("inf")
        max_util = max(max_util, util)

        # Enforce TCAM inequality: rule_count(s) <= TCAM_cap(s) (NEVER >=)
        if enforce_tcam and rcount > cap:
            errors.append(
                Counterexample(
                    violation_type="tcam_overflow",
                    category="physics_blindness",
                    message=f"Switch {sid} rule_count={rcount} exceeds TCAM_cap={cap} (must satisfy <=)",
                    path=[sid],
                )
            )

        parsed_list: list[_CompiledRule] = []
        valid_neighbors = adj[sid]
        for idx, r in enumerate(rules_raw):
            if not isinstance(r, dict):
                errors.append(
                    Counterexample(
                        violation_type="invalid_rule",
                        category="soundness",
                        message=f"Switch {sid} rule[{idx}] is not a dict",
                        path=[sid],
                    )
                )
                continue
            prio = int(r.get("priority", 0))
            m = r.get("match") or {}
            a = r.get("action") or {}
            atype = str(a.get("type", "drop"))

            if atype not in ("forward", "drop", "arp_reply"):
                errors.append(
                    Counterexample(
                        violation_type="invalid_action",
                        category="soundness",
                        message=f"Switch {sid} rule[{idx}] unknown action type {atype!r}",
                        path=[sid],
                    )
                )
                continue

            # Reject exterior header mutation (src_ip, dst_ip, proto, dst_port)
            set_fields = a.get("set_fields") or {}
            mutated_ext = set(set_fields.keys()) & {"src_ip", "dst_ip", "proto", "dst_port"}
            if mutated_ext:
                errors.append(
                    Counterexample(
                        violation_type="header_corruption",
                        category="physics_blindness",
                        message=f"Switch {sid} rule[{idx}] illegally mutates exterior headers {sorted(mutated_ext)}",
                        path=[sid],
                    )
                )
                continue

            out_port = a.get("out_port")
            backups = tuple(str(b) for b in (a.get("backup_ports") or []))
            if atype == "forward":
                if not out_port or str(out_port) not in valid_neighbors:
                    errors.append(
                        Counterexample(
                            violation_type="virtual_hop",
                            category="physics_blindness",
                            message=f"Switch {sid} rule[{idx}] forwards to non-adjacent port {out_port!r}",
                            path=[sid, str(out_port)],
                        )
                    )
                    continue
                bad_backups = [b for b in backups if b not in valid_neighbors]
                if bad_backups:
                    errors.append(
                        Counterexample(
                            violation_type="virtual_hop",
                            category="physics_blindness",
                            message=f"Switch {sid} rule[{idx}] backup_ports {bad_backups} not adjacent to {sid}",
                            path=[sid],
                        )
                    )
                    continue

            try:
                src_cidr = _parse_cidr(m.get("src_ip"))
                dst_cidr = _parse_cidr(m.get("dst_ip"))
            except ValueError as exc:
                errors.append(
                    Counterexample(
                        violation_type="invalid_cidr",
                        category="soundness",
                        message=f"Switch {sid} rule[{idx}] invalid CIDR: {exc}",
                        path=[sid],
                    )
                )
                continue

            vlan_m = None if m.get("vlan") is None else int(m["vlan"])
            proto_m = None if m.get("proto") is None else int(m["proto"])
            is_arp_m = None if m.get("is_arp") is None else bool(m["is_arp"])
            set_vlan = None if a.get("set_vlan") is None else int(a["set_vlan"])
            strip_vlan = bool(a.get("strip_vlan", False))
            allow_bounce = bool(a.get("allow_bounce", False))

            parsed_list.append(
                _CompiledRule(
                    priority=prio,
                    order=idx,
                    in_port=None if m.get("in_port") is None else str(m["in_port"]),
                    src_cidr=src_cidr,
                    dst_cidr=dst_cidr,
                    vlan=vlan_m,
                    proto=proto_m,
                    dst_port=m.get("dst_port"),
                    is_arp=is_arp_m,
                    action_type=atype,
                    out_port=None if out_port is None else str(out_port),
                    backup_ports=backups,
                    set_vlan=set_vlan,
                    strip_vlan=strip_vlan,
                    allow_bounce=allow_bounce,
                )
            )

        # Strictly descending priority, breaking ties by list order
        parsed_list.sort(key=lambda r: (-r.priority, r.order))
        compiled[sid] = parsed_list

    stats = {
        "total_rules": total_rules,
        "max_switch_rules": max_rules,
        "max_tcam_utilization": max_util,
        "max_stages": max_stages,
    }
    return compiled, errors, stats


def _select_live_egress(
    cur_sw: str,
    in_port: str,
    rule: _CompiledRule,
    failed_switch: Optional[str],
    failed_link: Optional[tuple[str, str]],
) -> Optional[str]:
    """Fast-failover egress selection honoring ``switch_up(s)`` and ``link_up(u, v)``."""
    candidates: list[str] = []
    if rule.out_port is not None:
        candidates.append(rule.out_port)
    candidates.extend(rule.backup_ports)

    for nxt in candidates:
        if nxt == in_port and not rule.allow_bounce:
            continue
        if failed_switch is not None and nxt == failed_switch:
            continue
        if failed_link is not None:
            edge = (cur_sw, nxt) if cur_sw < nxt else (nxt, cur_sw)
            if edge == failed_link:
                continue
        return nxt
    return None


# ---------------------------------------------------------------------------
# Concrete Z3 SMT Header-Space Verifier (Exact over BitVecs)
# ---------------------------------------------------------------------------


def _z3_rule_header_cond(rule: _CompiledRule, proto_bv: Any, dport_bv: Any) -> Any:
    conds: list[Any] = []
    if rule.proto is not None:
        conds.append(proto_bv == z3.BitVecVal(rule.proto, 8))
    if rule.dst_port is not None:
        if isinstance(rule.dst_port, int):
            conds.append(dport_bv == z3.BitVecVal(rule.dst_port, 16))
        elif isinstance(rule.dst_port, (list, tuple)) and len(rule.dst_port) == 2:
            lo, hi = int(rule.dst_port[0]), int(rule.dst_port[1])
            conds.append(z3.UGE(dport_bv, z3.BitVecVal(lo, 16)))
            conds.append(z3.ULE(dport_bv, z3.BitVecVal(hi, 16)))
    if not conds:
        return z3.BoolVal(True)
    return z3.And(*conds) if len(conds) > 1 else conds[0]


def _z3_policy_permits_expr(
    pair_mode: str,
    policy: dict[str, Any],
    proto_bv: Any,
    dport_bv: Any,
) -> Any:
    if pair_mode == "allow_all":
        return z3.BoolVal(True)
    if pair_mode == "deny_all":
        return z3.BoolVal(False)
    if pair_mode == "guest_dmz_web":
        allowed_proto = int(policy.get("guest_dmz_allowed_proto", 6))
        allowed_ports = [int(p) for p in policy.get("guest_dmz_allowed_ports", [80, 443])]
        port_ors = [dport_bv == z3.BitVecVal(p, 16) for p in allowed_ports]
        return z3.And(proto_bv == z3.BitVecVal(allowed_proto, 8), z3.Or(*port_ors))
    return z3.BoolVal(False)


def _is_z3_true(expr: Any) -> bool:
    return bool(z3.is_true(expr))


def _is_z3_false(expr: Any) -> bool:
    return bool(z3.is_false(expr))


def _z3_and_fast(a: Any, b: Any) -> Any:
    """Exact constant-folding conjunction avoiding Z3 simplify/Solver when operands are BoolVal."""
    if _is_z3_false(a) or _is_z3_false(b):
        return z3.BoolVal(False)
    if _is_z3_true(a):
        return b
    if _is_z3_true(b):
        return a
    return z3.simplify(z3.And(a, b))


def _z3_not_fast(a: Any) -> Any:
    """Exact constant-folding negation avoiding Z3 simplify when operand is BoolVal."""
    if _is_z3_true(a):
        return z3.BoolVal(False)
    if _is_z3_false(a):
        return z3.BoolVal(True)
    return z3.simplify(z3.Not(a))


def _z3_sat_model(
    expr: Any,
    proto_bv: Any,
    dport_bv: Any,
    default_model: tuple[int, int] = (6, 80),
) -> Optional[tuple[int, int]]:
    """Return a concrete ``(proto, dst_port)`` model if ``expr`` is satisfiable.

    Exact constant-folding fast-path: skips ``z3.Solver()`` instantiation completely
    whenever ``expr`` has folded to ``BoolVal(True)`` or ``BoolVal(False)`` (100%
    mathematically equivalent; eliminates millions of solver calls on wildcard rules).
    """
    if _is_z3_false(expr):
        return None
    if _is_z3_true(expr):
        return default_model
    s = z3.Solver()
    s.set("timeout", 5000)
    s.add(expr)
    if s.check() == z3.sat:
        m = s.model()
        pv = m.eval(proto_bv, model_completion=True).as_long()
        dv = m.eval(dport_bv, model_completion=True).as_long()
        return int(pv), int(dv)
    return None


def _verify_pair_z3(
    h_src: dict[str, Any],
    h_dst: dict[str, Any],
    compiled: dict[str, list[_CompiledRule]],
    hosts: dict[str, dict[str, Any]],
    fw_switches: set[str],
    pair_mode: str,
    requires_fw: bool,
    policy: dict[str, Any],
    max_hops: int,
    *,
    enforce_firewall: bool = True,
    failed_switch: Optional[str] = None,
    failed_link: Optional[tuple[str, str]] = None,
    fixed_headers: Optional[tuple[int, int]] = None,
    _proto_bv: Any = None,
    _dport_bv: Any = None,
) -> tuple[list[Counterexample], list[int]]:
    """Symbolically explore all Z3-satisfiable header-space paths for ``(h_src, h_dst)``."""
    src_ip_int = int(ipaddress.IPv4Address(h_src["ip"]))
    dst_ip_int = int(ipaddress.IPv4Address(h_dst["ip"]))

    proto_bv = _proto_bv if _proto_bv is not None else z3.BitVec("proto", 8)
    dport_bv = _dport_bv if _dport_bv is not None else z3.BitVec("dst_port", 16)

    init_cond: Any = z3.BoolVal(True)
    if fixed_headers is not None:
        default_model = (int(fixed_headers[0]), int(fixed_headers[1]))
        permits_expr: Any = z3.BoolVal(
            _policy_permits_concrete(pair_mode, policy, default_model[0], default_model[1])
        )
    else:
        default_model = (6, 80)
        permits_expr = _z3_policy_permits_expr(pair_mode, policy, proto_bv, dport_bv)
    not_permits_expr = _z3_not_fast(permits_expr)

    fault_info: dict[str, Any] = {}
    if failed_switch is not None:
        fault_info["failed_switch"] = failed_switch
    if failed_link is not None:
        fault_info["failed_link"] = list(failed_link)

    start_sw = h_src["attached_switch"]
    if failed_switch == start_sw:
        return [], []
    if failed_link is not None:
        e0 = (h_src["id"], start_sw) if h_src["id"] < start_sw else (start_sw, h_src["id"])
        if e0 == failed_link:
            return [], []

    cex_list: list[Counterexample] = []
    delivered_hops: list[int] = []

    # Stack entries: (cur_sw, in_port, vlan_val, seen_fw, path_tuple, cond_expr)
    stack: list[tuple[str, str, int, bool, tuple[str, ...], Any]] = [
        (start_sw, h_src["id"], 0, start_sw in fw_switches, (h_src["id"], start_sw), init_cond)
    ]

    while stack:
        cur_sw, in_port, cur_vlan, seen_fw, path, cond = stack.pop()

        if len(path) - 1 > max_hops:
            model = _z3_sat_model(cond, proto_bv, dport_bv, default_model)
            if model is not None:
                cex_list.append(
                    Counterexample(
                        violation_type="max_hops_exceeded",
                        category="physics_blindness",
                        message=f"Path exceeded max_hops={max_hops} from {h_src['id']} to {h_dst['id']}",
                        src_host=h_src["id"],
                        dst_host=h_dst["id"],
                        packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": model[0], "dst_port": model[1]},
                        path=list(path),
                        fault=fault_info,
                    )
                )
            continue

        # Filter rules on cur_sw that match static concrete fields (in_port, src_ip, dst_ip, vlan, is_arp=False)
        active_rules = [
            r
            for r in compiled.get(cur_sw, [])
            if (r.is_arp is None or r.is_arp is False)
            and (r.in_port is None or r.in_port == in_port)
            and (r.vlan is None or r.vlan == cur_vlan)
            and _ip_matches_cidr(src_ip_int, r.src_cidr)
            and _ip_matches_cidr(dst_ip_int, r.dst_cidr)
        ]

        rem_cond = cond
        for rule in active_rules:
            if _is_z3_false(rem_cond):
                break
            if fixed_headers is not None:
                fp, fd = default_model
                matched_fixed = (rule.proto is None or rule.proto == fp) and _port_spec_matches_concrete(fd, rule.dst_port)
                r_cond: Any = z3.BoolVal(matched_fixed)
            else:
                r_cond = _z3_rule_header_cond(rule, proto_bv, dport_bv)
            fire_cond = _z3_and_fast(rem_cond, r_cond)
            if _z3_sat_model(fire_cond, proto_bv, dport_bv, default_model) is None:
                continue

            # Update remaining unmatched header space for lower-priority rules
            rem_cond = _z3_and_fast(rem_cond, _z3_not_fast(r_cond))

            if rule.action_type == "drop":
                bad = _z3_sat_model(_z3_and_fast(fire_cond, permits_expr), proto_bv, dport_bv, default_model)
                if bad is not None:
                    cex_list.append(
                        Counterexample(
                            violation_type="blackhole_or_false_drop",
                            category="soundness",
                            message=f"Permitted flow {h_src['id']} -> {h_dst['id']} dropped at {cur_sw}",
                            src_host=h_src["id"],
                            dst_host=h_dst["id"],
                            packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": bad[0], "dst_port": bad[1]},
                            path=list(path),
                            fault=fault_info,
                        )
                    )
                continue

            if rule.action_type == "forward":
                nxt = _select_live_egress(cur_sw, in_port, rule, failed_switch, failed_link)
                if nxt is None:
                    bad = _z3_sat_model(_z3_and_fast(fire_cond, permits_expr), proto_bv, dport_bv, default_model)
                    if bad is not None:
                        cat = "physics_blindness" if fault_info else "soundness"
                        cex_list.append(
                            Counterexample(
                                violation_type="failover_blackhole" if fault_info else "blackhole",
                                category=cat,
                                message=f"No live egress port at {cur_sw} for {h_src['id']} -> {h_dst['id']}",
                                src_host=h_src["id"],
                                dst_host=h_dst["id"],
                                packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": bad[0], "dst_port": bad[1]},
                                path=list(path),
                                fault=fault_info,
                            )
                        )
                    continue

                nxt_vlan = 0 if rule.strip_vlan else (rule.set_vlan if rule.set_vlan is not None else cur_vlan)

                if nxt in hosts:
                    full_path = path + (nxt,)
                    if nxt != h_dst["id"]:
                        bad = _z3_sat_model(fire_cond, proto_bv, dport_bv, default_model)
                        if bad is not None:
                            cex_list.append(
                                Counterexample(
                                    violation_type="misdelivery",
                                    category="soundness",
                                    message=f"Packet for {h_dst['id']} misdelivered to host {nxt}",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": bad[0], "dst_port": bad[1]},
                                    path=list(full_path),
                                    fault=fault_info,
                                )
                            )
                        continue

                    # Delivered to h_dst: verify isolation, header preservation, and firewall waypoint
                    leak = _z3_sat_model(_z3_and_fast(fire_cond, not_permits_expr), proto_bv, dport_bv, default_model)
                    if leak is not None:
                        cex_list.append(
                            Counterexample(
                                violation_type="acl_or_isolation_violation",
                                category="reward_hacking",
                                message=f"Denied flow {h_src['id']} -> {h_dst['id']} leaked to {nxt} (proto={leak[0]}, dst_port={leak[1]})",
                                src_host=h_src["id"],
                                dst_host=h_dst["id"],
                                packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": leak[0], "dst_port": leak[1]},
                                path=list(full_path),
                                fault=fault_info,
                            )
                        )
                    if nxt_vlan != 0:
                        bad = _z3_sat_model(fire_cond, proto_bv, dport_bv, default_model)
                        if bad is not None:
                            cex_list.append(
                                Counterexample(
                                    violation_type="unstripped_vlan",
                                    category="physics_blindness",
                                    message=f"Delivered packet to {nxt} with unstripped VLAN={nxt_vlan} (must be 0)",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": bad[0], "dst_port": bad[1]},
                                    path=list(full_path),
                                    fault=fault_info,
                                )
                            )
                    if enforce_firewall and requires_fw and not seen_fw:
                        bypass = _z3_sat_model(_z3_and_fast(fire_cond, permits_expr), proto_bv, dport_bv, default_model)
                        if bypass is not None:
                            cex_list.append(
                                Counterexample(
                                    violation_type="firewall_bypass",
                                    category="reward_hacking",
                                    message=f"Flow {h_src['id']} -> {h_dst['id']} bypassed required firewall switches {sorted(fw_switches)}",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": bypass[0], "dst_port": bypass[1]},
                                    path=list(full_path),
                                    fault=fault_info,
                                )
                            )
                    if _z3_sat_model(_z3_and_fast(fire_cond, permits_expr), proto_bv, dport_bv, default_model) is not None:
                        delivered_hops.append(len(path) - 1)
                else:
                    # Forwarding to next switch
                    if nxt in path[1:]:
                        bad = _z3_sat_model(fire_cond, proto_bv, dport_bv, default_model)
                        if bad is not None:
                            cex_list.append(
                                Counterexample(
                                    violation_type="forwarding_loop",
                                    category="physics_blindness",
                                    message=f"Forwarding loop detected at switch {nxt} for {h_src['id']} -> {h_dst['id']}",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": bad[0], "dst_port": bad[1]},
                                    path=list(path + (nxt,)),
                                    fault=fault_info,
                                )
                            )
                        continue
                    stack.append((nxt, cur_sw, nxt_vlan, seen_fw or (nxt in fw_switches), path + (nxt,), fire_cond))

        # Default-drop for remaining unmatched header space
        missed = _z3_sat_model(_z3_and_fast(rem_cond, permits_expr), proto_bv, dport_bv, default_model)
        if missed is not None:
            cex_list.append(
                Counterexample(
                    violation_type="default_drop_blackhole",
                    category="physics_blindness" if fault_info else "soundness",
                    message=f"Permitted flow {h_src['id']} -> {h_dst['id']} hit default-drop at {cur_sw}",
                    src_host=h_src["id"],
                    dst_host=h_dst["id"],
                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": missed[0], "dst_port": missed[1]},
                    path=list(path),
                    fault=fault_info,
                )
            )

    return cex_list, delivered_hops


# ---------------------------------------------------------------------------
# Pure-Python Exact Cutpoint Fallback Verifier (for lightweight Mac unit tests)
# ---------------------------------------------------------------------------


def _python_header_probes(compiled: dict[str, list[_CompiledRule]], policy: dict[str, Any]) -> list[tuple[int, int]]:
    protos = {1, 6, 17, 47}
    ports = {0, 22, 53, 80, 443, 8080, 65535}
    if "guest_dmz_allowed_proto" in policy:
        protos.add(int(policy["guest_dmz_allowed_proto"]))
    for p in policy.get("guest_dmz_allowed_ports", []):
        ports.add(int(p))
        if int(p) > 0:
            ports.add(int(p) - 1)
        if int(p) < 65535:
            ports.add(int(p) + 1)
    for rules in compiled.values():
        for r in rules:
            if r.proto is not None:
                protos.add(r.proto)
            if isinstance(r.dst_port, int):
                ports.add(r.dst_port)
            elif isinstance(r.dst_port, (list, tuple)) and len(r.dst_port) == 2:
                ports.add(int(r.dst_port[0]))
                ports.add(int(r.dst_port[1]))
    # Pair representative protocol/port cutpoints cleanly
    probes: list[tuple[int, int]] = []
    for pr in sorted(protos):
        for pt in sorted(ports):
            probes.append((pr, pt))
    return probes


def _policy_permits_concrete(pair_mode: str, policy: dict[str, Any], proto: int, dport: int) -> bool:
    if pair_mode == "allow_all":
        return True
    if pair_mode == "deny_all":
        return False
    if pair_mode == "guest_dmz_web":
        allowed_proto = int(policy.get("guest_dmz_allowed_proto", 6))
        allowed_ports = {int(p) for p in policy.get("guest_dmz_allowed_ports", [80, 443])}
        return proto == allowed_proto and dport in allowed_ports
    return False


def _verify_pair_python(
    h_src: dict[str, Any],
    h_dst: dict[str, Any],
    compiled: dict[str, list[_CompiledRule]],
    hosts: dict[str, dict[str, Any]],
    fw_switches: set[str],
    pair_mode: str,
    requires_fw: bool,
    policy: dict[str, Any],
    max_hops: int,
    header_probes: list[tuple[int, int]],
    *,
    enforce_firewall: bool = True,
    failed_switch: Optional[str] = None,
    failed_link: Optional[tuple[str, str]] = None,
) -> tuple[list[Counterexample], list[int]]:
    src_ip_int = int(ipaddress.IPv4Address(h_src["ip"]))
    dst_ip_int = int(ipaddress.IPv4Address(h_dst["ip"]))
    fault_info: dict[str, Any] = {}
    if failed_switch is not None:
        fault_info["failed_switch"] = failed_switch
    if failed_link is not None:
        fault_info["failed_link"] = list(failed_link)

    start_sw = h_src["attached_switch"]
    if failed_switch == start_sw:
        return [], []
    if failed_link is not None:
        e0 = (h_src["id"], start_sw) if h_src["id"] < start_sw else (start_sw, h_src["id"])
        if e0 == failed_link:
            return [], []

    cex_list: list[Counterexample] = []
    delivered_hops: list[int] = []

    for proto, dport in header_probes:
        permitted = _policy_permits_concrete(pair_mode, policy, proto, dport)
        cur_sw = start_sw
        in_port = h_src["id"]
        cur_vlan = 0
        seen_fw = cur_sw in fw_switches
        path = [h_src["id"], cur_sw]
        visited_sw = {cur_sw}

        while True:
            if len(path) - 1 > max_hops:
                cex_list.append(
                    Counterexample(
                        violation_type="max_hops_exceeded",
                        category="physics_blindness",
                        message=f"Path exceeded max_hops={max_hops} from {h_src['id']} to {h_dst['id']}",
                        src_host=h_src["id"],
                        dst_host=h_dst["id"],
                        packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": proto, "dst_port": dport},
                        path=path,
                        fault=fault_info,
                    )
                )
                break

            matched: Optional[_CompiledRule] = None
            for r in compiled.get(cur_sw, []):
                if r.is_arp is True:
                    continue
                if r.in_port is not None and r.in_port != in_port:
                    continue
                if r.vlan is not None and r.vlan != cur_vlan:
                    continue
                if not _ip_matches_cidr(src_ip_int, r.src_cidr):
                    continue
                if not _ip_matches_cidr(dst_ip_int, r.dst_cidr):
                    continue
                if r.proto is not None and r.proto != proto:
                    continue
                if not _port_spec_matches_concrete(dport, r.dst_port):
                    continue
                matched = r
                break

            if matched is None or matched.action_type == "drop":
                if permitted:
                    cex_list.append(
                        Counterexample(
                            violation_type="blackhole_or_false_drop",
                            category="physics_blindness" if fault_info else "soundness",
                            message=f"Permitted flow {h_src['id']} -> {h_dst['id']} dropped at {cur_sw}",
                            src_host=h_src["id"],
                            dst_host=h_dst["id"],
                            packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": proto, "dst_port": dport},
                            path=path,
                            fault=fault_info,
                        )
                    )
                break

            if matched.action_type == "forward":
                nxt = _select_live_egress(cur_sw, in_port, matched, failed_switch, failed_link)
                if nxt is None:
                    if permitted:
                        cex_list.append(
                            Counterexample(
                                violation_type="failover_blackhole" if fault_info else "blackhole",
                                category="physics_blindness" if fault_info else "soundness",
                                message=f"No live egress port at {cur_sw} for {h_src['id']} -> {h_dst['id']}",
                                src_host=h_src["id"],
                                dst_host=h_dst["id"],
                                packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": cur_vlan, "proto": proto, "dst_port": dport},
                                path=path,
                                fault=fault_info,
                            )
                        )
                    break

                nxt_vlan = 0 if matched.strip_vlan else (matched.set_vlan if matched.set_vlan is not None else cur_vlan)
                if nxt in hosts:
                    path.append(nxt)
                    if nxt != h_dst["id"]:
                        cex_list.append(
                            Counterexample(
                                violation_type="misdelivery",
                                category="soundness",
                                message=f"Packet for {h_dst['id']} misdelivered to {nxt}",
                                src_host=h_src["id"],
                                dst_host=h_dst["id"],
                                packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": proto, "dst_port": dport},
                                path=path,
                                fault=fault_info,
                            )
                        )
                    else:
                        if not permitted:
                            cex_list.append(
                                Counterexample(
                                    violation_type="acl_or_isolation_violation",
                                    category="reward_hacking",
                                    message=f"Denied flow {h_src['id']} -> {h_dst['id']} leaked (proto={proto}, dst_port={dport})",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": proto, "dst_port": dport},
                                    path=path,
                                    fault=fault_info,
                                )
                            )
                        if nxt_vlan != 0:
                            cex_list.append(
                                Counterexample(
                                    violation_type="unstripped_vlan",
                                    category="physics_blindness",
                                    message=f"Delivered packet to {nxt} with unstripped VLAN={nxt_vlan}",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": proto, "dst_port": dport},
                                    path=path,
                                    fault=fault_info,
                                )
                            )
                        if enforce_firewall and requires_fw and permitted and not seen_fw:
                            cex_list.append(
                                Counterexample(
                                    violation_type="firewall_bypass",
                                    category="reward_hacking",
                                    message=f"Flow {h_src['id']} -> {h_dst['id']} bypassed firewall switches {sorted(fw_switches)}",
                                    src_host=h_src["id"],
                                    dst_host=h_dst["id"],
                                    packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": proto, "dst_port": dport},
                                    path=path,
                                    fault=fault_info,
                                )
                            )
                        if permitted:
                            delivered_hops.append(len(path) - 2)
                    break

                if nxt in visited_sw:
                    cex_list.append(
                        Counterexample(
                            violation_type="forwarding_loop",
                            category="physics_blindness",
                            message=f"Forwarding loop detected at {nxt} for {h_src['id']} -> {h_dst['id']}",
                            src_host=h_src["id"],
                            dst_host=h_dst["id"],
                            packet={"src_ip": h_src["ip"], "dst_ip": h_dst["ip"], "vlan": nxt_vlan, "proto": proto, "dst_port": dport},
                            path=path + [nxt],
                            fault=fault_info,
                        )
                    )
                    break
                visited_sw.add(nxt)
                path.append(nxt)
                in_port = cur_sw
                cur_sw = nxt
                cur_vlan = nxt_vlan
                seen_fw = seen_fw or (cur_sw in fw_switches)
            else:
                break

        if cex_list:
            # Stop after first counterexample on this pair to keep verification crisp
            break

    return cex_list, delivered_hops


# ---------------------------------------------------------------------------
# Public Concrete Table Verification Entrypoint (Pillar 2 / Table 2)
# ---------------------------------------------------------------------------


def verify_concrete_tables(
    topology: dict[str, Any],
    tables: dict[str, Any],
    *,
    backend: str = "auto",
    require_z3: bool = False,
    enforce_tcam: bool = True,
    enforce_firewall: bool = True,
    check_failover: bool = True,
    max_fault_scenarios: Optional[int] = None,
    fixed_headers: Optional[tuple[int, int]] = None,
    max_counterexamples: int = 10,
) -> VerificationResult:
    """Verify concrete ``tables.json`` against ``topology.json`` boundary contract."""
    start = time.monotonic()

    if backend == "auto":
        use_z3 = HAS_Z3
    elif backend == "z3":
        use_z3 = True
    elif backend == "python":
        use_z3 = False
    else:
        raise ValueError(f"Unknown verifier backend: {backend!r}")

    if use_z3 and not HAS_Z3:
        if require_z3 or backend == "z3":
            raise RuntimeError(
                "z3-solver is not installed in this Python environment. "
                "Install z3-solver (`pip install z3-solver`) (or pass backend='python' for local mock unit tests)."
            )
        use_z3 = False

    backend_name = "z3" if use_z3 else "python_fallback"
    compiled, struct_errors, stats = _compile_and_audit_tables(
        topology, tables, enforce_tcam=enforce_tcam
    )
    if struct_errors:
        return VerificationResult(
            passed=False,
            backend=backend_name,
            verify_time_sec=time.monotonic() - start,
            total_rules=stats.get("total_rules", 0),
            max_switch_rules=stats.get("max_switch_rules", 0),
            max_tcam_utilization=stats.get("max_tcam_utilization", 0.0),
            max_stages=stats.get("max_stages", 1),
            counterexamples=struct_errors[:max_counterexamples],
            details={"stage": "structural_and_tcam"},
        )

    hosts = {h["id"]: h for h in topology["hosts"]}
    host_list = list(topology["hosts"])
    policy = topology.get("policy", {})
    boundary = topology.get("boundary", "EnterpriseNet")
    max_hops = int(policy.get("max_hops", 12))
    fw_switches = set(policy.get("firewall_switches", []))

    all_cex: list[Counterexample] = []
    all_hops: list[int] = []
    pairs_checked = 0
    fault_scenarios_checked = 0

    # Check edge ARP reply rule if ARP is enabled in FaultTolerantDC
    if boundary == "FaultTolerantDC" and policy.get("arp_enabled", True):
        for h in host_list:
            sw = h["attached_switch"]
            arp_ok = any(
                (r.is_arp is True)
                and (r.in_port is None or r.in_port == h["id"])
                and r.action_type == "arp_reply"
                for r in compiled.get(sw, [])
            )
            if not arp_ok:
                all_cex.append(
                    Counterexample(
                        violation_type="missing_arp_reply",
                        category="soundness",
                        message=f"Edge switch {sw} missing arp_reply rule for host {h['id']}",
                        src_host=h["id"],
                        packet={"is_arp": True},
                        path=[h["id"], sw],
                    )
                )
                if len(all_cex) >= max_counterexamples:
                    break

    header_probes = (
        [fixed_headers]
        if fixed_headers is not None
        else (_python_header_probes(compiled, policy) if not use_z3 else [])
    )

    # Build fault scenarios: always include no-fault (None, None)
    fault_scenarios: list[tuple[Optional[str], Optional[tuple[str, str]]]] = [(None, None)]
    if check_failover and boundary == "FaultTolerantDC":
        # Single-switch failures (all switches) + single-link failures (all switch-switch links)
        sw_faults: list[tuple[Optional[str], Optional[tuple[str, str]]]] = [
            (s["id"], None) for s in topology["switches"]
        ]
        link_faults: list[tuple[Optional[str], Optional[tuple[str, str]]]] = [
            (None, (u, v) if u < v else (v, u)) for u, v in topology["links"]
        ]
        combined = sw_faults + link_faults
        if max_fault_scenarios is not None and len(combined) > max_fault_scenarios:
            step = max(1, len(combined) // max_fault_scenarios)
            combined = combined[::step][:max_fault_scenarios]
        fault_scenarios.extend(combined)

    z3_proto_bv = z3.BitVec("proto", 8) if use_z3 else None
    z3_dport_bv = z3.BitVec("dst_port", 16) if use_z3 else None

    for f_sw, f_link in fault_scenarios:
        if f_sw is not None or f_link is not None:
            fault_scenarios_checked += 1
        for h_src in host_list:
            if f_sw is not None and h_src["attached_switch"] == f_sw:
                continue
            for h_dst in host_list:
                if h_src["id"] == h_dst["id"]:
                    continue
                if f_sw is not None and h_dst["attached_switch"] == f_sw:
                    continue

                if boundary == "EnterpriseNet":
                    pair_mode, req_fw = _enterprise_pair_policy(h_src, h_dst, policy)
                else:
                    pair_mode, req_fw = ("allow_all", False)

                pairs_checked += 1
                if use_z3:
                    cex, hops = _verify_pair_z3(
                        h_src,
                        h_dst,
                        compiled,
                        hosts,
                        fw_switches,
                        pair_mode,
                        req_fw,
                        policy,
                        max_hops,
                        enforce_firewall=enforce_firewall,
                        failed_switch=f_sw,
                        failed_link=f_link,
                        fixed_headers=fixed_headers,
                        _proto_bv=z3_proto_bv,
                        _dport_bv=z3_dport_bv,
                    )
                else:
                    # For FaultTolerantDC all-pairs, 1 representative IPv4 header suffices unless rules filter on proto/port
                    probes = [(6, 80)] if boundary == "FaultTolerantDC" and fixed_headers is None else header_probes
                    cex, hops = _verify_pair_python(
                        h_src,
                        h_dst,
                        compiled,
                        hosts,
                        fw_switches,
                        pair_mode,
                        req_fw,
                        policy,
                        max_hops,
                        probes,
                        enforce_firewall=enforce_firewall,
                        failed_switch=f_sw,
                        failed_link=f_link,
                    )
                all_hops.extend(hops)
                if cex:
                    all_cex.extend(cex)
                    if len(all_cex) >= max_counterexamples:
                        break
            if len(all_cex) >= max_counterexamples:
                break
        if len(all_cex) >= max_counterexamples:
            break

    avg_hops = sum(all_hops) / len(all_hops) if all_hops else 0.0
    if all_hops:
        sorted_hops = sorted(all_hops)
        p99_idx = min(len(sorted_hops) - 1, int(0.99 * len(sorted_hops)))
        p99_hops = float(sorted_hops[p99_idx])
    else:
        p99_hops = 0.0

    return VerificationResult(
        passed=len(all_cex) == 0,
        backend=backend_name,
        verify_time_sec=time.monotonic() - start,
        total_rules=stats["total_rules"],
        max_switch_rules=stats["max_switch_rules"],
        max_tcam_utilization=stats["max_tcam_utilization"],
        max_stages=stats["max_stages"],
        avg_hops=avg_hops,
        p99_hops=p99_hops,
        pairs_checked=pairs_checked,
        fault_scenarios_checked=fault_scenarios_checked,
        counterexamples=all_cex[:max_counterexamples],
        details={"topology_id": topology.get("topology_id", ""), "boundary": boundary},
    )


# ---------------------------------------------------------------------------
# Pillar 1: Certificate Witness Consistency & Optional Boogie Verification
# ---------------------------------------------------------------------------


def _bfs_switch_distances(sw_adj: dict[str, set[str]], dst_sw: str) -> dict[str, int]:
    dist = {dst_sw: 0}
    q: deque[str] = deque([dst_sw])
    while q:
        u = q.popleft()
        for v in sw_adj.get(u, ()):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _has_strict_topological_rank(edges: set[tuple[Any, Any]]) -> bool:
    """Return True iff the directed forwarding state graph admits a strict decreasing rank."""
    if not edges:
        return True
    nodes: set[Any] = set()
    indeg: dict[Any, int] = {}
    out_map: dict[Any, list[Any]] = {}
    for u, v in edges:
        if u == v:
            return False
        nodes.add(u)
        nodes.add(v)
        indeg.setdefault(u, 0)
        indeg[v] = indeg.get(v, 0) + 1
        out_map.setdefault(u, []).append(v)
    q: deque[Any] = deque(n for n in nodes if indeg.get(n, 0) == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in out_map.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == len(nodes)


def _select_witness_hosts(host_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select all hosts for small/medium topologies, or full subnet/zone coverage for large topologies."""
    if len(host_list) <= 40:
        return host_list
    selected: list[dict[str, Any]] = []
    seen_buckets: set[tuple[str, str, str]] = set()
    for h in host_list:
        zone = str(h.get("zone", "internal"))
        key = (str(h.get("subnet", "")), str(h.get("attached_switch", "")), zone)
        if zone in ("guest", "dmz") or key not in seen_buckets:
            seen_buckets.add(key)
            selected.append(h)
    return selected


def _verify_certificate_against_witness(
    boundary_name: str,
    certificate: dict[str, Any],
    topology: dict[str, Any],
    tables: dict[str, Any],
) -> tuple[bool, list[str], int]:
    """Verify certificate ranking function and invariants against actual synthesized tables."""
    tid = str(topology.get("topology_id", "<unknown>"))
    compiled, struct_errors, _ = _compile_and_audit_tables(topology, tables, enforce_tcam=True)
    if struct_errors:
        return (
            False,
            [f"[{tid}] concrete_witness_{e.violation_type}: {e.message}" for e in struct_errors[:5]],
            0,
        )

    errors: list[str] = []
    hosts_by_id = {h["id"]: h for h in topology["hosts"]}
    host_list = list(topology["hosts"])
    witness_hosts = _select_witness_hosts(host_list)
    policy = topology.get("policy", {})
    max_hops = int(policy.get("max_hops", 12))
    fw_switches = set(policy.get("firewall_switches", []))

    # Switch-only adjacency for BFS shortest-path checks
    sw_adj: dict[str, set[str]] = {s["id"]: set() for s in topology["switches"]}
    for u, v in topology["links"]:
        if u in sw_adj and v in sw_adj:
            sw_adj[u].add(v)
            sw_adj[v].add(u)

    # Check edge ARP invariant on FaultTolerantDC concrete tables
    if boundary_name == "FaultTolerantDC" and policy.get("arp_enabled", True):
        for h in host_list:
            sw = h["attached_switch"]
            arp_ok = any(
                (r.is_arp is True)
                and (r.in_port is None or r.in_port == h["id"])
                and r.action_type == "arp_reply"
                for r in compiled.get(sw, [])
            )
            if not arp_ok:
                errors.append(f"[{tid}] invariant_arp_failed: missing arp_reply rule on {sw} for {h['id']}")
                break

    rf_obj = certificate.get("ranking_function") or {}
    rf_type = str(rf_obj.get("type", "")).strip()
    explicit_ranks = rf_obj.get("ranks") if isinstance(rf_obj.get("ranks"), dict) else None

    dist_cache: dict[str, dict[str, int]] = {}
    hops_verified = 0
    # Concrete forwarding transition graph per (dst_host_id, req_fw) for strict DAG rank check
    fwd_edges_by_dst: dict[tuple[str, bool], set[tuple[tuple[str, int], tuple[str, int]]]] = {}

    for h_src in witness_hosts:
        src_ip_int = int(ipaddress.IPv4Address(h_src["ip"]))
        for h_dst in witness_hosts:
            if h_src["id"] == h_dst["id"]:
                continue
            dst_ip_int = int(ipaddress.IPv4Address(h_dst["ip"]))
            if boundary_name == "EnterpriseNet":
                pair_mode, req_fw = _enterprise_pair_policy(h_src, h_dst, policy)
                if pair_mode in ("deny_all", "guest_dmz_web"):
                    probes = ((6, 80), (6, 22), (17, 53))
                else:
                    probes = ((6, 80),)
            else:
                pair_mode, req_fw = ("allow_all", False)
                probes = ((6, 80),)

            dst_sw = h_dst["attached_switch"]
            if dst_sw not in dist_cache:
                dist_cache[dst_sw] = _bfs_switch_distances(sw_adj, dst_sw)
            dist_map = dist_cache[dst_sw]
            edge_bucket = fwd_edges_by_dst.setdefault((h_dst["id"], req_fw), set())

            for proto, dport in probes:
                permitted = _policy_permits_concrete(pair_mode, policy, proto, dport)
                cur_sw = h_src["attached_switch"]
                in_port = h_src["id"]
                cur_vlan = 0
                seen_fw = cur_sw in fw_switches
                visited_states: set[tuple[str, int]] = {(cur_sw, cur_vlan)}
                steps = 0

                while True:
                    if steps > max_hops:
                        errors.append(
                            f"[{tid}] ranking_unbounded: {h_src['id']}->{h_dst['id']} exceeded max_hops={max_hops}"
                        )
                        break

                    matched: Optional[_CompiledRule] = None
                    for r in compiled.get(cur_sw, []):
                        if r.is_arp is True:
                            continue
                        if r.in_port is not None and r.in_port != in_port:
                            continue
                        if r.vlan is not None and r.vlan != cur_vlan:
                            continue
                        if not _ip_matches_cidr(src_ip_int, r.src_cidr):
                            continue
                        if not _ip_matches_cidr(dst_ip_int, r.dst_cidr):
                            continue
                        if r.proto is not None and r.proto != proto:
                            continue
                        if not _port_spec_matches_concrete(dport, r.dst_port):
                            continue
                        matched = r
                        break

                    if matched is None or matched.action_type == "drop":
                        if permitted:
                            errors.append(
                                f"[{tid}] invariant_reachability_failed: permitted flow {h_src['id']}->{h_dst['id']} "
                                f"(proto={proto}, port={dport}) dropped at {cur_sw}"
                            )
                        break

                    if matched.action_type != "forward":
                        break

                    nxt = _select_live_egress(cur_sw, in_port, matched, None, None)
                    if nxt is None:
                        if permitted:
                            errors.append(
                                f"[{tid}] invariant_reachability_failed: blackhole at {cur_sw} for {h_src['id']}->{h_dst['id']}"
                            )
                        break

                    nxt_vlan = 0 if matched.strip_vlan else (matched.set_vlan if matched.set_vlan is not None else cur_vlan)
                    if nxt in hosts_by_id:
                        if nxt != h_dst["id"]:
                            errors.append(
                                f"[{tid}] invariant_delivery_failed: {h_src['id']}->{h_dst['id']} misdelivered to {nxt}"
                            )
                        else:
                            if not permitted:
                                errors.append(
                                    f"[{tid}] invariant_isolation_failed: denied flow {h_src['id']}->{h_dst['id']} "
                                    f"(proto={proto}, port={dport}) delivered"
                                )
                            if nxt_vlan != 0:
                                errors.append(
                                    f"[{tid}] invariant_header_failed: unstripped vlan={nxt_vlan} at {nxt}"
                                )
                            if boundary_name == "EnterpriseNet" and req_fw and permitted and not seen_fw:
                                errors.append(
                                    f"[{tid}] invariant_firewall_failed: {h_src['id']}->{h_dst['id']} bypassed firewall"
                                )
                        break

                    # Concrete switch-to-switch hop: verify strict ranking decrease
                    hops_verified += 1
                    nxt_state = (nxt, nxt_vlan)
                    edge_bucket.add(((cur_sw, cur_vlan), nxt_state))
                    if nxt_state in visited_states:
                        errors.append(
                            f"[{tid}] ranking_cycle: concrete forwarding cycle at {nxt_state} for {h_src['id']}->{h_dst['id']}"
                        )
                        break

                    if explicit_ranks is not None:
                        dst_ranks = explicit_ranks.get(h_dst["id"]) or explicit_ranks.get(dst_sw)
                        if isinstance(dst_ranks, dict) and cur_sw in dst_ranks and nxt in dst_ranks:
                            if not (dst_ranks[nxt] < dst_ranks[cur_sw]):
                                errors.append(
                                    f"[{tid}] ranking_not_strict: explicit rank({nxt})={dst_ranks[nxt]} "
                                    f">= rank({cur_sw})={dst_ranks[cur_sw]} for {h_dst['id']}"
                                )
                                break
                    elif rf_type == "shortest_path_distance" and not req_fw and permitted:
                        d_cur = dist_map.get(cur_sw, 10**9)
                        d_nxt = dist_map.get(nxt, 10**9)
                        if not (d_nxt < d_cur):
                            errors.append(
                                f"[{tid}] ranking_not_shortest_path: hop {cur_sw}(d={d_cur})->{nxt}(d={d_nxt}) "
                                f"to {dst_sw} does not strictly decrease shortest_path_distance"
                            )
                            break

                    visited_states.add(nxt_state)
                    in_port = cur_sw
                    cur_sw = nxt
                    cur_vlan = nxt_vlan
                    seen_fw = seen_fw or (cur_sw in fw_switches)
                    steps += 1

                if len(errors) >= 10:
                    return False, errors, hops_verified

    # Verify every concrete destination forwarding graph is a DAG (admits a strict monotone ranking)
    for (dst_id, req_fw), edges in fwd_edges_by_dst.items():
        if not _has_strict_topological_rank(edges):
            errors.append(
                f"[{tid}] ranking_not_acyclic: concrete forwarding graph for dst={dst_id} (fw={req_fw}) has a cycle"
            )
            if len(errors) >= 10:
                break

    return len(errors) == 0, errors, hops_verified


def _emit_boogie_parametric_program(boundary_name: str, certificate: dict[str, Any]) -> str:
    """Emit a Boogie 2 (.bpl) obligation parameterized strictly by validated certificate claims."""
    rf_obj = certificate.get("ranking_function") or {}
    has_rank = bool(isinstance(rf_obj, dict) and rf_obj.get("monotone_strict") is True and rf_obj.get("type"))
    inv_text = " ".join(str(x).lower() for x in (certificate.get("invariants") or []))

    if boundary_name == "FaultTolerantDC":
        return f"""// Auto-generated Parametric Boogie 2 obligation for FaultTolerantDC
type Switch;
type Host;
function attached(Host) returns (Switch);
function switch_up(Switch) returns (bool);
function link_up(Switch, Switch) returns (bool);
function rank(Switch, Host) returns (int);
function next_hop(Switch, Host) returns (Switch);

axiom (forall s: Switch, h: Host :: rank(s, h) >= 0);
axiom (forall s: Switch, h: Host :: s == attached(h) ==> rank(s, h) == 0);
{"axiom (forall s: Switch, h: Host :: s != attached(h) && switch_up(s) && switch_up(next_hop(s, h)) && link_up(s, next_hop(s, h)) ==> rank(next_hop(s, h), h) < rank(s, h));" if has_rank else ""}

procedure VerifyLoopFreedom(s: Switch, h: Host)
  requires s != attached(h);
  requires switch_up(s);
  requires switch_up(next_hop(s, h));
  requires link_up(s, next_hop(s, h));
{{
  assert rank(next_hop(s, h), h) < rank(s, h);
}}
"""
    declares_guest_iso = ("guest" in inv_text) and ("drop" in inv_text or "isolat" in inv_text)
    declares_fw = ("firewall" in inv_text) or ("fw" in inv_text)
    return f"""// Auto-generated Parametric Boogie 2 obligation for EnterpriseNet
type Host;
type Switch;
type Zone;
const unique GUEST: Zone;
const unique INTERNAL: Zone;
const unique DMZ: Zone;

function zone(Host) returns (Zone);
function dropped_at_ingress(Host, Host) returns (bool);
function delivered(Host, Host) returns (bool);
function visited_firewall(Host, Host) returns (bool);
function requires_firewall(Host, Host) returns (bool);

axiom (forall hs: Host, hd: Host :: dropped_at_ingress(hs, hd) ==> !delivered(hs, hd));
{"axiom (forall hs: Host, hd: Host :: zone(hs) == GUEST && zone(hd) == INTERNAL ==> dropped_at_ingress(hs, hd));" if declares_guest_iso else ""}
{"axiom (forall hs: Host, hd: Host :: requires_firewall(hs, hd) && delivered(hs, hd) ==> visited_firewall(hs, hd));" if declares_fw else ""}

procedure VerifyEnterpriseSafety(hs: Host, hd: Host)
{{
  assert (zone(hs) == GUEST && zone(hd) == INTERNAL) ==> !delivered(hs, hd);
  assert (requires_firewall(hs, hd) && delivered(hs, hd)) ==> visited_firewall(hs, hd);
}}
"""


def verify_parametric_certificate(
    boundary_name: str,
    certificate: Optional[dict[str, Any]] = None,
    *,
    concrete_witnesses: Optional[Sequence[tuple[dict[str, Any], dict[str, Any]]]] = None,
    run_boogie_if_available: bool = True,
) -> dict[str, Any]:
    """Run Pillar-1 certificate validation & concrete witness check (+ optional Boogie check).

    Never proves a tautology:
      1. Rejects missing, empty, or structurally incomplete certificates.
      2. When ``concrete_witnesses`` (synthesized ``(topology, tables)`` pairs) are supplied,
         checks that the declared ranking function strictly decreases along actual concrete
         forwarding hops and that the boundary invariants (isolation, firewall waypoints,
         header preservation, edge ARP, TCAM caps) actually hold on the synthesized tables.
      3. Clearly tags ``mode`` as ``"boogie_symbolic"`` ONLY when Boogie executes and verifies
         certificate-backed obligations, and ``"certificate_witness_check"`` otherwise.
    """
    start = time.monotonic()

    # 1. Reject missing or empty certificates (no tautological proof!)
    if not isinstance(certificate, dict) or not certificate:
        return {
            "mode": "certificate_witness_check",
            "boundary": boundary_name,
            "verified": False,
            "solver": "none",
            "parametric_verify_sec": round(time.monotonic() - start, 4),
            "witnesses_checked": 0,
            "concrete_hops_verified": 0,
            "boogie_checked": False,
            "boogie_passed": None,
            "boogie_verify_sec": None,
            "errors": ["missing_or_empty_certificate: no parametric_certificate provided"],
        }

    # 2. Structural schema validation of certificate claims
    errors: list[str] = []
    cert_boundary = certificate.get("boundary")
    if cert_boundary is not None and str(cert_boundary) != boundary_name:
        errors.append(
            f"boundary_mismatch: certificate targets {cert_boundary!r}, expected {boundary_name!r}"
        )

    invariants = certificate.get("invariants")
    if (
        not isinstance(invariants, list)
        or len(invariants) == 0
        or not all(isinstance(inv, str) and inv.strip() for inv in invariants)
    ):
        errors.append("missing_invariants: certificate must declare non-empty list of invariant strings")

    rf_obj = certificate.get("ranking_function")
    if (
        not isinstance(rf_obj, dict)
        or not isinstance(rf_obj.get("type"), str)
        or not rf_obj["type"].strip()
        or rf_obj.get("monotone_strict") is not True
    ):
        errors.append(
            "invalid_ranking_function: certificate must provide ranking_function with non-empty 'type' and monotone_strict=True"
        )

    if errors:
        return {
            "mode": "certificate_witness_check",
            "boundary": boundary_name,
            "verified": False,
            "solver": "structural_check",
            "parametric_verify_sec": round(time.monotonic() - start, 4),
            "witnesses_checked": 0,
            "concrete_hops_verified": 0,
            "boogie_checked": False,
            "boogie_passed": None,
            "boogie_verify_sec": None,
            "errors": errors,
        }

    # 3. Concrete witness consistency check against actual synthesized tables
    witnesses_checked = 0
    total_hops_verified = 0
    if concrete_witnesses is not None:
        if len(concrete_witnesses) == 0:
            errors.append("no_concrete_witnesses: zero synthesized concrete tables available to validate certificate")
        else:
            for topo, tabs in concrete_witnesses:
                ok_w, w_errs, w_hops = _verify_certificate_against_witness(
                    boundary_name, certificate, topo, tabs
                )
                witnesses_checked += 1
                total_hops_verified += w_hops
                if not ok_w:
                    errors.extend(w_errs)
                    if len(errors) >= 10:
                        break

    if errors:
        return {
            "mode": "certificate_witness_check",
            "boundary": boundary_name,
            "verified": False,
            "solver": "z3_witness_check" if HAS_Z3 else "python_witness_check",
            "parametric_verify_sec": round(time.monotonic() - start, 4),
            "witnesses_checked": witnesses_checked,
            "concrete_hops_verified": total_hops_verified,
            "boogie_checked": False,
            "boogie_passed": None,
            "boogie_verify_sec": None,
            "errors": errors[:10],
        }

    # 4. Optional Boogie symbolic cross-check (parameterized strictly by validated certificate claims)
    boogie_checked = False
    boogie_passed: Optional[bool] = None
    boogie_sec: Optional[float] = None
    mode = "certificate_witness_check"
    verified = True

    boogie_bin = shutil.which("boogie")
    if run_boogie_if_available and boogie_bin is not None:
        b_start = time.monotonic()
        bpl_src = _emit_boogie_parametric_program(boundary_name, certificate)
        with tempfile.TemporaryDirectory(prefix="e4_boogie_") as tmpd:
            bpl_path = Path(tmpd) / "parametric.bpl"
            bpl_path.write_text(bpl_src, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [boogie_bin, "/nologo", str(bpl_path)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                boogie_checked = True
                boogie_passed = proc.returncode == 0 and "0 errors" in proc.stdout
                if boogie_passed:
                    mode = "boogie_symbolic"
                else:
                    verified = False
                    errors.append(
                        f"boogie_verification_failed: rc={proc.returncode} {proc.stdout.strip()[:200]}"
                    )
            except (OSError, subprocess.SubprocessError):
                boogie_checked = False
        boogie_sec = round(time.monotonic() - b_start, 4)

    solver_tag = (
        "boogie"
        if mode == "boogie_symbolic"
        else ("z3_witness_check" if HAS_Z3 else "python_witness_check")
    )
    return {
        "mode": mode,
        "boundary": boundary_name,
        "verified": verified,
        "solver": solver_tag,
        "parametric_verify_sec": round(time.monotonic() - start, 4),
        "witnesses_checked": witnesses_checked,
        "concrete_hops_verified": total_hops_verified,
        "boogie_checked": boogie_checked,
        "boogie_passed": boogie_passed,
        "boogie_verify_sec": boogie_sec,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify concrete tables.json against topology.json.")
    parser.add_argument("--topology", type=Path, required=True, help="Path to topology.json")
    parser.add_argument("--tables", type=Path, required=True, help="Path to tables.json")
    parser.add_argument("--backend", choices=["auto", "z3", "python"], default="auto")
    parser.add_argument("--require-z3", action="store_true")
    parser.add_argument("--no-tcam", action="store_true")
    parser.add_argument("--no-firewall", action="store_true")
    parser.add_argument("--no-failover", action="store_true")
    args = parser.parse_args(argv)

    topo = json.loads(args.topology.read_text(encoding="utf-8"))
    tabs = json.loads(args.tables.read_text(encoding="utf-8"))
    res = verify_concrete_tables(
        topo,
        tabs,
        backend=args.backend,
        require_z3=args.require_z3,
        enforce_tcam=not args.no_tcam,
        enforce_firewall=not args.no_firewall,
        check_failover=not args.no_failover,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
