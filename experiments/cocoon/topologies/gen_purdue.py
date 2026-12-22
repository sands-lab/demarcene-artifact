"""Python 3 Purdue Multi-Campus Enterprise Topology Generator (n = 2..40).

Clean Python 3 port of Cocoon's Purdue/Waxman enterprise benchmark generator,
emitting canonical exterior-only ``topology.json`` snapshots with:
  - ``n`` campus sites (internal hosts + periodic guest hosts)
  - Core backbone + deterministic Waxman-style inter-campus shortcut links
  - Dedicated firewall switches (``is_firewall: true``) guarding DMZ and sensitive cross-campus flows
  - Explicit per-switch ``tcam_cap`` limits (enforcing ``rule_count(s) <= TCAM_cap(s)``)
  - Exterior security policy (guest-to-internal isolation, DMZ web-only guest access,
    firewall-waypoint pairs, and ACL-denied subnet pairs)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


def _waxman_prob(dist: float, max_dist: float, alpha: float = 0.45, beta: float = 0.35) -> float:
    if max_dist <= 0:
        return 0.0
    return beta * math.exp(-dist / (alpha * max_dist))


def generate_purdue_topology(n: int = 4, seed: int = 104) -> dict[str, Any]:
    """Generate a deterministic Purdue enterprise topology for ``n`` campuses (2 <= n <= 40+)."""
    if n < 2:
        raise ValueError(f"Purdue topology requires n >= 2, got {n}")

    rng = random.Random(seed)

    switches: list[dict[str, Any]] = []
    hosts: list[dict[str, Any]] = []
    links_set: set[tuple[str, str]] = set()

    def add_link(u: str, v: str) -> None:
        if u == v:
            return
        a, b = (u, v) if u < v else (v, u)
        links_set.add((a, b))

    # TCAM budgets scale linearly O(n) so prefix-aggregated tables fit comfortably
    # while unaggregated O(H^2) pairwise host tables overflow at large n.
    edge_cap = max(64, 5 * n + 32)
    agg_cap = max(96, 6 * n + 48)
    core_cap = max(128, 8 * n + 64)

    # Core backbone & firewall + DMZ switches
    switches.append({"id": "core_0", "tcam_cap": core_cap, "is_firewall": False})
    switches.append({"id": "core_1", "tcam_cap": core_cap, "is_firewall": False})
    switches.append({"id": "fw_0", "tcam_cap": core_cap, "is_firewall": True})
    switches.append({"id": "fw_1", "tcam_cap": core_cap, "is_firewall": True})
    switches.append({"id": "dmz_sw", "tcam_cap": core_cap, "is_firewall": False})

    add_link("core_0", "core_1")
    for fw in ("fw_0", "fw_1"):
        add_link(fw, "core_0")
        add_link(fw, "core_1")
        add_link(fw, "dmz_sw")

    # DMZ hosts
    dmz_subnet = "192.168.100.0/24"
    for idx in range(2):
        hosts.append(
            {
                "id": f"h_dmz_{idx}",
                "ip": f"192.168.100.{idx + 1}",
                "subnet": dmz_subnet,
                "mac": f"02:dd:00:00:00:{idx + 1:02x}",
                "zone": "dmz",
                "attached_switch": "dmz_sw",
            }
        )

    # Campus coordinates for deterministic Waxman inter-campus shortcut links
    coords: list[tuple[float, float]] = [(rng.random(), rng.random()) for _ in range(n)]
    internal_subnets: list[str] = []
    guest_subnets: list[str] = []

    for i in range(n):
        agg_id = f"agg_{i}"
        edge_id = f"edge_{i}"
        switches.append({"id": agg_id, "tcam_cap": agg_cap, "is_firewall": False})
        switches.append({"id": edge_id, "tcam_cap": edge_cap, "is_firewall": False})

        add_link(edge_id, agg_id)
        add_link(agg_id, "core_0")
        add_link(agg_id, "core_1")

        int_subnet = f"10.{i}.0.0/16"
        internal_subnets.append(int_subnet)
        for j in range(2):
            hosts.append(
                {
                    "id": f"h_int_{i}_{j}",
                    "ip": f"10.{i}.0.{j + 1}",
                    "subnet": int_subnet,
                    "mac": f"02:aa:00:{i:02x}:00:{j + 1:02x}",
                    "zone": "internal",
                    "attached_switch": edge_id,
                }
            )

        # Guest subnet attached to every even-indexed campus
        if i % 2 == 0:
            g_subnet = f"172.16.{i}.0/24"
            guest_subnets.append(g_subnet)
            hosts.append(
                {
                    "id": f"h_guest_{i}",
                    "ip": f"172.16.{i}.1",
                    "subnet": g_subnet,
                    "mac": f"02:bb:00:{i:02x}:00:01",
                    "zone": "guest",
                    "attached_switch": edge_id,
                }
            )

    # Ring + Waxman inter-campus shortcuts (allow collapsed direct paths bypassing core)
    for i in range(n):
        add_link(f"agg_{i}", f"agg_{(i + 1) % n}")

    max_dist = math.sqrt(2.0)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            dx = coords[i][0] - coords[j][0]
            dy = coords[i][1] - coords[j][1]
            d = math.hypot(dx, dy)
            if rng.random() < _waxman_prob(d, max_dist) * (3.0 / max(3.0, n / 4.0)):
                add_link(f"agg_{i}", f"agg_{j}")

    # Deterministic O(n) exterior ACL-denied & firewall-required internal subnet pairs
    denied_subnet_pairs: list[list[str]] = []
    firewall_subnet_pairs: list[list[str]] = []
    used_pairs: set[tuple[str, str]] = set()

    if n >= 3:
        # Always include at least one cross-campus denied pair for ACL enforcement testing
        p_deny = (internal_subnets[0], internal_subnets[n - 1])
        denied_subnet_pairs.append([p_deny[0], p_deny[1]])
        used_pairs.add(p_deny)

    # Always include at least one cross-campus firewall-waypoint internal pair
    if n >= 2:
        p_fw = (internal_subnets[0], internal_subnets[1])
        if p_fw not in used_pairs:
            firewall_subnet_pairs.append([p_fw[0], p_fw[1]])
            used_pairs.add(p_fw)

    target_extra_denied = max(0, min(n // 2, 12) - len(denied_subnet_pairs))
    target_extra_fw = max(0, min(n // 2, 12) - len(firewall_subnet_pairs))

    all_ordered = [
        (internal_subnets[i], internal_subnets[j])
        for i in range(n)
        for j in range(n)
        if i != j and (internal_subnets[i], internal_subnets[j]) not in used_pairs
    ]
    rng.shuffle(all_ordered)
    for pair in all_ordered:
        if len(denied_subnet_pairs) < (1 if n >= 3 else 0) + target_extra_denied:
            denied_subnet_pairs.append([pair[0], pair[1]])
            used_pairs.add(pair)
        elif len(firewall_subnet_pairs) < 1 + target_extra_fw:
            firewall_subnet_pairs.append([pair[0], pair[1]])
            used_pairs.add(pair)
        else:
            break

    links = [[u, v] for u, v in sorted(links_set)]

    return {
        "schema_version": "1.0",
        "topology_id": f"purdue_n{n}_seed{seed}",
        "boundary": "EnterpriseNet",
        "params": {"n": n, "seed": seed},
        "switches": sorted(switches, key=lambda s: s["id"]),
        "hosts": sorted(hosts, key=lambda h: h["id"]),
        "links": links,
        "policy": {
            "type": "enterprise",
            "firewall_switches": ["fw_0", "fw_1"],
            "guest_internal_isolated": True,
            "guest_dmz_allowed_proto": 6,
            "guest_dmz_allowed_ports": [80, 443],
            "dmz_requires_firewall": True,
            "denied_subnet_pairs": sorted(denied_subnet_pairs),
            "firewall_subnet_pairs": sorted(firewall_subnet_pairs),
            "max_hops": 12,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Purdue Enterprise topology.json (n=2..40).")
    parser.add_argument("--n", type=int, default=4, help="Number of campuses/subnets (default: 4).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 100 + n).")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON file path.")
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else (100 + args.n)
    topo = generate_purdue_topology(n=args.n, seed=seed)
    payload = json.dumps(topo, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
