"""Python 3 Multi-Path Fault-Tolerant Datacenter Topology Generator (k = 4, 6, 8).

Constructs a 2-vertex-connected multi-path datacenter physical graph (asymmetric
wiring across non-edge switch groups) and emits an **exterior-only** canonical
``topology.json`` with opaque switch IDs (``sw_0 .. sw_{M-1}``) and generic
``switch_up(s)`` / ``link_up(u, v)`` single-fault scenarios.

ZERO internal switch-tier roles or routing-algorithm hints are exported in the
generated ``topology.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def generate_f10_topology(k: int = 4, seed: int = 204) -> dict[str, Any]:
    """Generate a deterministic multi-path datacenter topology for even radix ``k`` >= 4."""
    if k < 4 or k % 2 != 0:
        raise ValueError(f"FaultTolerantDC topology requires an even k >= 4, got {k}")

    half = k // 2
    rng = random.Random(seed)

    # Internal node labels (used ONLY during graph construction, never leaked into output)
    edge_nodes = [(g, e) for g in range(k) for e in range(half)]
    mid_nodes = [(g, m) for g in range(k) for m in range(half)]
    top_nodes = [(r, c) for r in range(half) for c in range(half)]

    internal_nodes: list[tuple[str, tuple[int, int]]] = (
        [("e", x) for x in edge_nodes]
        + [("m", x) for x in mid_nodes]
        + [("t", x) for x in top_nodes]
    )

    # Map internal nodes to opaque generic switch IDs sw_0..sw_{M-1}
    indices = list(range(len(internal_nodes)))
    rng.shuffle(indices)
    node_to_id: dict[tuple[str, tuple[int, int]], str] = {
        node: f"sw_{idx}" for node, idx in zip(internal_nodes, indices)
    }

    links_set: set[tuple[str, str]] = set()

    def add_link(a: tuple[str, tuple[int, int]], b: tuple[str, tuple[int, int]]) -> None:
        u = node_to_id[a]
        v = node_to_id[b]
        if u == v:
            return
        x, y = (u, v) if u < v else (v, u)
        links_set.add((x, y))

    # Group-local complete bipartite links between edge and middle switches
    for g in range(k):
        for e in range(half):
            for m in range(half):
                add_link(("e", (g, e)), ("m", (g, m)))

    # Asymmetric multi-path wiring between middle and top switches (F10 physical wiring)
    for g in range(k):
        for m in range(half):
            for j in range(half):
                if g % 2 == 0:
                    add_link(("m", (g, m)), ("t", (m, j)))
                else:
                    add_link(("m", (g, m)), ("t", (j, m)))

    num_hosts = len(edge_nodes)
    # TCAM cap scales O(H) so destination-prefix failover tables fit easily,
    # while O(H^2) pairwise tables overflow at k=6, 8.
    tcam_cap = max(64, 4 * num_hosts + 32)

    switches = [
        {"id": f"sw_{i}", "tcam_cap": tcam_cap, "is_firewall": False}
        for i in range(len(internal_nodes))
    ]

    hosts: list[dict[str, Any]] = []
    for h_idx, e_coord in enumerate(edge_nodes):
        sw_id = node_to_id[("e", e_coord)]
        hosts.append(
            {
                "id": f"h_{h_idx}",
                "ip": f"10.100.{h_idx}.1",
                "subnet": f"10.100.{h_idx}.0/24",
                "mac": f"02:dc:00:00:{h_idx // 256:02x}:{h_idx % 256:02x}",
                "zone": "dc",
                "attached_switch": sw_id,
            }
        )

    links = [[u, v] for u, v in sorted(links_set)]

    return {
        "schema_version": "1.0",
        "topology_id": f"dc_k{k}_seed{seed}",
        "boundary": "FaultTolerantDC",
        "params": {"k": k, "seed": seed},
        "switches": switches,
        "hosts": sorted(hosts, key=lambda h: h["id"]),
        "links": links,
        "policy": {
            "type": "fault_tolerant_dc",
            "reachability": "all_pairs",
            "arp_enabled": True,
            "fault_model": "single_switch_or_link",
            "max_hops": 10,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate FaultTolerantDC topology.json (k=4,6,8).")
    parser.add_argument("--k", type=int, default=4, help="Even datacenter degree k >= 4 (default: 4).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 200 + k).")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON file path.")
    args = parser.parse_args(argv)

    seed = args.seed if args.seed is not None else (200 + args.k)
    topo = generate_f10_topology(k=args.k, seed=seed)
    payload = json.dumps(topo, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
