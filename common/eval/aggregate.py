"""Cross-experiment summary aggregator producing unified Markdown, LaTeX, and CSV tables.

Reads ``results/<exp>/<arm>/summary.json`` across E1-E5 and outputs an apples-to-apples
table covering Spec LoC, Impl LoC, layers collapsed, ``first_pass`` Tier-1, ``best_opt``
Tier-1, throughput/p99 vs. baseline, and synthesis cost.

CLI usage:
    python3 -m common.eval.aggregate --results-dir results [--md-out ...] [--tex-out ...]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence


@dataclass
class AggregatedRow:
    experiment: str
    arm: str
    model: str
    spec_loc: str
    impl_loc: str
    layers_collapsed: str
    first_pass_tier1: str
    best_opt_tier1: str
    perf_vs_baseline: str
    synth_cost: str
    goodhart_drift: bool = False


def _fmt_int(val: Any) -> str:
    if val is None or val == "":
        return "--"
    try:
        return f"{int(val):,}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_tier1(checkpoint_obj: Optional[dict[str, Any]], *, flag_drift: bool = False) -> str:
    if not isinstance(checkpoint_obj, dict) or not checkpoint_obj.get("found"):
        return "N/A"
    tier1 = checkpoint_obj.get("tier1")
    if not isinstance(tier1, dict):
        return "PENDING"
    passed = bool(tier1.get("passed"))
    metrics = tier1.get("metrics") or {}
    pass_rate = metrics.get("pass_rate")
    tax = tier1.get("failure_taxonomy") or []
    fclass = tier1.get("failure_class")

    if passed:
        if isinstance(pass_rate, (int, float)):
            return f"PASS ({pass_rate * 100:.0f}%)" if pass_rate <= 1.0 else f"PASS ({pass_rate:.1f}%)"
        return "PASS"

    tag = ""
    if tax:
        tag = f" [{','.join(str(t) for t in tax)}]"
    elif fclass and fclass != "none":
        tag = f" [{fclass}]"
    drift_mark = " *DRIFT*" if flag_drift else ""
    if isinstance(pass_rate, (int, float)):
        pct = pass_rate * 100 if pass_rate <= 1.0 else pass_rate
        return f"FAIL ({pct:.0f}%){tag}{drift_mark}"
    return f"FAIL{tag}{drift_mark}"


def _fmt_perf(summary: dict[str, Any]) -> str:
    best = summary.get("best_opt") or {}
    tier1 = best.get("tier1") if isinstance(best, dict) else None
    tier0 = best.get("tier0") if isinstance(best, dict) else None
    metrics: dict[str, Any] = {}
    if isinstance(tier0, dict) and isinstance(tier0.get("metrics"), dict):
        metrics.update(tier0["metrics"])
    if isinstance(tier1, dict) and isinstance(tier1.get("metrics"), dict):
        metrics.update(tier1["metrics"])

    parts: list[str] = []
    if metrics.get("throughput_vs_baseline") is not None:
        val = metrics["throughput_vs_baseline"]
        parts.append(f"{float(val):.2f}x tput" if isinstance(val, (int, float)) else str(val))
    elif metrics.get("throughput") is not None:
        parts.append(f"{metrics['throughput']} ops/s")

    if metrics.get("p99_vs_baseline") is not None:
        val = metrics["p99_vs_baseline"]
        parts.append(f"{float(val):.2f}x p99" if isinstance(val, (int, float)) else str(val))
    elif metrics.get("p99_ms") is not None:
        parts.append(f"p99={float(metrics['p99_ms']):.2f}ms")
    elif metrics.get("p99_us") is not None:
        parts.append(f"p99={float(metrics['p99_us']):.1f}us")

    if not parts:
        # Network / rule-synthesis metrics (e.g., E4 Cocoon: TCAM rule count & hop count)
        if metrics.get("rules_vs_baseline") is not None:
            val = metrics["rules_vs_baseline"]
            parts.append(
                f"{float(val):.2f}x rules" if isinstance(val, (int, float)) else str(val)
            )
        elif metrics.get("total_rules") is not None:
            parts.append(f"{int(metrics['total_rules'])} rules")

        if metrics.get("hops_vs_baseline") is not None:
            val = metrics["hops_vs_baseline"]
            parts.append(
                f"{float(val):.2f}x hops" if isinstance(val, (int, float)) else str(val)
            )
        elif metrics.get("avg_hops") is not None:
            parts.append(f"hops={float(metrics['avg_hops']):.2f}")
        elif metrics.get("max_tcam_utilization") is not None:
            parts.append(f"tcam={float(metrics['max_tcam_utilization']) * 100:.0f}%")

    if not parts:
        # Composable network interior metrics (e.g., E5 net-compose: stabilization, stretch, state)
        if metrics.get("stabilization_ticks") is not None:
            parts.append(f"stab={int(metrics['stabilization_ticks'])}t")
        if metrics.get("post_failure_stretch") is not None:
            parts.append(f"stretch={float(metrics['post_failure_stretch']):.2f}x")
        if metrics.get("max_switch_state_bytes") is not None:
            parts.append(f"state={int(metrics['max_switch_state_bytes'])}B")

    if not parts:
        return "--"
    return ", ".join(parts)


def _fmt_cost(summary: dict[str, Any]) -> str:
    totals = summary.get("totals") or {}
    iters = totals.get("iterations_total")
    cost = totals.get("cost_usd")
    toks = totals.get("tokens_total")
    parts: list[str] = []
    if iters is not None:
        parts.append(f"{int(iters)} it")
    if isinstance(cost, (int, float)):
        parts.append(f"${cost:.2f}")
    if isinstance(toks, (int, float)) and toks > 0:
        if toks >= 1_000_000:
            parts.append(f"{toks / 1_000_000:.2f}M tok")
        elif toks >= 1_000:
            parts.append(f"{toks / 1_000:.0f}K tok")
        else:
            parts.append(f"{int(toks)} tok")
    return " / ".join(parts) if parts else "--"


def load_summaries(results_dir: Path) -> list[dict[str, Any]]:
    """Discover and parse all ``summary.json`` files under ``results_dir``."""
    root = Path(results_dir)
    if not root.exists():
        return []
    summaries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("summary.json")):
        rel_parts = path.relative_to(root).parts
        if any(part.startswith("_") for part in rel_parts):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            data.setdefault("_source_path", str(path))
            summaries.append(data)
    summaries.sort(key=lambda s: (str(s.get("experiment", "")), str(s.get("arm", ""))))
    return summaries


def build_rows(summaries: Sequence[dict[str, Any]]) -> list[AggregatedRow]:
    rows: list[AggregatedRow] = []
    for s in summaries:
        footprint = s.get("footprint") or {}
        goodhart = bool(s.get("goodhart_drift_detected"))
        rows.append(
            AggregatedRow(
                experiment=str(s.get("experiment", "?")),
                arm=str(s.get("arm", "?")),
                model=str(s.get("model", "?")),
                spec_loc=_fmt_int(footprint.get("spec_loc")),
                impl_loc=_fmt_int(footprint.get("impl_loc")),
                layers_collapsed=_fmt_int(footprint.get("layers_collapsed")),
                first_pass_tier1=_fmt_tier1(s.get("first_pass")),
                best_opt_tier1=_fmt_tier1(s.get("best_opt"), flag_drift=goodhart),
                perf_vs_baseline=_fmt_perf(s),
                synth_cost=_fmt_cost(s),
                goodhart_drift=goodhart,
            )
        )
    return rows


HEADERS = [
    "Experiment",
    "Arm",
    "Spec LoC",
    "Impl LoC",
    "Layers Collapsed",
    "first_pass Tier-1",
    "best_opt Tier-1",
    "Throughput / p99 vs. Base",
    "Synthesis Cost",
]


def _row_values(r: AggregatedRow) -> list[str]:
    return [
        r.experiment,
        r.arm,
        r.spec_loc,
        r.impl_loc,
        r.layers_collapsed,
        r.first_pass_tier1,
        r.best_opt_tier1,
        r.perf_vs_baseline,
        r.synth_cost,
    ]


def render_markdown(rows: Sequence[AggregatedRow]) -> str:
    lines = [
        "| " + " | ".join(HEADERS) + " |",
        "| " + " | ".join(["---"] * len(HEADERS)) + " |",
    ]
    for r in rows:
        vals = [v.replace("|", "\\|") for v in _row_values(r)]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _tex_escape(text: str) -> str:
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def render_latex(
    rows: Sequence[AggregatedRow],
    *,
    caption: str = "Cross-experiment synthesis, structural collapse, Tier-1 soundness, and performance summary (E1--E5).",
    label: str = "tab:what-lives-summary",
) -> str:
    col_spec = "llrrrllll"
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in HEADERS) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        escaped = [_tex_escape(v) for v in _row_values(r)]
        lines.append(" & ".join(escaped) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_csv(rows: Sequence[AggregatedRow]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(HEADERS)
    for r in rows:
        writer.writerow(_row_values(r))
    return buf.getvalue()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate results/<exp>/<arm>/summary.json into Markdown and LaTeX tables."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root directory containing <exp>/<arm>/summary.json files.",
    )
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path.")
    parser.add_argument("--tex-out", type=Path, default=None, help="Optional LaTeX output path.")
    parser.add_argument("--csv-out", type=Path, default=None, help="Optional CSV output path.")
    args = parser.parse_args(argv)

    summaries = load_summaries(args.results_dir)
    rows = build_rows(summaries)
    md = render_markdown(rows)
    tex = render_latex(rows)

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.tex_out is not None:
        args.tex_out.parent.mkdir(parents=True, exist_ok=True)
        args.tex_out.write_text(tex, encoding="utf-8")
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        args.csv_out.write_text(render_csv(rows), encoding="utf-8")

    if args.md_out is None and args.tex_out is None and args.csv_out is None:
        print("=== Markdown Table ===")
        print(md)
        print("=== LaTeX Table ===")
        print(tex)
    return 0


if __name__ == "__main__":
    sys.exit(main())
