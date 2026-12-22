"""Cross-experiment evaluation aggregation and table generation for what-lives."""

from __future__ import annotations

import importlib
from typing import Any

_AGG_EXPORTS = frozenset(
    {
        "AggregatedRow",
        "build_rows",
        "load_summaries",
        "render_csv",
        "render_latex",
        "render_markdown",
    }
)


def __getattr__(name: str) -> Any:
    if name in _AGG_EXPORTS:
        mod = importlib.import_module("common.eval.aggregate")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_AGG_EXPORTS)
