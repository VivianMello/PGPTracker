"""
PGPTracker Stage 3 Visualization Package (optional `[viz]` extra).

Standalone read-only consumer of Stage 2 TSV/TXT outputs producing
publication-calibrated figures, CVD QA sheets, and offline HTML reports.
"""

from __future__ import annotations

MISSING_VIZ_HINT = (
    "Stage 3 plotting requires optional visualization dependencies. "
    'Install them with: pip install "pgptracker[viz]" '
    "(or pip install -r requirements-viz.txt)."
)


def check_viz_dependencies() -> list[str]:
    """Return list of missing optional visualization package names."""
    required = ["matplotlib", "ultraplot", "pycirclize", "adjustText", "pyfonts", "PIL"]
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return missing


def run_stage3_visualization(*args, **kwargs):
    """Lazy wrapper around `runner.run_stage3_visualization`."""
    try:
        from pgptracker.stage3_visualization.runner import run_stage3_visualization as _run
    except ImportError as exc:
        raise ImportError(f"{MISSING_VIZ_HINT}\nMissing import: {exc}") from exc
    return _run(*args, **kwargs)


__all__ = [
    "MISSING_VIZ_HINT",
    "check_viz_dependencies",
    "run_stage3_visualization",
]
