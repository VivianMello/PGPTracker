"""
Design tokens, typography setup, journal presets, and safe vector export helpers
for PGPTracker Stage 3 figures.
"""

from __future__ import annotations

import ast
import pathlib
import re
from typing import Dict, Sequence, Tuple

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Ink, surfaces, and hairlines
# ---------------------------------------------------------------------------
INK_PRIMARY = "#111827"
INK_SECONDARY = "#374151"
INK_MUTED = "#9CA3AF"
RULE_HAIRLINE = "#E5E7EB"
BG_WHITE = "#FFFFFF"
ZOOM_FILL = "#F1F5F9"
ZOOM_EDGE = "#64748B"

# ---------------------------------------------------------------------------
# Vibrant colorblind-safe palette (Magenta -> White -> Turquoise, zero red+green)
# ---------------------------------------------------------------------------
DIV_STOPS: Tuple[str, ...] = ("#C51B7D", "#F8BBD0", "#FFFFFF", "#80CBC4", "#00897B")
CMAP_DIVERGING = mcolors.LinearSegmentedColormap.from_list("pgptracker_mwt", list(DIV_STOPS), N=256)

COL_TURQUOISE = "#00897B"   # vibrant turquoise
COL_MAGENTA = "#C51B7D"     # vibrant magenta-berry
COL_AMBER = "#E66101"       # vivid amber-orange
COL_INDIGO = "#3949AB"      # vivid indigo-cobalt
COL_ORCHID = "#8E24AA"      # deep orchid-violet
COL_CERULEAN = "#0288D1"    # bright cerulean
COL_SLATE = "#546E7A"       # clean slate-blue
COL_OTHER_GREY = "#DCE1E7"  # neutral light grey for aggregated "Other"
COL_MUTED_GREY = "#90A4AE"

CATEGORICAL_PALETTE: Tuple[str, ...] = (
    COL_TURQUOISE,
    COL_INDIGO,
    COL_AMBER,
    COL_MAGENTA,
    COL_CERULEAN,
    COL_ORCHID,
    COL_SLATE,
    COL_MUTED_GREY,
)

# Distinct shapes to pair with colors when dots are small (e.g., Dry Lake vs High-Temp.)
HABITAT_MARKERS: Tuple[str, ...] = ("s", "o", "^", "P", "D", "v", "X", "p")

# ---------------------------------------------------------------------------
# Journal column-width presets (mm) and font scale
# ---------------------------------------------------------------------------
MM_PER_INCH = 25.4
JOURNAL_PRESETS: Dict[str, Dict[str, float]] = {
    "elsevier_double": {"width_mm": 190.0, "base_pt": 8.4, "title_pt": 13.0, "label_pt": 8.2, "tick_pt": 7.6, "legend_pt": 7.9},
    "nature_double": {"width_mm": 183.0, "base_pt": 8.1, "title_pt": 12.6, "label_pt": 7.9, "tick_pt": 7.3, "legend_pt": 7.6},
    "nature_single": {"width_mm": 89.0, "base_pt": 6.8, "title_pt": 9.4, "label_pt": 6.6, "tick_pt": 6.0, "legend_pt": 6.2},
}


def journal_figsize(journal: str = "elsevier_double", aspect: float = 0.65) -> Tuple[float, float]:
    """Return (width_in, height_in) calibrated to journal millimeter width."""
    if journal not in JOURNAL_PRESETS:
        raise ValueError(f"Unknown journal preset '{journal}'. Choose from: {sorted(JOURNAL_PRESETS)}")
    width_in = JOURNAL_PRESETS[journal]["width_mm"] / MM_PER_INCH
    return (width_in, width_in * aspect)


def preset_fonts(journal: str = "elsevier_double") -> Dict[str, float]:
    """Return calibrated font sizes (pt) for the requested journal preset."""
    if journal not in JOURNAL_PRESETS:
        raise ValueError(f"Unknown journal preset '{journal}'. Choose from: {sorted(JOURNAL_PRESETS)}")
    return dict(JOURNAL_PRESETS[journal])


def configure_typography(journal: str = "elsevier_double") -> Tuple[str, str]:
    """
    Configure Inter font via cached pyfonts (offline fallback: Liberation Sans / DejaVu Sans)
    and enforce TrueType PDF (fonttype=42) + editable SVG text (fonttype="none"),
    explicitly overriding UltraPlot defaults.
    """
    # Import ultraplot first so any font-cache initialization runs before addfont().
    uplt = None
    try:
        import ultraplot as _uplt

        uplt = _uplt
    except ImportError:
        pass

    chosen_family = "Liberation Sans"
    resolved_path = ""
    try:
        import pyfonts

        existing_fnames = {str(pathlib.Path(fe.fname).resolve()) for fe in fm.fontManager.ttflist if fe.fname}
        added_any = False
        loaded_weights: Dict[Tuple[int, bool], pathlib.Path] = {}
        for weight, italic in ((400, False), (500, False), (700, False), (400, True), (700, True)):
            try:
                fp = pyfonts.load_google_font("Inter", weight=weight, italic=italic, use_cache=True)
                fpath = pathlib.Path(fp.get_file()).resolve()
            except Exception:
                continue
            if fpath.exists() and fpath.stat().st_size > 10_000:
                if str(fpath) not in existing_fnames:
                    fm.fontManager.addfont(str(fpath))
                    existing_fnames.add(str(fpath))
                    added_any = True
                loaded_weights[(weight, italic)] = fpath

        if added_any and hasattr(fm.findfont, "cache_clear"):
            fm.findfont.cache_clear()

        if (400, False) in loaded_weights and (700, False) in loaded_weights:
            bold_path = fm.findfont(
                fm.FontProperties(family="Inter", weight="bold"),
                fallback_to_default=False,
            )
            normal_path = fm.findfont(
                fm.FontProperties(family="Inter", weight="normal"),
                fallback_to_default=False,
            )
            if bold_path and normal_path:
                chosen_family = "Inter"
                resolved_path = normal_path
    except Exception:
        pass

    if not resolved_path or (chosen_family not in resolved_path and "pyfontsloader" not in resolved_path):
        for fallback in ("Liberation Sans", "DejaVu Sans"):
            candidate = fm.findfont(fm.FontProperties(family=fallback, weight="normal"))
            if candidate:
                chosen_family = fallback
                resolved_path = candidate
                break

    fonts = preset_fonts(journal)
    rc_updates = {
        "font.family": "sans-serif",
        "font.sans-serif": [chosen_family, "Liberation Sans", "DejaVu Sans"],
        "font.size": fonts["base_pt"],
        "axes.edgecolor": RULE_HAIRLINE,
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK_PRIMARY,
        "text.color": INK_PRIMARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "figure.facecolor": BG_WHITE,
        "axes.facecolor": BG_WHITE,
        "savefig.facecolor": BG_WHITE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
    }
    matplotlib.rcParams.update(rc_updates)

    if uplt is not None:
        uplt.rc["font.sans-serif"] = chosen_family
        uplt.rc["pdf.fonttype"] = 42
        uplt.rc["ps.fonttype"] = 42
        uplt.rc["svg.fonttype"] = "none"
        uplt.rc["xtick.minor.visible"] = False
        uplt.rc["ytick.minor.visible"] = False
        uplt.rc["meta.color"] = INK_SECONDARY
        uplt.rc["axes.edgecolor"] = RULE_HAIRLINE
        uplt.rc["axes.linewidth"] = 0.7

    return chosen_family, resolved_path


def compute_legend_ncols(
    labels: Sequence[str],
    max_width_mm: float = 180.0,
    font_pt: float = 7.6,
    *,
    min_cols: int = 1,
    max_cols: int = 5,
    handle_mm: float = 9.0,
    col_gap_mm: float = 5.5,
) -> int:
    """Estimate the largest legend column count whose widest row fits inside max_width_mm."""
    clean = [str(lbl) for lbl in labels if lbl is not None]
    if not clean:
        return max(1, min_cols)
    mm_per_char = font_pt * 0.56 * (MM_PER_INCH / 72.0)
    widths = [
        max((len(line) for line in lbl.splitlines()), default=0) * mm_per_char + handle_mm
        for lbl in clean
    ]
    upper = min(max_cols, len(clean))
    lower = min(min_cols, upper)
    for nc in range(upper, lower - 1, -1):
        # Conservative estimate: check both column-major and row-major slicing
        col_major_w = sum(max(widths[c::nc]) for c in range(nc) if widths[c::nc]) + col_gap_mm * max(0, nc - 1)
        row_major_w = max(
            sum(widths[r:r + nc]) + col_gap_mm * max(0, len(widths[r:r + nc]) - 1)
            for r in range(0, len(widths), nc)
        )
        if max(col_major_w, row_major_w) <= max_width_mm:
            return nc
    return max(1, lower)


def save_figure(
    fig: plt.Figure,
    out_dir: pathlib.Path,
    stem: str,
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    pad_inches: float = 0.14,
) -> list[pathlib.Path]:
    """Save figure in requested formats while guarding fonttype=42 and svg.fonttype='none'."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "none"
    try:
        import ultraplot as uplt

        uplt.rc["pdf.fonttype"] = 42
        uplt.rc["svg.fonttype"] = "none"
    except ImportError:
        pass

    written: list[pathlib.Path] = []
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        target = out_dir / f"{stem}.{ext}"
        kw = {"bbox_inches": "tight", "pad_inches": pad_inches, "facecolor": BG_WHITE}
        if ext == "png":
            kw["dpi"] = dpi
        fig.savefig(target, **kw)
        written.append(target)
    return written


def assign_group_style(groups: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """Assign vibrant distinct colors and marker shapes deterministically to groups."""
    out: Dict[str, Dict[str, str]] = {}
    for idx, g in enumerate(groups):
        out[str(g)] = {
            "color": CATEGORICAL_PALETTE[idx % len(CATEGORICAL_PALETTE)],
            "marker": HABITAT_MARKERS[idx % len(HABITAT_MARKERS)],
            "label": str(g),
        }
    return out


def parse_permanova_txt(path: pathlib.Path | None) -> Dict[str, float] | None:
    """
    Parse Stage 2 diversity/permanova_results.txt supporting plain floats
    and NumPy 2.x repr wrappers such as np.float64(0.76).
    """
    if path is None or not pathlib.Path(path).exists():
        return None
    raw = pathlib.Path(path).read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    cleaned = re.sub(r"\bnp\.(?:float|int)\d*\(([^)]+)\)", r"\1", raw)
    try:
        data = ast.literal_eval(cleaned)
        if isinstance(data, dict):
            res: Dict[str, float] = {}
            for k in ("test_statistic", "r_squared", "p_value", "permutations"):
                if k in data and data[k] is not None:
                    res[k] = float(data[k])
            return res or None
    except Exception:
        pass

    # Fallback regex handling optional np.float64(...) wrappers
    out: Dict[str, float] = {}
    for key in ("r_squared", "test_statistic", "p_value", "permutations"):
        pat = rf"{key}['\"]?\s*[:=]\s*(?:np\.(?:float|int)\d*\(\s*)?([0-9.eE+-]+)"
        m = re.search(pat, raw)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out or None
