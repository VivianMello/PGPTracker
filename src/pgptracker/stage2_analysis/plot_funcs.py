# src/pgptracker/stage2_analysis/plot_funcs.py

from __future__ import annotations

from contextlib import contextmanager
import matplotlib
if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")
from matplotlib import cycler
import matplotlib.pyplot as plt
from matplotlib.figure import Figure as MplFigure
from matplotlib.text import Text
import numpy as np
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union, cast

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    from adjustText import adjust_text as _adjust_text  # type: ignore
    ADJUSTTEXT_AVAILABLE = True
except ImportError:
    _adjust_text = None
    ADJUSTTEXT_AVAILABLE = False

# Colorblind-safe Okabe-Ito primary palette and Tol muted extensions
OKABE_ITO_PALETTE: Tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#D55E00",  # vermillion
    "#F0E442",  # yellow
    "#4D4D4D",  # charcoal
)
EXTENDED_CB_PALETTE: Tuple[str, ...] = OKABE_ITO_PALETTE + (
    "#332288",  # indigo
    "#44AA99",  # teal
    "#882255",  # wine
    "#999933",  # olive
    "#88CCEE",  # cyan
    "#AA4499",  # purple
)

DEFAULT_PLOT_FORMATS: Tuple[str, ...] = ("pdf", "svg", "png")
_MM_PER_INCH = 25.4
_SUPPORTED_MPL_FORMATS = frozenset({"png", "pdf", "svg", "tif", "tiff"})
_VECTOR_FONT_RC: Dict[str, Any] = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

# Journal column widths (mm) and typography presets inspired by tueplots / morethemes
JOURNAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "elsevier_double": {
        "width_mm": 190.0,
        "base_pt": 7.5,
        "title_pt": 9.0,
        "panel_pt": 9.0,
        "panel_case": "upper",
    },
    "nature_double": {
        "width_mm": 183.0,
        "base_pt": 6.5,
        "title_pt": 7.0,
        "panel_pt": 8.0,
        "panel_case": "lower",
    },
    "nature_single": {
        "width_mm": 89.0,
        "base_pt": 6.0,
        "title_pt": 7.0,
        "panel_pt": 8.0,
        "panel_case": "lower",
    },
}


def journal_figsize(
    preset: str = "elsevier_double",
    aspect: float = 0.62,
    height_mm: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Compute exact physical figure dimensions in inches for a journal column preset.

    Args:
        preset: One of ``elsevier_double``, ``nature_double``, or ``nature_single``.
        aspect: Height-to-width ratio when ``height_mm`` is omitted.
        height_mm: Optional explicit physical height in millimeters.

    Returns:
        Tuple of ``(width_inches, height_inches)``.
    """
    if preset not in JOURNAL_PRESETS:
        valid = ", ".join(sorted(JOURNAL_PRESETS))
        raise ValueError(f"Unknown journal preset '{preset}'. Expected one of: {valid}")
    if aspect <= 0:
        raise ValueError(f"aspect must be positive, got {aspect}")

    width_in = float(JOURNAL_PRESETS[preset]["width_mm"]) / _MM_PER_INCH
    if height_mm is not None:
        if height_mm <= 0:
            raise ValueError(f"height_mm must be positive, got {height_mm}")
        height_in = float(height_mm) / _MM_PER_INCH
    else:
        height_in = width_in * float(aspect)
    return (width_in, height_in)


def panel_label(index: int, preset: str = "elsevier_double") -> str:
    """Return formatted panel tag ('A', 'B', ... for Elsevier; 'a', 'b', ... for Nature)."""
    if preset not in JOURNAL_PRESETS:
        valid = ", ".join(sorted(JOURNAL_PRESETS))
        raise ValueError(f"Unknown journal preset '{preset}'. Expected one of: {valid}")
    base_ord = ord("a") if JOURNAL_PRESETS[preset]["panel_case"] == "lower" else ord("A")
    return chr(base_ord + int(index))


def journal_rcparams(
    preset: str = "elsevier_double",
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a stateless Matplotlib rcParams dictionary for a journal preset.

    Does not mutate global ``matplotlib.rcParams``.
    """
    if preset not in JOURNAL_PRESETS:
        valid = ", ".join(sorted(JOURNAL_PRESETS))
        raise ValueError(f"Unknown journal preset '{preset}'. Expected one of: {valid}")

    spec = JOURNAL_PRESETS[preset]
    base_pt = float(spec["base_pt"])
    title_pt = float(spec["title_pt"])
    tick_pt = max(5.5, base_pt - 0.5)

    params: Dict[str, Any] = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": base_pt,
        "axes.titlesize": title_pt,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#1A202C",
        "axes.labelsize": base_pt,
        "axes.labelcolor": "#1A202C",
        "axes.edgecolor": "#2D3748",
        "axes.linewidth": 0.6,
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.prop_cycle": cycler(color=list(OKABE_ITO_PALETTE)),
        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
        "xtick.color": "#1A202C",
        "ytick.color": "#1A202C",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": tick_pt,
        "legend.title_fontsize": base_pt,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    if overrides:
        params.update(overrides)
    return params


@contextmanager
def publication_style(
    preset: str = "elsevier_double",
    overrides: Optional[Dict[str, Any]] = None,
) -> Iterator[Dict[str, Any]]:
    """
    Context manager applying journal rcParams via ``matplotlib.rc_context``.

    Prevents global ``plt.rcParams`` state leaks between figures and tests.
    """
    params = journal_rcparams(preset=preset, overrides=overrides)
    with matplotlib.rc_context(rc=params):
        yield params


def label_points_no_overlap(
    ax: plt.Axes,
    texts: Sequence[Union[str, Text]],
    x: Sequence[float],
    y: Sequence[float],
    *,
    fontsize: float = 7.5,
    color: Union[str, Sequence[str]] = "#1A202C",
    arrow_color: str = "#718096",
    use_adjust_text: bool = True,
    **kwargs: Any,
) -> List[Any]:
    """
    Place non-overlapping labels for 2D scatter or loading points.

    Uses optional ``adjustText`` (``avoid_self=True``, ``ensure_inside_axes=True``;
    note that ``prevent_crossings`` is experimental in adjustText and is not enabled
    by default) when installed, with a deterministic 2D box-repulsion fallback when
    ``adjustText`` is absent.

    Args:
        ax: Target Matplotlib Axes.
        texts: Sequence of string labels or existing ``matplotlib.text.Text`` artists.
        x: X coordinates aligned with ``texts``.
        y: Y coordinates aligned with ``texts``.
        fontsize: Font size used when creating text artists from strings.
        color: Single hex/named color or per-label color sequence.
        arrow_color: Connector line color.
        use_adjust_text: Set False to force the deterministic fallback.
        **kwargs: Forwarded to ``adjust_text`` when active.

    Returns:
        List of placed Text/Annotation artists.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n_pts = min(len(texts), x_arr.size, y_arr.size)
    if n_pts == 0:
        return []

    if isinstance(color, str):
        colors = [color] * n_pts
    else:
        colors = [str(color[i % len(color)]) for i in range(n_pts)]

    if use_adjust_text and ADJUSTTEXT_AVAILABLE and _adjust_text is not None:
        text_objs: List[Text] = []
        for idx in range(n_pts):
            item = texts[idx]
            if isinstance(item, Text):
                text_objs.append(item)
            else:
                text_objs.append(
                    ax.text(
                        float(x_arr[idx]),
                        float(y_arr[idx]),
                        str(item),
                        fontsize=fontsize,
                        color=colors[idx],
                        fontweight="medium",
                        zorder=6,
                    )
                )
        arrow_props = kwargs.pop(
            "arrowprops",
            dict(arrowstyle="-", color=arrow_color, lw=0.65, alpha=0.75),
        )
        adjust_kwargs: Dict[str, Any] = {
            "x": x_arr[:n_pts],
            "y": y_arr[:n_pts],
            "ax": ax,
            "avoid_self": True,
            "ensure_inside_axes": True,
            "arrowprops": arrow_props,
        }
        adjust_kwargs.update(kwargs)
        try:
            _adjust_text(text_objs, **adjust_kwargs)
        except TypeError:
            # Compatibility fallback for older adjustText releases lacking newer flags
            adjust_kwargs.pop("ensure_inside_axes", None)
            adjust_kwargs.pop("avoid_self", None)
            _adjust_text(text_objs, **adjust_kwargs)
        return text_objs

    # Deterministic 2D box-repulsion fallback (zero extra dependencies)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = max(float(xlim[1] - xlim[0]), 1e-9)
    y_span = max(float(ylim[1] - ylim[0]), 1e-9)

    placed_boxes: List[Tuple[float, float, float, float]] = []

    def _overlaps(
        b1: Tuple[float, float, float, float],
        b2: Tuple[float, float, float, float],
    ) -> bool:
        return not (b1[2] <= b2[0] or b1[0] >= b2[2] or b1[3] <= b2[1] or b1[1] >= b2[3])

    candidate_offsets = [
        (0.025, 0.045),
        (-0.025, 0.045),
        (0.035, -0.050),
        (-0.035, -0.050),
        (0.055, 0.085),
        (-0.055, 0.085),
        (0.065, 0.015),
        (-0.065, 0.015),
        (0.040, 0.125),
        (-0.040, 0.125),
        (0.040, -0.105),
        (-0.040, -0.105),
        (0.090, 0.060),
        (-0.090, 0.060),
        (0.025, 0.165),
        (-0.025, 0.165),
    ]

    placed_artists: List[Any] = []
    for idx in range(n_pts):
        px = float(x_arr[idx])
        py = float(y_arr[idx])
        item = texts[idx]
        if isinstance(item, Text):
            label_str = item.get_text()
            lbl_color = item.get_color()
            lbl_size = float(item.get_fontsize())
            item.remove()
        else:
            label_str = str(item)
            lbl_color = colors[idx]
            lbl_size = fontsize

        nx = (px - xlim[0]) / x_span
        ny = (py - ylim[0]) / y_span
        box_w = min(0.42, max(0.08, len(label_str) * 0.0115))
        box_h = 0.052

        best_pos: Optional[Tuple[float, float]] = None
        best_ha = "left"

        for dx, dy in candidate_offsets:
            cand_dx = -abs(dx) if nx > 0.68 and dx > 0 else dx
            cand_dx = abs(dx) if nx < 0.25 and dx < 0 else cand_dx

            tx = nx + cand_dx
            ty = ny + dy
            ha = "left" if cand_dx >= 0 else "right"
            x0 = tx if ha == "left" else tx - box_w
            x1 = x0 + box_w
            y0 = ty - box_h * 0.5
            y1 = ty + box_h * 0.5

            if x0 < 0.01 or x1 > 0.99 or y0 < 0.02 or y1 > 0.96:
                continue

            box = (x0, y0, x1, y1)
            if not any(_overlaps(box, pb) for pb in placed_boxes):
                best_pos = (tx, ty)
                best_ha = ha
                placed_boxes.append(box)
                break

        if best_pos is None:
            for step in range(1, 14):
                ty = min(0.94, max(0.05, ny + (0.055 * step if step % 2 else -0.055 * step)))
                ha = "right" if nx > 0.58 else "left"
                tx = nx - 0.02 if ha == "right" else nx + 0.02
                x0 = tx if ha == "left" else tx - box_w
                x0 = max(0.01, min(0.99 - box_w, x0))
                x1 = x0 + box_w
                tx = x0 if ha == "left" else x1
                box = (x0, ty - box_h * 0.5, x1, ty + box_h * 0.5)
                if not any(_overlaps(box, pb) for pb in placed_boxes):
                    best_pos = (tx, ty)
                    best_ha = ha
                    placed_boxes.append(box)
                    break

        if best_pos is None:
            continue

        text_x = xlim[0] + best_pos[0] * x_span
        text_y = ylim[0] + best_pos[1] * y_span
        ann = ax.annotate(
            label_str,
            xy=(px, py),
            xytext=(text_x, text_y),
            fontsize=lbl_size,
            color=lbl_color,
            fontweight="medium",
            ha=best_ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
            arrowprops=dict(
                arrowstyle="-",
                color=arrow_color,
                lw=0.65,
                alpha=0.75,
                shrinkA=1,
                shrinkB=3,
            ),
            zorder=6,
        )
        placed_artists.append(ann)

    return placed_artists


def export_figure(
    fig: Union[MplFigure, Any],
    base_name: str,
    output_dir: Path,
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    dpi: int = 300,
    *,
    tiff_dpi: int = 500,
    tight_bbox: bool = False,
) -> List[Path]:
    """
    Export a figure to vector and raster formats.

    Defaults to ``['pdf', 'svg', 'png']`` at 300 DPI with embedded TrueType vector
    fonts (``pdf.fonttype=42``, ``ps.fonttype=42``, ``svg.fonttype='none'``).
    Optional ``tiff``/``tif`` exports default to ``max(dpi, tiff_dpi)`` (500 or 1000 DPI
    for Elsevier combination/line art). Preserves fixed physical widths from
    ``constrained_layout`` unless ``tight_bbox=True`` is explicitly requested.

    Args:
        fig: Matplotlib or Plotly figure object.
        base_name: Filename stem without extension.
        output_dir: Destination directory.
        formats: Sequence of formats (e.g., ``['pdf', 'svg', 'png']``, optional ``'tiff'``).
        dpi: Resolution for PNG/raster exports (default: 300).
        tiff_dpi: Minimum resolution for TIFF exports (500 for combo art, 1000 for line art).
        tight_bbox: Use ``bbox_inches='tight'`` only when explicitly requested for wide labels.

    Returns:
        List of written file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    is_plotly = PLOTLY_AVAILABLE and hasattr(fig, "write_html") and not isinstance(fig, MplFigure)

    for raw_fmt in formats:
        fmt = str(raw_fmt).lower().lstrip(".")
        filepath = output_dir / f"{base_name}.{fmt}"

        if is_plotly:
            saved = _export_plotly(cast(Any, fig), filepath, fmt)
        else:
            saved = _export_matplotlib(
                cast(MplFigure, fig),
                filepath,
                fmt,
                dpi=dpi,
                tiff_dpi=tiff_dpi,
                tight_bbox=tight_bbox,
            )

        if saved:
            written.append(filepath)
            print(f"  -> Saved: {filepath.name}")

    if not is_plotly:
        plt.close(cast(MplFigure, fig))

    return written


def setup_matplotlib_style(preset: str = "elsevier_double") -> Dict[str, Any]:
    """
    Return publication rcParams for a journal preset without mutating global state.

    Kept for backward compatibility; prefer ``with publication_style(preset):``.
    """
    if preset in JOURNAL_PRESETS:
        return journal_rcparams(preset=preset)
    return journal_rcparams(preset="elsevier_double")


def _export_matplotlib(
    fig: MplFigure,
    filepath: Path,
    fmt: str,
    dpi: int,
    *,
    tiff_dpi: int = 500,
    tight_bbox: bool = False,
) -> bool:
    if fmt not in _SUPPORTED_MPL_FORMATS:
        return False

    save_dpi = max(int(dpi), int(tiff_dpi)) if fmt in ("tif", "tiff") else int(dpi)
    save_kwargs: Dict[str, Any] = {
        "format": "tiff" if fmt == "tif" else fmt,
        "dpi": save_dpi,
        "facecolor": "white",
        "edgecolor": "none",
    }
    if tight_bbox:
        save_kwargs["bbox_inches"] = "tight"
        save_kwargs["pad_inches"] = 0.12
    else:
        save_kwargs["bbox_inches"] = None

    with matplotlib.rc_context(rc=_VECTOR_FONT_RC):
        fig.savefig(filepath, **save_kwargs)
    return True


def _export_plotly(fig: "go.Figure", filepath: Path, fmt: str) -> bool:
    if fmt == "html":
        fig.write_html(str(filepath))
        return True
    # Static publication figures use Matplotlib; skip Kaleido/Chromium export.
    print(f"  -> Skipped static Plotly export for '{fmt}' (use Matplotlib for static figures).")
    return False
