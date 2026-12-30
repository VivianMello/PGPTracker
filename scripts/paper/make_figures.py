#!/usr/bin/env python3
"""
Manuscript composite figure builder for PGPTracker v1.6.

Reads finalized Stage 1 and Stage 2 TSV/JSON outputs across multiple datasets
(via ``--manifest-tsv``) and renders journal-sized multi-panel plates
(PDF, SVG, PNG, optional TIFF) without re-running Stage 1 or Stage 2.

Optional publication libraries (``ultraplot``, ``marsilea``, ``PyComplexHeatmap``,
``pycirclize``, ``adjustText``, ``pypalettes``, ``pyfonts``, ``morethemes``,
``drawarrow``, ``bumplot``, ``realcolor``) are imported behind clean try/except
guards with deterministic Matplotlib/NumPy fallbacks so this script runs in
both ``pgptracker-paper`` and base ``pgptracker`` environments.

Note: Lilaq/Typst is reserved for standalone dissertation plates and Manim for v2.0 animations.

Manifest TSV columns:
  Required:
    dataset_id              Short dataset identifier (e.g., EMP, PRJNA686132)
  Optional (auto-resolved from stage1_dir / stage2_dir when omitted):
    label                   Display label for plots (defaults to dataset_id)
    stage1_dir              Stage 1 output directory
    stage2_dir              Stage 2 output directory
    bench_summary_json      Path to bench_summary.json or stage1_summary.json
    placement_summary_tsv   Path to placement_summary.tsv
    diff_abundance_tsv      Path to statistics/differential_abundance_results.tsv
    stratified_clr_tsv      Path to stratified Taxon|PGPT CLR wide TSV
    stratified_raw_tsv      Path to stratified Taxon|PGPT raw wide TSV
    permanova_txt           Path to diversity/permanova_results.txt
    cv_metrics_json         Path to machine_learning/cv_metrics.json
    orthogonal_tsv          Path to orthogonal validation TSV (e.g., qPCR or 16S vs shotgun)
    conservation_json       Optional JSON containing mass_conservation metrics
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Patch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import polars as pl

# Allow direct invocation from repo root without editable install issues
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pgptracker.stage2_analysis.plot_funcs import (  # noqa: E402
    DEFAULT_PLOT_FORMATS,
    EXTENDED_CB_PALETTE,
    JOURNAL_PRESETS,
    OKABE_ITO_PALETTE,
    export_figure,
    journal_figsize,
    label_points_no_overlap,
    panel_label,
    publication_style,
)
from pgptracker.stage2_analysis.plot_labels import (  # noqa: E402
    SPLIT_CHAR,
    deduplicate_labels,
    format_pgpt_name,
    format_taxon_name,
    split_stratified_feature,
)

# ---------------------------------------------------------------------------
# Optional manuscript-only packages (strictly outside requirements.txt)
# ---------------------------------------------------------------------------
_OPTIONAL_STATUS: Dict[str, str] = {}

try:
    import ultraplot as uplt  # type: ignore
    _OPTIONAL_STATUS["ultraplot"] = "available"
except ImportError:
    uplt = None
    _OPTIONAL_STATUS["ultraplot"] = "fallback (Matplotlib constrained_layout)"

try:
    import marsilea as ma  # type: ignore
    import marsilea.plotter as mp  # type: ignore
    _OPTIONAL_STATUS["marsilea"] = "available"
except ImportError:
    ma = None
    mp = None
    _OPTIONAL_STATUS["marsilea"] = "fallback (Matplotlib heatmap / UpSet dot-matrix)"

try:
    import PyComplexHeatmap as pch  # type: ignore
    _OPTIONAL_STATUS["PyComplexHeatmap"] = "available"
except ImportError:
    pch = None
    _OPTIONAL_STATUS["PyComplexHeatmap"] = "fallback (Matplotlib diverging heatmap)"

try:
    from pycirclize import Circos  # type: ignore
    _OPTIONAL_STATUS["pycirclize"] = "available"
except ImportError:
    Circos = None
    _OPTIONAL_STATUS["pycirclize"] = "fallback (Matplotlib stacked contribution bars)"

try:
    import adjustText  # type: ignore  # noqa: F401
    _OPTIONAL_STATUS["adjustText"] = "available"
except ImportError:
    _OPTIONAL_STATUS["adjustText"] = "fallback (deterministic 2D box repulsion)"

try:
    import pypalettes  # type: ignore
    _OPTIONAL_STATUS["pypalettes"] = "available"
except ImportError:
    pypalettes = None
    _OPTIONAL_STATUS["pypalettes"] = "fallback (Okabe-Ito palette)"

try:
    import pyfonts  # type: ignore
    _OPTIONAL_STATUS["pyfonts"] = "available"
except ImportError:
    pyfonts = None
    _OPTIONAL_STATUS["pyfonts"] = "fallback (Arial / Helvetica / Liberation Sans / DejaVu Sans)"

try:
    import morethemes  # type: ignore
    _OPTIONAL_STATUS["morethemes"] = "available"
except ImportError:
    morethemes = None
    _OPTIONAL_STATUS["morethemes"] = "fallback (stateless journal_rcparams)"

try:
    from drawarrow import ax_arrow as _drawarrow_ax_arrow  # type: ignore
    _OPTIONAL_STATUS["drawarrow"] = "available"
except ImportError:
    _drawarrow_ax_arrow = None
    _OPTIONAL_STATUS["drawarrow"] = "fallback (Matplotlib FancyArrowPatch)"

try:
    from bumplot import bumplot as _bumplot_fn  # type: ignore
    _OPTIONAL_STATUS["bumplot"] = "available"
except ImportError:
    _bumplot_fn = None
    _OPTIONAL_STATUS["bumplot"] = "fallback (Matplotlib slope/bump lines)"

try:
    import realcolor  # type: ignore
    _OPTIONAL_STATUS["realcolor"] = "available"
except ImportError:
    realcolor = None
    _OPTIONAL_STATUS["realcolor"] = "fallback (NumPy LMS CVD simulation matrices)"

_MPL_VERSION = tuple(
    int(part) for part in matplotlib.__version__.split(".")[:2] if part.isdigit()
)
_USE_BOXPLOT_ORIENTATION = _MPL_VERSION >= (3, 10)

_INK_DARK = "#1A202C"
_INK_MUTED = "#4A5568"
_SPINE_COLOR = "#2D3748"
_GRID_COLOR = "#E2E8F0"

# Coarse PLaBAse Lv1/Lv2 category inference from Lv3 PGPT prefixes
_PLABASE_CATEGORY_RULES: Tuple[Tuple[str, str], ...] = (
    ("COLONIZATION", "Colonization"),
    ("ROOT_COLONIZATION", "Colonization"),
    ("CE-", "Competitive Exclusion"),
    ("PHYTOHORMONE", "Phytohormone"),
    ("PLANT_SIGNAL", "Plant Signaling"),
    ("NITROGEN", "Bio-Fertilization"),
    ("PHOSPHATE", "Bio-Fertilization"),
    ("POTASSIUM", "Bio-Fertilization"),
    ("IRON", "Bio-Fertilization"),
    ("SULFUR", "Bio-Fertilization"),
    ("CARBON", "Bio-Fertilization"),
    ("STRESS", "Stress Control"),
    ("RESISTANCE", "Stress Control"),
    ("IMMUNITY", "Stress Control"),
    ("DETOXIFICATION", "Bioremediation"),
    ("XENOBIOTICS", "Bioremediation"),
)


def _infer_plabase_category(pgpt_key: str) -> str:
    upper = str(pgpt_key).strip().upper()
    for token, category in _PLABASE_CATEGORY_RULES:
        if token in upper:
            return category
    return "Other PGPT"


_S3_LV3_MAP_CACHE: Optional[Dict[str, str]] = None
_S3_LV2_LABELS: Optional[Dict[str, str]] = None


def _resolve_plabase_category(pgpt_key: str) -> str:
    """Resolve PLaBAse Lv2 category via Stage 3 labels module when available, else prefix rules."""
    global _S3_LV3_MAP_CACHE, _S3_LV2_LABELS
    if _S3_LV3_MAP_CACHE is None:
        try:
            from pgptracker.stage3_visualization.labels import (
                LV2_META,
                get_lv2_category,
                load_plabase_lv3_to_lv2,
            )

            _S3_LV3_MAP_CACHE = load_plabase_lv3_to_lv2()
            _S3_LV2_LABELS = {k: str(v["label"]) for k, v in LV2_META.items()}
            cat = get_lv2_category(str(pgpt_key), _S3_LV3_MAP_CACHE)
            return _S3_LV2_LABELS.get(cat, _infer_plabase_category(pgpt_key))
        except Exception:
            _S3_LV3_MAP_CACHE = {}
            _S3_LV2_LABELS = {}
    if _S3_LV3_MAP_CACHE and _S3_LV2_LABELS:
        try:
            from pgptracker.stage3_visualization.labels import get_lv2_category

            cat = get_lv2_category(str(pgpt_key), _S3_LV3_MAP_CACHE)
            return _S3_LV2_LABELS.get(cat, _infer_plabase_category(pgpt_key))
        except Exception:
            pass
    return _infer_plabase_category(pgpt_key)


def _extract_bench_sections(bench: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Return (inputs_dict, telemetry_dict, timings_dict) across provenance.json, bench_summary, and stage1_summary."""
    root = bench if isinstance(bench, dict) else {}
    metrics = root.get("metrics") if isinstance(root.get("metrics"), dict) else {}
    funnel = root.get("asv_funnel") if isinstance(root.get("asv_funnel"), dict) else {}
    inputs = root.get("inputs") if isinstance(root.get("inputs"), dict) else {}
    telemetry = root.get("runtime_telemetry") if isinstance(root.get("runtime_telemetry"), dict) else {}
    merged_inputs = {**root, **metrics, **funnel, **inputs}
    merged_telemetry = {**root, **metrics, **telemetry}
    timings = root.get("timings_seconds") if isinstance(root.get("timings_seconds"), dict) else {}
    return merged_inputs, merged_telemetry, timings


def _resolve_typography_overrides() -> Dict[str, Any]:
    """Optionally load a locally cached sans-serif font via pyfonts, else return empty overrides."""
    overrides: Dict[str, Any] = {}
    if pyfonts is not None:
        load_font = getattr(pyfonts, "load_font", None)
        if callable(load_font):
            try:
                # Only use locally cached font path if present; never block on network
                cache_dir = Path.home() / ".cache" / "pyfonts"
                ttf_files = sorted(cache_dir.glob("*.ttf")) if cache_dir.exists() else []
                if ttf_files:
                    font_prop = load_font(str(ttf_files[0]))
                    name = font_prop.get_name() if hasattr(font_prop, "get_name") else None
                    if name:
                        overrides["font.sans-serif"] = [
                            name, "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"
                        ]
            except Exception:
                pass
    return overrides


def _get_plate_palette(n: int) -> List[str]:
    """Fetch discrete colorblind-safe hex colors via pypalettes when present, else Okabe-Ito."""
    if n <= 0:
        return []
    if pypalettes is not None:
        load_cmap = getattr(pypalettes, "load_cmap", None)
        if callable(load_cmap):
            try:
                cmap = load_cmap("OkabeIto")
                hex_list = getattr(cmap, "hex", None)
                if hex_list and len(hex_list) >= n:
                    return list(hex_list[:n])
            except Exception:
                pass
    if n <= len(EXTENDED_CB_PALETTE):
        return list(EXTENDED_CB_PALETTE[:n])
    cmap = plt.get_cmap("viridis")
    return [matplotlib.colors.to_hex(cmap(i / max(1, n - 1))) for i in range(n)]


def _style_panel(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_SPINE_COLOR)
    ax.spines["bottom"].set_color(_SPINE_COLOR)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=_GRID_COLOR, linestyle="--", linewidth=0.55, alpha=0.8)
    else:
        ax.grid(False)


def _add_panel_tag(ax: plt.Axes, idx: int, journal: str) -> None:
    tag = panel_label(idx, preset=journal)
    panel_pt = float(JOURNAL_PRESETS[journal]["panel_pt"])
    ax.text(
        -0.12,
        1.06,
        tag,
        transform=ax.transAxes,
        fontsize=panel_pt,
        fontweight="bold",
        color=_INK_DARK,
        va="bottom",
        ha="left",
    )


def _draw_callout_arrow(
    ax: plt.Axes,
    tail: Tuple[float, float],
    head: Tuple[float, float],
    label: str,
    color: str = _INK_DARK,
    rad: float = 0.2,
) -> None:
    """Draw a curved callout arrow using drawarrow when available, else FancyArrowPatch."""
    if _drawarrow_ax_arrow is not None:
        try:
            _drawarrow_ax_arrow(
                tail_position=tail,
                head_position=head,
                ax=ax,
                radius=rad,
                color=color,
                width=0.9,
            )
            ax.text(tail[0], tail[1], label, fontsize=6.5, color=color, ha="center", va="bottom")
            return
        except Exception:
            pass
    patch = FancyArrowPatch(
        posA=tail,
        posB=head,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4,head_width=2.2",
        color=color,
        linewidth=0.85,
        zorder=5,
    )
    ax.add_patch(patch)
    ax.text(tail[0], tail[1], label, fontsize=6.5, color=color, ha="center", va="bottom")


def _resolve_optional_path(raw_val: Any, base_dir: Path) -> Optional[Path]:
    if raw_val is None:
        return None
    text = str(raw_val).strip()
    if not text or text.lower() in ("none", "na", "null"):
        return None
    p = Path(text)
    if not p.is_absolute():
        cand = (base_dir / p).resolve()
        if cand.exists():
            return cand
        return (_REPO_ROOT / p).resolve()
    return p


def _load_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _parse_permanova_txt(path: Optional[Path]) -> Optional[Dict[str, float]]:
    """Parse PERMANOVA F, R^2, and p-value from Stage 2 permanova_results.txt."""
    try:
        from pgptracker.stage3_visualization.tokens import parse_permanova_txt as _s3_parse
        return _s3_parse(path)
    except ImportError:
        pass
    if path is None or not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    out: Dict[str, float] = {}
    for key in ("r_squared", "test_statistic", "p_value"):
        pat = rf"{key}['\"]?\s*[:=]\s*(?:np\.(?:float|int)\d*\(\s*)?([0-9.eE+-]+)"
        m = re.search(pat, text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out or None


def _has_stratified_columns(path: Optional[Path]) -> bool:
    if path is None or not path.exists():
        return False
    try:
        header = pl.read_csv(path, separator="\t", n_rows=1).columns
        for col in header[1:40]:
            taxon, _ = split_stratified_feature(col, split_char=SPLIT_CHAR)
            if taxon is not None:
                return True
    except Exception:
        return False
    return False


def load_dataset_records(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load and resolve dataset artifact paths and summary payloads from a manifest TSV."""
    df = pl.read_csv(manifest_path, separator="\t", infer_schema_length=1000)
    if "dataset_id" not in df.columns:
        raise ValueError(f"Manifest TSV '{manifest_path}' must contain a 'dataset_id' column.")

    base_dir = manifest_path.parent
    records: List[Dict[str, Any]] = []

    for row in df.iter_rows(named=True):
        ds_id = str(row["dataset_id"]).strip()
        label = str(row.get("label") or ds_id).strip()
        stage1_dir = _resolve_optional_path(row.get("stage1_dir"), base_dir)
        stage2_dir = _resolve_optional_path(row.get("stage2_dir"), base_dir)

        bench_json = _resolve_optional_path(row.get("bench_summary_json"), base_dir)
        if bench_json is None and stage1_dir is not None:
            for cand in ("bench_summary.json", "stage1_summary.json", "provenance.json"):
                if (stage1_dir / cand).exists():
                    bench_json = stage1_dir / cand
                    break

        placement_tsv = _resolve_optional_path(row.get("placement_summary_tsv"), base_dir)
        if placement_tsv is None and stage1_dir is not None:
            cand = stage1_dir / "placement_summary.tsv"
            if cand.exists():
                placement_tsv = cand

        diff_tsv = _resolve_optional_path(row.get("diff_abundance_tsv"), base_dir)
        if diff_tsv is None and stage2_dir is not None:
            cand = stage2_dir / "statistics" / "differential_abundance_results.tsv"
            if cand.exists():
                diff_tsv = cand

        strat_clr_tsv = _resolve_optional_path(row.get("stratified_clr_tsv"), base_dir)
        if strat_clr_tsv is None and stage2_dir is not None:
            norm_dir = stage2_dir / "normalization"
            if norm_dir.exists():
                for cand in sorted(norm_dir.glob("clr_wide_N_D*.tsv")):
                    if _has_stratified_columns(cand):
                        strat_clr_tsv = cand
                        break

        strat_raw_tsv = _resolve_optional_path(row.get("stratified_raw_tsv"), base_dir)
        if strat_raw_tsv is None and stage1_dir is not None:
            for cand in sorted(stage1_dir.glob("*stratified*.tsv")):
                if _has_stratified_columns(cand):
                    strat_raw_tsv = cand
                    break

        perm_txt = _resolve_optional_path(row.get("permanova_txt"), base_dir)
        if perm_txt is None and stage2_dir is not None:
            cand = stage2_dir / "diversity" / "permanova_results.txt"
            if cand.exists():
                perm_txt = cand

        cv_json = _resolve_optional_path(row.get("cv_metrics_json"), base_dir)
        if cv_json is None and stage2_dir is not None:
            for cand_name in ("cv_metrics.json", "supervised_cv_summary.json"):
                cand = stage2_dir / "machine_learning" / cand_name
                if cand.exists():
                    cv_json = cand
                    break

        orth_tsv = _resolve_optional_path(row.get("orthogonal_tsv"), base_dir)
        cons_json = _resolve_optional_path(row.get("conservation_json"), base_dir)

        bench_data = _load_json(bench_json)
        cons_data = _load_json(cons_json)
        if cons_data is None and bench_data and isinstance(bench_data.get("mass_conservation"), dict):
            cons_data = bench_data["mass_conservation"]

        records.append({
            "dataset_id": ds_id,
            "label": label,
            "stage1_dir": stage1_dir,
            "stage2_dir": stage2_dir,
            "bench": bench_data,
            "placement_tsv": placement_tsv,
            "diff_tsv": diff_tsv,
            "stratified_clr_tsv": strat_clr_tsv,
            "stratified_raw_tsv": strat_raw_tsv,
            "permanova": _parse_permanova_txt(perm_txt),
            "cv_metrics": _load_json(cv_json),
            "orthogonal_tsv": orth_tsv,
            "conservation": cons_data,
        })

    return records


# ---------------------------------------------------------------------------
# CVD & Grayscale QA Sheet Generator (--check-cvd)
# ---------------------------------------------------------------------------
# Vienot et al. (1999) / Machado linear-RGB simulation matrices (sRGB approximation)
_CVD_MATRICES: Dict[str, np.ndarray] = {
    "Deuteranopia": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ], dtype=float),
    "Protanopia": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ], dtype=float),
    "Tritanopia": np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ], dtype=float),
}


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def simulate_cvd_rgb(rgb_uint8: np.ndarray, mode: str) -> np.ndarray:
    """Simulate grayscale or color vision deficiency on an HxWx3 uint8 RGB array."""
    rgb = rgb_uint8.astype(float) / 255.0
    if mode == "Grayscale":
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        out = np.stack([lum, lum, lum], axis=-1)
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)

    mat = _CVD_MATRICES[mode]
    lin = _srgb_to_linear(rgb)
    sim_lin = np.einsum("ij,...j->...i", mat, lin)
    sim_srgb = _linear_to_srgb(sim_lin)
    return np.clip(np.round(sim_srgb * 255.0), 0, 255).astype(np.uint8)


def generate_cvd_qa_sheet(png_path: Path, out_dir: Path) -> Path:
    """
    Render a compact 2x2 companion CVD QA sheet for a plate PNG.

    Checks Grayscale, Deuteranopia, Protanopia, and Tritanopia using ``realcolor``
    when available or the built-in NumPy sRGB-to-LMS fallback.
    """
    with Image.open(png_path) as img:
        rgb = np.asarray(img.convert("RGB"))
        # Downsample very large sheets cleanly for compact QA review
        max_side = 1200
        if max(rgb.shape[:2]) > max_side:
            scale = max_side / max(rgb.shape[:2])
            resized = img.convert("RGB").resize(
                (max(1, int(rgb.shape[1] * scale)), max(1, int(rgb.shape[0] * scale))),
                Image.Resampling.LANCZOS,
            )
            rgb = np.asarray(resized)

    modes = ("Grayscale", "Deuteranopia", "Protanopia", "Tritanopia")
    engine = "NumPy linear-RGB Machado 2009"

    try:
        from pgptracker.stage3_visualization.cvd_qa import generate_cvd_qa_sheet as _s3_qa
        return _s3_qa(png_path, out_dir)
    except ImportError:
        pass

    with publication_style("elsevier_double"):
        fig, axes = plt.subplots(2, 2, figsize=journal_figsize("elsevier_double", aspect=0.72), layout="constrained")
        for ax, mode in zip(axes.ravel(), modes):
            sim = simulate_cvd_rgb(rgb, mode)
            ax.imshow(sim)
            ax.set_title(mode, loc="left", fontsize=8.0, fontweight="bold")
            ax.axis("off")

        fig.suptitle(
            f"CVD & Grayscale QA: {png_path.stem} ({engine})",
            fontsize=9.0,
            fontweight="bold",
            color=_INK_DARK,
        )
        qa_path = out_dir / f"{png_path.stem}_cvd_qa.png"
        fig.savefig(qa_path, format="png", dpi=200, facecolor="white", edgecolor="none")
        plt.close(fig)
    return qa_path


# ---------------------------------------------------------------------------
# Plate 1: Scaling & Peak RSS (UltraPlot aligned grid + Matplotlib fallback)
# ---------------------------------------------------------------------------
def build_plate1_scaling_runtime_rss(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str = "elsevier_double",
) -> List[Path]:
    """Plate 1: Wall-time breakdown and Peak RSS scaling across datasets."""
    rows = []
    for rec in records:
        bench = rec.get("bench") or {}
        inputs_sec, telemetry_sec, timings = _extract_bench_sections(bench)
        step_times = telemetry_sec.get("wall_seconds_by_step") or {}

        n_asvs = inputs_sec.get("n_input_asvs")
        peak_rss_mb = telemetry_sec.get("peak_rss_mb")
        total_wall = telemetry_sec.get("wall_seconds_total")
        if peak_rss_mb is None and total_wall is None:
            continue

        downstream_s = sum(
            float(timings.get(k, 0.0) or 0.0)
            for k in (
                "metagenome",
                "merge",
                "unstratify_pgpt",
                "stratify_classified_only",
                "stratify_keep_unclassified",
            )
        )
        hmm_s = float(step_times.get("hmmalign", 0.0) or 0.0)
        epa_s = float(step_times.get("epa_ng", 0.0) or 0.0)
        gappa_nsti_s = float(step_times.get("gappa", 0.0) or 0.0) + float(step_times.get("nsti", 0.0) or 0.0)
        hsp_s = float(step_times.get("hsp_pic", 0.0) or 0.0)
        inf_total_s = 0.0
        if (hmm_s + epa_s + gappa_nsti_s + hsp_s) == 0.0:
            inf_total_s = float(timings.get("inference_backend", 0.0) or 0.0)
        rows.append({
            "label": rec["label"],
            "n_asvs": int(n_asvs) if n_asvs is not None else 0,
            "peak_rss_gib": float(peak_rss_mb) / 1024.0 if peak_rss_mb is not None else np.nan,
            "total_wall": float(total_wall) if total_wall is not None else np.nan,
            "hmmalign": hmm_s,
            "epa_ng": epa_s,
            "gappa_nsti": gappa_nsti_s,
            "hsp_pic": hsp_s,
            "inference_total": inf_total_s,
            "downstream": downstream_s,
            "before_rss_gib": (
                float(telemetry_sec["before_rss_mb"]) / 1024.0
                if telemetry_sec.get("before_rss_mb") is not None
                else np.nan
            ),
        })

    if not rows:
        print("  [make_figures] Skipping Plate 1 (no bench_summary/stage1_summary JSONs found).")
        return []

    palette = _get_plate_palette(8)
    overrides = _resolve_typography_overrides()
    w_in, h_in = journal_figsize(journal, aspect=0.52)
    abc_fmt = "a" if JOURNAL_PRESETS[journal]["panel_case"] == "lower" else "A"

    with publication_style(journal, overrides=overrides):
        fig, (ax_a, ax_b) = plt.subplots(
            1,
            2,
            figsize=(w_in, max(h_in, 0.45 * len(rows) + 2.4)),
            gridspec_kw={"width_ratios": [1.2, 1.0]},
            layout="constrained",
        )
        _add_panel_tag(ax_a, 0, journal)
        _add_panel_tag(ax_b, 1, journal)

        # Panel a/A: Stacked horizontal wall-time breakdown
        _style_panel(ax_a, grid_axis="x")
        y_pos = np.arange(len(rows), dtype=float)
        labels = [r["label"] for r in rows]
        step_spec = [
            ("hmmalign", "hmmalign", palette[0]),
            ("epa_ng", "epa-ng", palette[5]),
            ("gappa_nsti", "gappa + NSTI", palette[4]),
            ("hsp_pic", "HSP (PIC)", palette[2]),
            ("downstream", "Metagenome + PLaBAse", palette[1]),
        ]
        if any(r["inference_total"] > 0.0 for r in rows):
            step_spec.insert(4, ("inference_total", "Inference (total)", "#64748B"))

        left = np.zeros(len(rows), dtype=float)
        for key, disp, color in step_spec:
            vals = np.array([r[key] for r in rows], dtype=float)
            ax_a.barh(y_pos, vals, left=left, color=color, edgecolor="white", linewidth=0.5, label=disp)
            left += vals

        max_x = max(float(np.max(left)), 1.0)
        annot_pt = max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.6)
        for y, tot in zip(y_pos, left):
            ax_a.text(tot + max_x * 0.02, y, f"{tot:.1f} s", va="center", ha="left", fontsize=annot_pt, color=_INK_MUTED)

        ax_a.set_yticks(y_pos)
        ax_a.set_yticklabels(labels)
        ax_a.set_xlim(0.0, max_x * 1.22)
        ax_a.set_xlabel("Wall Time (s)")
        ax_a.set_title("Stage 1 Wall-Time Breakdown", loc="left")
        ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)

        # Panel b/B: Peak RSS scaling (or before/after streaming comparison)
        _style_panel(ax_b, grid_axis="both")
        has_before = any(np.isfinite(r["before_rss_gib"]) for r in rows)
        if has_before:
            x_idx = np.arange(len(rows), dtype=float)
            w = 0.34
            before_vals = [r["before_rss_gib"] if np.isfinite(r["before_rss_gib"]) else 0.0 for r in rows]
            after_vals = [r["peak_rss_gib"] if np.isfinite(r["peak_rss_gib"]) else 0.0 for r in rows]
            ax_b.bar(x_idx - w / 2, before_vals, width=w, color=palette[5], edgecolor="white", label="Before (v1.5)")
            ax_b.bar(x_idx + w / 2, after_vals, width=w, color=palette[0], edgecolor="white", label="After (v1.6)")
            ax_b.set_xticks(x_idx)
            ax_b.set_xticklabels(labels, rotation=20, ha="right")
            ax_b.set_ylabel("Peak RSS (GiB)")
            ax_b.set_title("Peak RSS: Before vs. After", loc="left")
            ax_b.legend(loc="upper right", frameon=False)
        else:
            x_asvs = np.array([r["n_asvs"] for r in rows], dtype=float)
            y_rss = np.array([r["peak_rss_gib"] for r in rows], dtype=float)
            pt_colors = [palette[i % len(palette)] for i in range(len(rows))]
            ax_b.scatter(x_asvs, y_rss, s=54, c=pt_colors, edgecolors="white", linewidths=0.65, zorder=3)
            ax_b.margins(0.24)
            ax_b.set_ylim(bottom=0.0)

            lbls = [
                f"{r['label']} ({r['peak_rss_gib']:.2f} GiB)"
                for r in rows
                if np.isfinite(r["peak_rss_gib"])
            ]
            vx = [r["n_asvs"] for r in rows if np.isfinite(r["peak_rss_gib"])]
            vy = [r["peak_rss_gib"] for r in rows if np.isfinite(r["peak_rss_gib"])]
            label_points_no_overlap(ax_b, lbls, vx, vy, fontsize=annot_pt, color=_INK_DARK)
            ax_b.set_xlabel("Input ASVs")
            ax_b.set_ylabel("Peak RSS (GiB)")
            ax_b.set_title("Peak Memory Scaling vs. ASV Count", loc="left")

        return export_figure(fig, "fig1_scaling_runtime_rss", out_dir, formats=formats, dpi=dpi)


# ---------------------------------------------------------------------------
# Plate 2: Taxon-Function Stratification (Marsilea / pyCirclize + fallback)
# ---------------------------------------------------------------------------
def _collect_nsti_domain_data(
    records: List[Dict[str, Any]],
    palette: List[str],
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, np.ndarray, str]]]:
    """Collect dual-domain Archaea assignment counts and per-domain NSTI distributions."""
    domain_rows: List[Dict[str, Any]] = []
    nsti_groups: List[Tuple[str, np.ndarray, str]] = []
    for rec in records:
        inputs_sec, _, _ = _extract_bench_sections(rec.get("bench"))
        n_bac = inputs_sec.get("n_bacteria_assigned")
        n_arc = inputs_sec.get("n_archaea_assigned")
        n_exc = inputs_sec.get("n_nsti_excluded", 0)
        has_json_dom = (n_bac is not None or n_arc is not None)
        if has_json_dom:
            domain_rows.append({
                "label": rec["label"],
                "n_bac": int(n_bac or 0),
                "n_arc": int(n_arc or 0),
                "n_nsti_exc": int(n_exc or 0),
            })

        ptsv = rec.get("placement_tsv")
        if ptsv is not None and ptsv.exists():
            try:
                df_p = pl.read_csv(ptsv, separator="\t", null_values=["NA", "nan", "NaN", "null", ""])
                if {"domain", "bac_nsti", "arc_nsti"}.issubset(df_p.columns):
                    bac_vals = (
                        df_p.filter(pl.col("domain") == "bacteria")
                        .get_column("bac_nsti")
                        .cast(pl.Float64, strict=False)
                        .drop_nulls()
                        .to_numpy()
                    )
                    bac_vals = bac_vals[np.isfinite(bac_vals)]
                    arc_vals = (
                        df_p.filter(pl.col("domain") == "archaea")
                        .get_column("arc_nsti")
                        .cast(pl.Float64, strict=False)
                        .drop_nulls()
                        .to_numpy()
                    )
                    arc_vals = arc_vals[np.isfinite(arc_vals)]
                    if bac_vals.size > 0:
                        nsti_groups.append((f"{rec['label']}\nBacteria", bac_vals, palette[0]))
                    if arc_vals.size > 0:
                        nsti_groups.append((f"{rec['label']}\nArchaea", arc_vals, palette[2]))
                    if not has_json_dom and (bac_vals.size > 0 or arc_vals.size > 0):
                        exc_from_tsv = int(np.sum(bac_vals > 1.7)) + int(np.sum(arc_vals > 1.7))
                        domain_rows.append({
                            "label": rec["label"],
                            "n_bac": int(bac_vals.size),
                            "n_arc": int(arc_vals.size),
                            "n_nsti_exc": exc_from_tsv,
                        })
            except Exception:
                pass
    return domain_rows, nsti_groups


def _render_nsti_dual_domain_figure(
    domain_rows: List[Dict[str, Any]],
    nsti_groups: List[Tuple[str, np.ndarray, str]],
    base_name: str,
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str,
    palette: List[str],
    overrides: Dict[str, Any],
) -> List[Path]:
    # Group NSTI arrays by dataset label for clean paired horizontal boxplots
    by_ds: Dict[str, Dict[str, np.ndarray]] = {}
    for raw_lbl, vals, _ in nsti_groups:
        if "\n" in raw_lbl:
            ds_lbl, dom = raw_lbl.rsplit("\n", 1)
        else:
            ds_lbl, dom = raw_lbl, "All"
        by_ds.setdefault(ds_lbl, {})[dom] = vals
    ds_order = list(by_ds.keys())

    # Align Panel A and Panel B on the exact same dataset order
    row_by_lbl = {r["label"]: r for r in domain_rows}
    if ds_order:
        plot_order = ds_order
    else:
        plot_order = [r["label"] for r in domain_rows]

    w_in, h_in = journal_figsize(journal, aspect=0.52)
    h_fig = max(h_in, 0.44 * max(len(plot_order), 2) + 1.6)
    with publication_style(journal, overrides=overrides):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(w_in, h_fig), gridspec_kw={"width_ratios": [1.0, 1.25]}, layout="constrained"
        )
        _style_panel(ax_a, grid_axis="x")
        _add_panel_tag(ax_a, 0, journal)
        annot_pt = max(5.2, float(plt.rcParams.get("font.size", 7.5)) - 1.0)

        if domain_rows:
            y_a = np.arange(len(plot_order), dtype=float)
            h_bar = 0.34
            arc_counts = [row_by_lbl[lbl]["n_arc"] if lbl in row_by_lbl else 0 for lbl in plot_order]
            exc_counts = [row_by_lbl[lbl]["n_nsti_exc"] if lbl in row_by_lbl else 0 for lbl in plot_order]
            b1 = ax_a.barh(y_a - h_bar / 2, arc_counts, height=h_bar, color=palette[2], edgecolor="white", label="Archaea Assigned")
            b2 = ax_a.barh(y_a + h_bar / 2, exc_counts, height=h_bar, color=palette[5], edgecolor="white", label="NSTI > 1.7 Excluded")
            max_w = max(max(arc_counts + exc_counts, default=1), 1)
            for bar, lbl in zip(b1, plot_order):
                if lbl not in row_by_lbl:
                    continue
                row = row_by_lbl[lbl]
                w_val = bar.get_width()
                pct = 100.0 * row["n_arc"] / max(1, row["n_bac"] + row["n_arc"])
                ax_a.text(w_val + max_w * 0.02, bar.get_y() + bar.get_height() / 2, f"{int(w_val)} ({pct:.1f}%)", va="center", ha="left", fontsize=annot_pt, color=_INK_DARK)
            for bar, lbl in zip(b2, plot_order):
                if lbl not in row_by_lbl:
                    continue
                w_val = bar.get_width()
                ax_a.text(w_val + max_w * 0.02, bar.get_y() + bar.get_height() / 2, f"{int(w_val)}", va="center", ha="left", fontsize=annot_pt, color=_INK_MUTED)
            ax_a.set_yticks(y_a)
            ax_a.set_yticklabels(plot_order, fontsize=max(5.0, annot_pt - 0.3))
            ax_a.invert_yaxis()
            ax_a.set_xlim(0, max_w * 1.38)
            ax_a.set_xlabel("ASV Count")
            ax_a.set_title("Dual-Domain Archaea Rescue", loc="left")
            ax_a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, frameon=False, fontsize=max(5.0, annot_pt - 0.4))
        else:
            ax_a.text(0.5, 0.5, "No domain summary metrics", ha="center", va="center", color=_INK_MUTED)

        _style_panel(ax_b, grid_axis="x")
        _add_panel_tag(ax_b, 1, journal)
        if ds_order:
            y_base = np.arange(len(plot_order), dtype=float)
            for dom, offset, color in (("Bacteria", -0.18, palette[0]), ("Archaea", 0.18, palette[2])):
                dom_pos = []
                dom_arrs = []
                for idx_d, ds_lbl in enumerate(plot_order):
                    if ds_lbl in by_ds and dom in by_ds[ds_lbl]:
                        dom_pos.append(y_base[idx_d] + offset)
                        dom_arrs.append(by_ds[ds_lbl][dom])
                if not dom_arrs:
                    continue
                bp_kwargs: Dict[str, Any] = {
                    "positions": dom_pos,
                    "widths": 0.30,
                    "patch_artist": True,
                    "showfliers": False,
                    "medianprops": {"color": _INK_DARK, "linewidth": 1.1},
                    "whiskerprops": {"color": _INK_MUTED, "linewidth": 0.8},
                    "capprops": {"color": _INK_MUTED, "linewidth": 0.8},
                }
                if _USE_BOXPLOT_ORIENTATION:
                    bp_kwargs["orientation"] = "horizontal"
                else:
                    bp_kwargs["vert"] = False
                bp = ax_b.boxplot(dom_arrs, **bp_kwargs)
                for patch in bp["boxes"]:
                    patch.set_facecolor(color)
                    patch.set_alpha(0.45)
                    patch.set_edgecolor(color)
                    patch.set_linewidth(0.9)
            ax_b.axvline(1.7, color="#D55E00", linestyle="--", linewidth=1.0, label="NSTI Cutoff (1.7)")
            legend_handles = [
                Patch(facecolor=palette[0], edgecolor=palette[0], alpha=0.45, label="Bacteria"),
                Patch(facecolor=palette[2], edgecolor=palette[2], alpha=0.45, label="Archaea"),
                plt.Line2D([0], [0], color="#D55E00", ls="--", lw=1.0, label="Cutoff (1.7)"),
            ]
            y_labels = []
            for ds_lbl in plot_order:
                nb = by_ds.get(ds_lbl, {}).get("Bacteria", np.array([])).size
                na = by_ds.get(ds_lbl, {}).get("Archaea", np.array([])).size
                y_labels.append(f"B={nb}, A={na}")
            ax_b.set_yticks(y_base)
            ax_b.set_yticklabels(y_labels, fontsize=max(5.0, annot_pt - 0.5))
            ax_b.invert_yaxis()
            ax_b.set_xlabel("Nearest Sequenced Taxon Index (NSTI)")
            ax_b.set_title("NSTI Distribution by Domain", loc="left")
            ax_b.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=max(5.0, annot_pt - 0.4))
        else:
            ax_b.text(0.5, 0.5, "No placement_summary.tsv available", ha="center", va="center", color=_INK_MUTED)

        return export_figure(fig, base_name, out_dir, formats=formats, dpi=dpi)


def build_plate5_nsti_dual_domain(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str = "elsevier_double",
) -> List[Path]:
    """Standalone Plate 5: Dual-domain Archaea rescue and NSTI distributions across datasets."""
    palette = _get_plate_palette(10)
    overrides = _resolve_typography_overrides()
    domain_rows, nsti_groups = _collect_nsti_domain_data(records, palette)
    if not domain_rows and not nsti_groups:
        print("  [make_figures] Skipping Plate 5 (no domain placement or NSTI data found).")
        return []
    return _render_nsti_dual_domain_figure(
        domain_rows, nsti_groups, "fig5_dual_domain_nsti", out_dir, formats, dpi, journal, palette, overrides
    )


def build_plate2_taxon_function_stratification(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str = "elsevier_double",
) -> List[Path]:
    """
    Plate 2: Stratified Taxon-Function heatmap (Marsilea / PyComplexHeatmap) paired
    with family-to-PGPT Chord diagram (pyCirclize) or fallback bars.

    When only unstratified Stage 1/2 outputs are present, renders dual-domain
    Archaea rescue and NSTI stratification panels so minimal manifests succeed.
    """
    strat_rec = next(
        (r for r in records if r.get("stratified_clr_tsv") is not None or r.get("stratified_raw_tsv") is not None),
        None,
    )
    palette = _get_plate_palette(10)
    overrides = _resolve_typography_overrides()

    if strat_rec is not None:
        return _render_plate2_stratified(strat_rec, out_dir, formats, dpi, journal, palette, overrides)

    domain_rows, nsti_groups = _collect_nsti_domain_data(records, palette)
    if not domain_rows and not nsti_groups:
        print("  [make_figures] Skipping Plate 2 (no stratified PGPT or domain placement data found).")
        return []

    return _render_nsti_dual_domain_figure(
        domain_rows,
        nsti_groups,
        "fig2_taxon_function_stratification",
        out_dir,
        formats,
        dpi,
        journal,
        palette,
        overrides,
    )


def _render_plate2_stratified(
    rec: Dict[str, Any],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str,
    palette: List[str],
    overrides: Dict[str, Any],
) -> List[Path]:
    """Render Plate 2 for stratified Taxon|PGPT tables (CLR heatmap + Chord / contribution)."""
    src_path = rec.get("stratified_clr_tsv") or rec.get("stratified_raw_tsv")
    df = pl.read_csv(src_path, separator="\t")
    sample_col = df.columns[0]
    parsed = []
    for col in df.columns[1:]:
        taxon, pgpt = split_stratified_feature(col, split_char=SPLIT_CHAR)
        if taxon is not None:
            parsed.append((col, taxon, pgpt))
    if not parsed:
        return []

    is_clr_src = (rec.get("stratified_clr_tsv") is not None) and (src_path == rec.get("stratified_clr_tsv"))
    taxa_totals: Dict[str, float] = {}
    pgpt_totals: Dict[str, float] = {}
    pair_mean: Dict[Tuple[str, str], float] = {}
    pair_strength: Dict[Tuple[str, str], float] = {}
    for col, taxon, pgpt in parsed:
        vals = df.get_column(col).cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        m_val = float(np.mean(vals))
        # For CLR tables, exp(mean_clr) recovers proportional geometric abundance (negative CLR = depleted, not strong).
        s_val = float(np.exp(np.clip(m_val, -20.0, 20.0))) if is_clr_src else float(max(0.0, m_val))
        pair_mean[(taxon, pgpt)] = pair_mean.get((taxon, pgpt), 0.0) + m_val
        pair_strength[(taxon, pgpt)] = pair_strength.get((taxon, pgpt), 0.0) + s_val
        taxa_totals[taxon] = taxa_totals.get(taxon, 0.0) + s_val
        pgpt_totals[pgpt] = pgpt_totals.get(pgpt, 0.0) + s_val

    top_taxa = [t for t, _ in sorted(taxa_totals.items(), key=lambda kv: kv[1], reverse=True)[:12]]
    top_pgpts = [p for p, _ in sorted(pgpt_totals.items(), key=lambda kv: kv[1], reverse=True)[:12]]

    heat_mat = np.zeros((len(top_pgpts), len(top_taxa)), dtype=float)
    link_mat = np.zeros((len(top_taxa), len(top_pgpts)), dtype=float)
    for r, p in enumerate(top_pgpts):
        for c, t in enumerate(top_taxa):
            heat_mat[r, c] = pair_mean.get((t, p), 0.0)
            link_mat[c, r] = pair_strength.get((t, p), 0.0)

    # Row-center and clip diverging values
    heat_centered = heat_mat - np.mean(heat_mat, axis=1, keepdims=True)
    vmax = max(1e-6, float(np.percentile(np.abs(heat_centered), 95)))
    heat_clipped = np.clip(heat_centered, -vmax, vmax)

    disp_pgpts = deduplicate_labels([format_pgpt_name(p, max_len=28) for p in top_pgpts])
    disp_taxa = deduplicate_labels([format_taxon_name(t, max_len=18) for t in top_taxa])
    categories = [_resolve_plabase_category(p) for p in top_pgpts]
    uniq_cats = sorted(set(categories))
    cat_lut = {cat: palette[i % len(palette)] for i, cat in enumerate(uniq_cats)}

    # If marsilea + pycirclize are available, also write native Marsilea / Chord companion renders
    if ma is not None and mp is not None:
        try:
            hm = ma.Heatmap(heat_clipped, cmap="RdBu_r", vmin=-vmax, vmax=vmax, label="Centered CLR", width=3.2, height=3.2)
            hm.add_left(mp.Colors(categories, palette=cat_lut, label="PLaBAse Lv2"), size=0.18, pad=0.05)
            hm.add_right(mp.Labels(disp_pgpts, fontsize=6.5))
            hm.add_bottom(mp.Labels(disp_taxa, rotation=45, fontsize=6.5))
            hm.add_legends()
            hm.render()
            export_figure(hm.figure, "fig2a_marsilea_stratified_clr", out_dir, formats=formats, dpi=dpi, tight_bbox=True)
        except Exception as exc:
            print(f"  [make_figures] Marsilea heatmap fallback triggered: {exc}")

    if Circos is not None:
        try:
            import pandas as pd
            # Aggregate link matrix from top families to coarse PLaBAse categories
            cat_mat = pd.DataFrame(0.0, index=disp_taxa, columns=uniq_cats)
            for c_idx, t_lbl in enumerate(disp_taxa):
                for r_idx, cat in enumerate(categories):
                    cat_mat.loc[t_lbl, cat] += float(link_mat[c_idx, r_idx])
            chord_cmap = {**cat_lut, **{t_lbl: "#94A3B8" for t_lbl in disp_taxa}}
            circos = Circos.initialize_from_matrix(
                cat_mat,
                space=3,
                cmap=chord_cmap,
                label_kws=dict(size=6.0, r=105, orientation="vertical"),
                link_kws=dict(alpha=0.55, ec="white", lw=0.3),
            )
            c_fig = circos.plotfig(figsize=journal_figsize(journal, aspect=0.92))
            c_fig.subplots_adjust(left=0.18, right=0.82, top=0.84, bottom=0.16)
            export_figure(c_fig, "fig2b_pycirclize_chord", out_dir, formats=formats, dpi=dpi, tight_bbox=True)
        except Exception as exc:
            print(f"  [make_figures] pyCirclize chord fallback triggered: {exc}")

    # Unified 2-panel journal plate (guaranteed in both pgptracker and pgptracker-paper envs)
    w_in, h_in = journal_figsize(journal, aspect=0.60)
    with publication_style(journal, overrides=overrides):
        fig = plt.figure(figsize=(w_in, h_in), layout="constrained")
        gs = GridSpec(1, 3, figure=fig, width_ratios=[0.08, 1.15, 1.05])
        ax_cat = fig.add_subplot(gs[0, 0])
        ax_hm = fig.add_subplot(gs[0, 1])
        ax_bar = fig.add_subplot(gs[0, 2])

        # Category color strip
        cat_rgb = np.array([matplotlib.colors.to_rgb(cat_lut[c]) for c in categories]).reshape(-1, 1, 3)
        ax_cat.imshow(cat_rgb, aspect="auto")
        ax_cat.set_yticks(np.arange(len(disp_pgpts)))
        ax_cat.set_yticklabels(disp_pgpts, fontsize=max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.8))
        ax_cat.set_xticks([])
        ax_cat.set_title("Lv2", fontsize=6.5)
        for sp in ax_cat.spines.values():
            sp.set_visible(False)

        # Panel a/A: Diverging CLR heatmap
        _add_panel_tag(ax_hm, 0, journal)
        im = ax_hm.imshow(heat_clipped, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax_hm.set_yticks([])
        ax_hm.set_xticks(np.arange(len(disp_taxa)))
        ax_hm.set_xticklabels(disp_taxa, rotation=42, ha="right", fontsize=max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.9))
        ax_hm.set_title(f"Stratified CLR Profile ({rec['label']})", loc="left")
        cbar = fig.colorbar(im, ax=ax_hm, fraction=0.045, pad=0.03)
        cbar.set_label("Centered CLR", fontsize=6.5)

        # Panel b/B: Sorted Family-to-Category contribution bars
        _style_panel(ax_bar, grid_axis="x")
        _add_panel_tag(ax_bar, 1, journal)
        y_pos = np.arange(len(disp_taxa), dtype=float)[::-1]
        left = np.zeros(len(disp_taxa), dtype=float)
        row_totals = np.maximum(np.sum(link_mat, axis=1), 1e-9)
        for cat in uniq_cats:
            cat_idx = [i for i, c in enumerate(categories) if c == cat]
            shares = 100.0 * np.sum(link_mat[:, cat_idx], axis=1) / row_totals
            ax_bar.barh(y_pos, shares, left=left, height=0.65, color=cat_lut[cat], edgecolor="white", linewidth=0.4, label=cat)
            left += shares
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(disp_taxa, fontsize=max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.9))
        ax_bar.set_xlim(0, 100)
        ax_bar.set_xlabel("Share of Stratified PGPT Signal (%)")
        ax_bar.set_title("Top Families by PGPT Category", loc="left")
        ax_bar.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)

        return export_figure(fig, "fig2_taxon_function_stratification", out_dir, formats=formats, dpi=dpi)


# ---------------------------------------------------------------------------
# Plate 3: Cross-Dataset Synthesis (Marsilea UpSet + PERMANOVA/Effect/CV)
# ---------------------------------------------------------------------------
def build_plate3_cross_dataset_synthesis(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str = "elsevier_double",
) -> List[Path]:
    """Plate 3: Shared significant PGPT UpSet plot paired with PERMANOVA R2 / effect / CV metrics."""
    per_ds: Dict[str, pl.DataFrame] = {}
    rec_by_label: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        rec_by_label[rec["label"]] = rec
        dt = rec.get("diff_tsv")
        if dt is not None and dt.exists():
            try:
                df = pl.read_csv(dt, separator="\t", null_values=["NA", "nan", "NaN", "null", ""])
                if {"Feature", "q_value"}.issubset(df.columns):
                    per_ds[rec["label"]] = df
            except Exception:
                pass

    if not per_ds:
        print("  [make_figures] Skipping Plate 3 (no differential_abundance_results.tsv found).")
        return []

    ds_names = list(per_ds.keys())
    sig_sets: Dict[str, set] = {name: set() for name in ds_names}
    mean_effects: Dict[str, float] = {}
    effect_kinds: Dict[str, str] = {}
    for name, df in per_ds.items():
        q_num = df.with_columns(pl.col("q_value").cast(pl.Float64, strict=False).alias("_q_num"))
        sig_df = q_num.filter(
            pl.col("_q_num").is_not_null() & pl.col("_q_num").is_finite() & (pl.col("_q_num") < 0.05)
        )
        sig_sets[name] = set(sig_df["Feature"].drop_nulls().cast(pl.Utf8).to_list())
        if "epsilon_sq" in df.columns:
            vals = df["epsilon_sq"].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            vals = vals[np.isfinite(vals)]
            mean_effects[name] = float(np.mean(vals)) if vals.size else 0.0
            effect_kinds[name] = "ε²"
        elif "cliffs_delta" in df.columns:
            vals = np.abs(df["cliffs_delta"].cast(pl.Float64, strict=False).drop_nulls().to_numpy())
            vals = vals[np.isfinite(vals)]
            mean_effects[name] = float(np.mean(vals)) if vals.size else 0.0
            effect_kinds[name] = "|δ|"
        else:
            mean_effects[name] = float(len(sig_sets[name])) / max(1, df.height)
            effect_kinds[name] = "sig frac"

    # Native Marsilea UpSet companion render when marsilea is installed and >= 2 non-empty sets exist
    if ma is not None and sum(1 for s in sig_sets.values() if s) >= 2:
        try:
            upset_data = ma.upset.UpsetData.from_sets(list(sig_sets.values()), sets_names=ds_names)
            us = ma.upset.Upset(upset_data, min_cardinality=1)
            us.render()
            export_figure(us.figure, "fig3a_marsilea_upset", out_dir, formats=formats, dpi=dpi, tight_bbox=True)
        except Exception as exc:
            print(f"  [make_figures] Marsilea UpSet fallback triggered: {exc}")

    # Compute exact exclusive intersections in O(total_sig_features * n_ds)
    combo_counts: Dict[Tuple[int, ...], int] = {}
    all_sig_feats = set().union(*sig_sets.values()) if sig_sets else set()
    for feat in all_sig_feats:
        bits = tuple(1 if feat in sig_sets[d] else 0 for d in ds_names)
        if any(bits):
            combo_counts[bits] = combo_counts.get(bits, 0) + 1
    intersections: List[Tuple[Tuple[int, ...], str, int]] = [
        (bits, " & ".join(ds_names[i] for i, b in enumerate(bits) if b == 1), cnt)
        for bits, cnt in combo_counts.items()
    ]
    intersections.sort(key=lambda item: item[2], reverse=True)
    intersections = intersections[:10]

    palette = _get_plate_palette(8)
    overrides = _resolve_typography_overrides()
    w_in, h_in = journal_figsize(journal, aspect=0.58)

    with publication_style(journal, overrides=overrides):
        fig = plt.figure(figsize=(w_in, h_in), layout="constrained")
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.6, 0.9])
        ax_bar = fig.add_subplot(gs[0, 0])
        ax_mat = fig.add_subplot(gs[1, 0], sharex=ax_bar)
        ax_met = fig.add_subplot(gs[:, 1])

        annot_pt = max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.8)

        # Panel a/A: UpSet intersection bars + membership dot matrix
        _style_panel(ax_bar, grid_axis="y")
        _add_panel_tag(ax_bar, 0, journal)
        if intersections:
            x_int = np.arange(len(intersections), dtype=float)
            counts = [item[2] for item in intersections]
            bar_cols = [palette[0] if sum(item[0]) > 1 else palette[4] for item in intersections]
            ax_bar.bar(x_int, counts, width=0.58, color=bar_cols, edgecolor="white")
            max_c = max(counts)
            for xi, cnt in zip(x_int, counts):
                ax_bar.text(xi, cnt + max(0.2, max_c * 0.03), str(cnt), ha="center", va="bottom", fontsize=annot_pt)
            ax_bar.set_ylim(0, max_c * 1.24 + 0.5)
            ax_bar.set_ylabel("Shared PGPTs (q < 0.05)")
            ax_bar.set_title("Cross-Dataset Significant PGPT Overlap", loc="left")
            plt.setp(ax_bar.get_xticklabels(), visible=False)

            # Dot-matrix below bars
            n_ds = len(ds_names)
            _style_panel(ax_mat, grid_axis="none")
            ax_mat.spines["left"].set_visible(False)
            ax_mat.spines["bottom"].set_visible(False)
            for xi, (bits, _, _) in enumerate(intersections):
                active_y = [row_i for row_i, b in enumerate(bits) if b == 1]
                for row_i in range(n_ds):
                    is_on = bits[row_i] == 1
                    ax_mat.scatter(
                        xi,
                        row_i,
                        s=34 if is_on else 18,
                        color=_INK_DARK if is_on else "#CBD5E0",
                        zorder=3,
                    )
                if len(active_y) >= 2:
                    ax_mat.plot([xi, xi], [min(active_y), max(active_y)], color=_INK_DARK, linewidth=1.2, zorder=2)
            ax_mat.set_yticks(np.arange(n_ds))
            ax_mat.set_yticklabels(ds_names, fontsize=annot_pt)
            ax_mat.set_xticks([])
            ax_mat.set_ylim(-0.5, n_ds - 0.5)
            ax_mat.invert_yaxis()
        else:
            ax_bar.text(0.5, 0.5, "0 features passed FDR q < 0.05", ha="center", va="center", color=_INK_MUTED)
            ax_bar.set_title("Cross-Dataset Significant PGPT Overlap", loc="left")
            ax_mat.axis("off")

        # Panel b/B: PERMANOVA R2, Mean Effect Size, and OOF CV metric across datasets
        _style_panel(ax_met, grid_axis="x")
        _add_panel_tag(ax_met, 1, journal)
        y_ds = np.arange(len(ds_names), dtype=float)
        r2_vals = []
        eff_vals = []
        cv_vals = []
        for name in ds_names:
            rec = rec_by_label[name]
            perm = rec.get("permanova") or {}
            r2_vals.append(float(perm["r_squared"]) if "r_squared" in perm else np.nan)
            eff_vals.append(mean_effects.get(name, np.nan))
            cv = rec.get("cv_metrics") or {}
            cv_nested = cv.get("metrics") if isinstance(cv.get("metrics"), dict) else {}
            cv_score = None
            for key in ("balanced_accuracy", "macro_f1", "f1_macro", "r2", "oof_balanced_accuracy"):
                cand_val = cv_nested.get(key) if key in cv_nested else cv.get(key)
                if isinstance(cand_val, (int, float)) and not isinstance(cand_val, bool) and np.isfinite(float(cand_val)):
                    cv_score = float(cand_val)
                    break
            cv_vals.append(cv_score if cv_score is not None else np.nan)

        uniq_eff_kinds = sorted(set(effect_kinds.values()))
        eff_label = (
            f"Mean Effect ({uniq_eff_kinds[0]})"
            if len(uniq_eff_kinds) == 1
            else "Mean Effect (ε² or |δ|)"
        )
        mixed_eff = len(uniq_eff_kinds) > 1
        series = [
            (eff_label, eff_vals, palette[0], -0.22),
            ("PERMANOVA R²", r2_vals, palette[2], 0.0),
            ("OOF CV Score", cv_vals, palette[1], 0.22),
        ]
        plotted_any = False
        for lbl, vals, color, offset in series:
            arr = np.asarray(vals, dtype=float)
            valid = np.isfinite(arr)
            if not np.any(valid):
                continue
            plotted_any = True
            ax_met.barh(y_ds[valid] + offset, arr[valid], height=0.20, color=color, edgecolor="white", label=lbl)
            for idx_i, (yi, vi) in enumerate(zip(y_ds[valid] + offset, arr[valid])):
                ds_idx = int(np.flatnonzero(valid)[idx_i])
                txt = f"{vi:.2f} {effect_kinds[ds_names[ds_idx]]}" if (mixed_eff and lbl == eff_label) else f"{vi:.2f}"
                ax_met.text(vi + 0.02, yi, txt, va="center", ha="left", fontsize=annot_pt, color=_INK_DARK)

        if plotted_any:
            ax_met.set_yticks(y_ds)
            ax_met.set_yticklabels(ds_names)
            ax_met.set_xlim(0.0, 1.24 if mixed_eff else 1.15)
            ax_met.set_xlabel("Metric Value (0 to 1 scale)")
            ax_met.set_title("Effect Size, PERMANOVA R² & CV", loc="left")
            ax_met.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2, frameon=False)
        else:
            ax_met.text(0.5, 0.5, "No summary metrics available", ha="center", va="center", color=_INK_MUTED)

        return export_figure(fig, "fig3_cross_dataset_synthesis", out_dir, formats=formats, dpi=dpi)


# ---------------------------------------------------------------------------
# Plate 4: Ranking Turnover & Orthogonal / Conservation Validation
# ---------------------------------------------------------------------------
def build_plate4_ranking_validation(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    journal: str = "elsevier_double",
) -> List[Path]:
    """
    Plate 4: PGPT rank shifts across datasets/conditions (bumplot + drawarrow)
    paired with orthogonal validation (qPCR / 16S-vs-shotgun) or mass-conservation QA.
    """
    per_ds: Dict[str, pl.DataFrame] = {}
    orth_df: Optional[pl.DataFrame] = None
    cons_rows = []
    for rec in records:
        dt = rec.get("diff_tsv")
        if dt is not None and dt.exists():
            try:
                df = pl.read_csv(dt, separator="\t", null_values=["NA", "nan", "NaN", "null", ""])
                if {"Feature", "q_value"}.issubset(df.columns):
                    per_ds[rec["label"]] = df
            except Exception:
                pass
        if orth_df is None and rec.get("orthogonal_tsv") is not None and rec["orthogonal_tsv"].exists():
            try:
                orth_df = pl.read_csv(rec["orthogonal_tsv"], separator="\t", null_values=["NA", "nan", "NaN", "null", ""])
            except Exception:
                pass
        cons = rec.get("conservation")
        if cons:
            cons_rows.append({
                "label": rec["label"],
                "max_abs_error": float(cons.get("max_abs_error", 0.0)),
                "tolerance": float(cons.get("tolerance", 1e-6)),
                "unclassified_pct": float(cons.get("unclassified_pct", 0.0)),
            })

    if not per_ds and orth_df is None and not cons_rows:
        print("  [make_figures] Skipping Plate 4 (no ranking, orthogonal, or conservation data found).")
        return []

    palette = _get_plate_palette(10)
    overrides = _resolve_typography_overrides()
    w_in, h_in = journal_figsize(journal, aspect=0.54)

    with publication_style(journal, overrides=overrides):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(w_in, h_in), gridspec_kw={"width_ratios": [1.15, 1.0]}, layout="constrained"
        )
        annot_pt = max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.8)

        # Panel a/A: PGPT rank shifts across datasets/conditions (bumplot or slope fallback)
        _style_panel(ax_a, grid_axis="x")
        _add_panel_tag(ax_a, 0, journal)
        if len(per_ds) >= 2:
            ds_list = list(per_ds.keys())
            shared_feats = sorted(
                set.intersection(*(set(df["Feature"].drop_nulls().cast(pl.Utf8).to_list()) for df in per_ds.values()))
            )
            if shared_feats:
                # Compute 1-based ranks per dataset (by q_value ascending nulls last, then |effect| descending)
                ranks_by_feat: Dict[str, List[float]] = {f: [] for f in shared_feats}
                for ds_name in ds_list:
                    df = per_ds[ds_name].filter(pl.col("Feature").cast(pl.Utf8).is_in(shared_feats))
                    df = df.with_columns(pl.col("q_value").cast(pl.Float64, strict=False).alias("_q_num"))
                    eff_col = "epsilon_sq" if "epsilon_sq" in df.columns else ("cliffs_delta" if "cliffs_delta" in df.columns else None)
                    if eff_col:
                        df_s = (
                            df.with_columns(pl.col(eff_col).cast(pl.Float64, strict=False).abs().alias("_abs_eff"))
                            .sort(["_q_num", "_abs_eff"], descending=[False, True], nulls_last=True)
                        )
                    else:
                        df_s = df.sort("_q_num", descending=False, nulls_last=True)
                    order_map = {str(f): i + 1 for i, f in enumerate(df_s["Feature"].to_list())}
                    for f in shared_feats:
                        ranks_by_feat[f].append(float(order_map.get(f, len(shared_feats))))

                # Pick up to 6 features with highest average rank (lowest rank number)
                top_feats = sorted(shared_feats, key=lambda f: np.mean(ranks_by_feat[f]))[:6]
                x_vals = np.arange(len(ds_list), dtype=float)
                raw_y_matrix = [ranks_by_feat[f] for f in top_feats]
                # Re-rank strictly 1..len(top_feats) per dataset so bumplot curves and labels share one exact scale
                rel_matrix = np.zeros((len(top_feats), len(ds_list)), dtype=float)
                for j in range(len(ds_list)):
                    col_vals = [raw_y_matrix[i][j] for i in range(len(top_feats))]
                    order = np.argsort(col_vals, kind="mergesort")
                    for r_pos, i_feat in enumerate(order):
                        rel_matrix[i_feat, j] = float(r_pos + 1)
                y_matrix = [rel_matrix[i].tolist() for i in range(len(top_feats))]
                feat_labels = deduplicate_labels([format_pgpt_name(f, max_len=24) for f in top_feats])
                short_ds = [n.split(" (")[0] for n in ds_list]

                used_bumplot = False
                if _bumplot_fn is not None and len(top_feats) >= 2:
                    try:
                        import pandas as pd
                        bp_df = pd.DataFrame({"_x": x_vals})
                        for lbl, ranks in zip(feat_labels, y_matrix):
                            bp_df[lbl] = ranks
                        _bumplot_fn(
                            x="_x",
                            y_columns=feat_labels,
                            data=bp_df,
                            ax=ax_a,
                            colors=palette[: len(feat_labels)],
                            plot_kwargs={"lw": 1.6},
                            scatter_kwargs={"s": 28},
                            invert_y_axis=False,
                        )
                        used_bumplot = True
                    except Exception:
                        used_bumplot = False

                if not used_bumplot:
                    for idx, (lbl, ranks) in enumerate(zip(feat_labels, y_matrix)):
                        c = palette[idx % len(palette)]
                        ax_a.plot(x_vals, ranks, "-o", color=c, linewidth=1.6, markersize=4.8, label=lbl)

                leg_handles = [
                    plt.Line2D([0], [0], color=palette[idx % len(palette)], lw=1.6, marker="o", ms=4.2, label=lbl)
                    for idx, lbl in enumerate(feat_labels)
                ]
                ax_a.set_ylim(0.5, len(top_feats) + 0.5)
                ax_a.invert_yaxis()
                ax_a.set_yticks(np.arange(1, len(top_feats) + 1))
                ax_a.set_xticks(x_vals)
                ax_a.set_xticklabels(short_ds, rotation=32, ha="right", fontsize=max(5.0, annot_pt - 0.5))
                ax_a.set_xlim(-0.35, x_vals[-1] + 0.35)
                ax_a.set_ylabel("Relative Rank (1 = top)")
                ax_a.set_title("PGPT Ranking Turnover (Top 6)", loc="left")
                ax_a.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=max(5.0, annot_pt - 0.6))
            else:
                ax_a.text(0.5, 0.5, "No shared PGPTs across datasets", ha="center", va="center", color=_INK_MUTED)
        else:
            ax_a.text(0.5, 0.5, "Need >= 2 datasets for rank turnover", ha="center", va="center", color=_INK_MUTED)
            ax_a.set_title("PGPT Ranking Turnover", loc="left")

        # Panel b/B: Orthogonal validation (qPCR / 16S vs shotgun) or mass conservation fallback
        _style_panel(ax_b, grid_axis="both")
        _add_panel_tag(ax_b, 1, journal)
        if orth_df is not None and orth_df.height > 0 and len(orth_df.columns) >= 3:
            lbl_col, x_col, y_col = orth_df.columns[0], orth_df.columns[1], orth_df.columns[2]
            xv = orth_df[x_col].cast(pl.Float64, strict=False).to_numpy()
            yv = orth_df[y_col].cast(pl.Float64, strict=False).to_numpy()
            valid = np.isfinite(xv) & np.isfinite(yv)
            ax_b.scatter(xv[valid], yv[valid], s=42, color=palette[0], edgecolors="white", linewidths=0.5, zorder=3)
            if np.sum(valid) >= 2:
                lo = float(min(np.min(xv[valid]), np.min(yv[valid])))
                hi = float(max(np.max(xv[valid]), np.max(yv[valid])))
                ax_b.plot([lo, hi], [lo, hi], "--", color="#718096", linewidth=0.9, label="Identity (y = x)")
            lbls = [format_pgpt_name(str(s), max_len=24) for s in orth_df[lbl_col].to_list()[:8]]
            label_points_no_overlap(ax_b, lbls, xv[: len(lbls)], yv[: len(lbls)], fontsize=annot_pt, color=_INK_DARK)
            ax_b.set_xlabel(x_col)
            ax_b.set_ylabel(y_col)
            ax_b.set_title("Orthogonal Validation (16S vs. Reference)", loc="left")
            ax_b.legend(loc="lower right", frameon=False)
        elif cons_rows:
            from matplotlib.ticker import LogFormatterMathtext, LogLocator
            y_pos = np.arange(len(cons_rows), dtype=float)
            errs = [max(1e-12, r["max_abs_error"]) for r in cons_rows]
            tol = cons_rows[0]["tolerance"]
            x_lo = min(1e-11, min(errs) * 0.2)
            x_hi = max(1e-4, tol * 100.0, max(errs) * 20.0)
            ax_b.hlines(y_pos, x_lo, errs, color=palette[0], linewidth=1.8)
            ax_b.scatter(errs, y_pos, color=palette[0], s=48, edgecolors="white", zorder=3)
            ax_b.axvline(tol, color="#D55E00", linestyle="--", linewidth=1.0, label=f"Tolerance ({tol:.0e})")
            ax_b.set_xscale("log")
            ax_b.set_xlim(x_lo, x_hi)
            ax_b.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=5))
            ax_b.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
            for y, r, err in zip(y_pos, cons_rows, errs):
                txt = "<1e-12" if r["max_abs_error"] < 1e-12 else f"{r['max_abs_error']:.2e}"
                ax_b.text(err * 1.6, y, txt, va="center", ha="left", fontsize=annot_pt, color=_INK_DARK)
            ax_b.set_yticks(y_pos)
            ax_b.set_yticklabels([r["label"] for r in cons_rows])
            ax_b.set_xlabel("Max Abs Conservation Error (log)")
            ax_b.set_title("Abundance Mass Conservation QA", loc="left")
            ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1, frameon=False)
        else:
            ax_b.text(0.5, 0.5, "No orthogonal or conservation data", ha="center", va="center", color=_INK_MUTED)
            ax_b.set_title("Validation Summary", loc="left")

        return export_figure(fig, "fig4_ranking_validation", out_dir, formats=formats, dpi=dpi)


def build_smoke_manifest(out_dir: Path) -> Path:
    """Create a smoke-test manifest TSV referencing finalized EMP and PRJNA686132 outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "dataset_id": "EMP",
            "label": "EMP (Soil, 66 samples)",
            "stage1_dir": str(_REPO_ROOT / "validation_v16/dual_runs/EMP_dual"),
            "stage2_dir": str(_REPO_ROOT / "validation_v16/emp/stage2/new_unstrat_clf_env_feature"),
        },
        {
            "dataset_id": "PRJNA686132",
            "label": "PRJNA686132 (Maize, 87 samples)",
            "stage1_dir": str(_REPO_ROOT / "validation_v16/dual_runs/PRJNA686132_dual"),
            "stage2_dir": str(_REPO_ROOT / "validation_v16/external/PRJNA686132/stage2/unstrat_sample_type"),
        },
    ]
    manifest_path = out_dir / "smoke_manifest.tsv"
    pl.DataFrame(rows).write_csv(manifest_path, separator="\t")
    return manifest_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="make_figures.py",
        description=(
            "Build journal-sized multi-panel publication plates from finalized "
            "PGPTracker Stage 1/2 TSV and JSON outputs without re-running the pipeline."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 scripts/paper/make_figures.py --manifest-tsv datasets.tsv --out-dir paper_figs\n"
            "  python3 scripts/paper/make_figures.py --smoke-test --journal nature_double --check-cvd\n"
        ),
    )
    parser.add_argument(
        "--manifest-tsv",
        type=Path,
        default=None,
        help="Path to datasets manifest TSV (columns: dataset_id, [label, stage1_dir, stage2_dir, ...]).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for publication plates (PDF/SVG/PNG/TIFF).",
    )
    parser.add_argument(
        "--journal",
        type=str,
        default="elsevier_double",
        choices=sorted(JOURNAL_PRESETS.keys()),
        help="Journal physical width and typography preset (default: elsevier_double).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=list(DEFAULT_PLOT_FORMATS),
        choices=["pdf", "svg", "png", "tiff"],
        help="Output image formats (default: pdf svg png).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in DPI for raster formats (default: 300).",
    )
    parser.add_argument(
        "--check-cvd",
        action="store_true",
        help="Generate a 2x2 companion grayscale + CVD simulation QA sheet per rendered PNG plate.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a smoke test against existing EMP + PRJNA686132 Stage 1/2 TSVs under validation_v16/.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    print("PGPTracker Manuscript Composite Figure Builder")
    print(f"Journal preset: {args.journal} ({JOURNAL_PRESETS[args.journal]['width_mm']:.1f} mm)")
    print("Optional publication libraries:")
    for pkg, status in _OPTIONAL_STATUS.items():
        print(f"  - {pkg}: {status}")

    if args.smoke_test:
        out_dir = args.out_dir or (_REPO_ROOT / "validation_v16/paper_figures_smoke")
        manifest_path = build_smoke_manifest(out_dir)
        print(f"\n[Smoke Test] Generated manifest: {manifest_path}")
    else:
        if args.manifest_tsv is None or args.out_dir is None:
            print("Error: --manifest-tsv and --out-dir are required unless --smoke-test is set.", file=sys.stderr)
            return 2
        manifest_path = args.manifest_tsv
        out_dir = args.out_dir

    if not manifest_path.exists():
        print(f"Error: Manifest TSV not found: {manifest_path}", file=sys.stderr)
        return 1

    records = load_dataset_records(manifest_path)
    print(f"Loaded {len(records)} dataset(s) from {manifest_path}: {[r['dataset_id'] for r in records]}")

    # Ensure PNG is generated if --check-cvd is requested
    run_formats = list(args.formats)
    if args.check_cvd and "png" not in [f.lower() for f in run_formats]:
        run_formats.append("png")

    generated: List[Path] = []
    generated.extend(build_plate1_scaling_runtime_rss(records, out_dir, run_formats, args.dpi, journal=args.journal))
    generated.extend(build_plate2_taxon_function_stratification(records, out_dir, run_formats, args.dpi, journal=args.journal))
    has_stratified = any(
        r.get("stratified_clr_tsv") is not None or r.get("stratified_raw_tsv") is not None
        for r in records
    )
    if has_stratified:
        generated.extend(build_plate5_nsti_dual_domain(records, out_dir, run_formats, args.dpi, journal=args.journal))
    generated.extend(build_plate3_cross_dataset_synthesis(records, out_dir, run_formats, args.dpi, journal=args.journal))
    generated.extend(build_plate4_ranking_validation(records, out_dir, run_formats, args.dpi, journal=args.journal))

    qa_sheets: List[Path] = []
    if args.check_cvd:
        for p in generated:
            if p.suffix.lower() == ".png" and not p.stem.endswith("_cvd_qa"):
                qa_sheets.append(generate_cvd_qa_sheet(p, out_dir))

    print(f"\nGenerated {len(generated)} figure file(s) in {out_dir}:")
    for p in generated:
        size_kb = p.stat().st_size / 1024.0
        print(f"  -> {p.name} ({size_kb:.1f} KiB)")

    if qa_sheets:
        print(f"\nGenerated {len(qa_sheets)} CVD QA sheet(s):")
        for p in qa_sheets:
            size_kb = p.stat().st_size / 1024.0
            print(f"  -> {p.name} ({size_kb:.1f} KiB)")

    if args.smoke_test:
        expected_stems = {
            "fig1_scaling_runtime_rss",
            "fig2_taxon_function_stratification",
            "fig3_cross_dataset_synthesis",
            "fig4_ranking_validation",
        }
        produced_stems = {p.stem for p in generated if p.stat().st_size > 0}
        missing = expected_stems - produced_stems
        if missing:
            print(f"[Smoke Test] FAILED: missing expected plates: {sorted(missing)}", file=sys.stderr)
            return 1
        print("[Smoke Test] PASS: all 4 composite plates rendered cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
