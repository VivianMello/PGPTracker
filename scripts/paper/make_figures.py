#!/usr/bin/env python3
"""
Manuscript composite figure builder for PGPTracker v1.6.

Reads finalized Stage 1 and Stage 2 TSV/JSON outputs across multiple datasets
(via ``--manifest-tsv``) and renders 300 DPI multi-panel composite figures
(PNG, PDF, SVG) without re-running Stage 1 or Stage 2.

Optional styling packages (``cmcrameri``, ``adjustText``, ``patchworklib``,
``upsetplot``) are imported opportunistically ONLY in this script with clean
Matplotlib fallbacks so core PGPTracker dependencies remain lightweight.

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
    conservation_json       Optional JSON containing mass_conservation metrics
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

# Allow direct invocation from repo root without editable install issues
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pgptracker.stage2_analysis.plot_labels import deduplicate_labels, format_pgpt_name  # noqa: E402
from pgptracker.stage2_analysis.visualizations import (  # noqa: E402
    OKABE_ITO_PALETTE,
    apply_publication_theme,
)

# ---------------------------------------------------------------------------
# Optional manuscript-only styling packages (strictly outside requirements.txt)
# ---------------------------------------------------------------------------
_OPTIONAL_STATUS: Dict[str, str] = {}

try:
    import cmcrameri.cm as cmc  # type: ignore
    _OPTIONAL_STATUS["cmcrameri"] = "available"
except ImportError:
    cmc = None
    _OPTIONAL_STATUS["cmcrameri"] = "fallback (using Matplotlib viridis/RdBu_r)"

try:
    from adjustText import adjust_text  # type: ignore
    _OPTIONAL_STATUS["adjustText"] = "available"
except ImportError:
    adjust_text = None
    _OPTIONAL_STATUS["adjustText"] = "fallback (using deterministic Matplotlib offsets)"

try:
    import patchworklib as pw  # type: ignore
    _OPTIONAL_STATUS["patchworklib"] = "available"
except ImportError:
    pw = None
    _OPTIONAL_STATUS["patchworklib"] = "fallback (using Matplotlib GridSpec)"

try:
    import upsetplot  # type: ignore
    _OPTIONAL_STATUS["upsetplot"] = "available"
except ImportError:
    upsetplot = None
    _OPTIONAL_STATUS["upsetplot"] = "fallback (using horizontal intersection bar + dot matrix)"

_MPL_VERSION = tuple(
    int(part) for part in matplotlib.__version__.split(".")[:2] if part.isdigit()
)
_USE_BOXPLOT_ORIENTATION = _MPL_VERSION >= (3, 10)

_INK_DARK = "#1A202C"
_INK_MUTED = "#4A5568"
_SPINE_COLOR = "#2D3748"
_GRID_COLOR = "#E2E8F0"


def _style_panel(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_SPINE_COLOR)
    ax.spines["bottom"].set_color(_SPINE_COLOR)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=_GRID_COLOR, linestyle="--", linewidth=0.65, alpha=0.85)
    else:
        ax.grid(False)


def _add_panel_tag(ax: plt.Axes, tag: str) -> None:
    ax.text(
        -0.12,
        1.07,
        tag,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=_INK_DARK,
        va="bottom",
        ha="left",
    )


def _save_composite(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        if ext not in ("png", "pdf", "svg"):
            continue
        path = out_dir / f"{stem}.{ext}"
        fig.savefig(
            path,
            format=ext,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.18,
            facecolor="white",
            edgecolor="none",
        )
        written.append(path)
    plt.close(fig)
    return written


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
            for cand in ("bench_summary.json", "stage1_summary.json"):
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
            "conservation": cons_data,
        })

    return records


# ---------------------------------------------------------------------------
# Figure 1: Runtime breakdown and Peak RSS scaling across datasets
# ---------------------------------------------------------------------------
def build_fig1_scaling_runtime_rss(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    """Composite Figure 1: Stage 1 step wall-time breakdown (A) and Peak RSS scaling (B)."""
    rows = []
    for rec in records:
        bench = rec.get("bench") or {}
        metrics = bench.get("metrics") if isinstance(bench.get("metrics"), dict) else bench
        step_times = metrics.get("wall_seconds_by_step") or {}
        timings = bench.get("timings_seconds") or {}

        n_asvs = metrics.get("n_input_asvs") or bench.get("n_input_asvs")
        peak_rss_mb = bench.get("peak_rss_mb") or metrics.get("peak_rss_mb")
        total_wall = bench.get("wall_seconds_total") or metrics.get("wall_seconds_total")

        if peak_rss_mb is None and total_wall is None:
            continue

        downstream_s = sum(
            float(timings.get(k, 0.0) or 0.0)
            for k in ("metagenome", "merge", "unstratify_pgpt", "stratify_classified_only", "stratify_keep_unclassified")
        )
        rows.append({
            "label": rec["label"],
            "n_asvs": int(n_asvs) if n_asvs is not None else 0,
            "peak_rss_gib": float(peak_rss_mb) / 1024.0 if peak_rss_mb is not None else np.nan,
            "total_wall": float(total_wall) if total_wall is not None else np.nan,
            "hmmalign": float(step_times.get("hmmalign", 0.0) or 0.0),
            "epa_ng": float(step_times.get("epa_ng", 0.0) or 0.0),
            "gappa_nsti": float(step_times.get("gappa", 0.0) or 0.0) + float(step_times.get("nsti", 0.0) or 0.0),
            "hsp_pic": float(step_times.get("hsp_pic", 0.0) or 0.0),
            "downstream": downstream_s,
        })

    if not rows:
        print("  [make_figures] Skipping Fig 1 (no bench_summary/stage1_summary JSONs found).")
        return []

    fig = plt.figure(figsize=(12.2, max(4.6, 0.72 * len(rows) + 3.2)))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel A: Stacked horizontal wall-time breakdown
    _style_panel(ax_a, grid_axis="x")
    _add_panel_tag(ax_a, "A")

    y_pos = np.arange(len(rows), dtype=float)
    labels = [r["label"] for r in rows]
    step_spec = [
        ("hmmalign", "hmmalign", OKABE_ITO_PALETTE[0]),
        ("epa_ng", "epa-ng", OKABE_ITO_PALETTE[5]),
        ("gappa_nsti", "gappa + NSTI", OKABE_ITO_PALETTE[4]),
        ("hsp_pic", "HSP (PIC)", OKABE_ITO_PALETTE[2]),
        ("downstream", "Metagenome + PLaBAse", OKABE_ITO_PALETTE[1]),
    ]

    left = np.zeros(len(rows), dtype=float)
    for key, disp, color in step_spec:
        vals = np.array([r[key] for r in rows], dtype=float)
        ax_a.barh(y_pos, vals, left=left, height=0.58, color=color, edgecolor="white", linewidth=0.6, label=disp)
        left += vals

    max_x = max(float(np.max(left)), 1.0)
    for y, tot in zip(y_pos, left):
        ax_a.text(tot + max_x * 0.02, y, f"{tot:.1f} s", va="center", ha="left", fontsize=8.5, color=_INK_MUTED)

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels)
    ax_a.set_xlim(0.0, max_x * 1.18)
    ax_a.set_xlabel("Wall Time (s)")
    ax_a.set_title("Stage 1 Wall-Time Breakdown", loc="left", fontsize=11.5, fontweight="bold")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8.4)

    # Panel B: Peak RSS (GiB) vs Input ASVs
    _style_panel(ax_b, grid_axis="both")
    _add_panel_tag(ax_b, "B")

    x_asvs = np.array([r["n_asvs"] for r in rows], dtype=float)
    y_rss = np.array([r["peak_rss_gib"] for r in rows], dtype=float)
    colors = [OKABE_ITO_PALETTE[i % len(OKABE_ITO_PALETTE)] for i in range(len(rows))]

    ax_b.scatter(x_asvs, y_rss, s=85, c=colors, edgecolors="white", linewidths=0.8, zorder=3)
    texts = []
    for r, xv, yv in zip(rows, x_asvs, y_rss):
        if np.isfinite(yv):
            lbl = f"{r['label']}\n({yv:.2f} GiB, {r['total_wall']:.0f}s)"
            t = ax_b.text(xv, yv, lbl, fontsize=8.2, color=_INK_DARK, ha="left", va="bottom")
            texts.append(t)

    if adjust_text is not None and len(texts) > 1:
        adjust_text(texts, ax=ax_b, arrowprops=dict(arrowstyle="-", color="#718096", lw=0.7))
    else:
        # Clean deterministic offsets so labels stay separated
        y_span = max(float(np.nanmax(y_rss) - np.nanmin(y_rss)), 2.0)
        x_span = max(float(np.nanmax(x_asvs) - np.nanmin(x_asvs)), 500.0)
        for idx, t in enumerate(texts):
            tx, ty = t.get_position()
            t.set_position((tx + x_span * 0.03, ty + (0.06 if idx % 2 == 0 else -0.10) * y_span))

    ax_b.margins(0.24)
    ax_b.set_ylim(bottom=0.0)
    ax_b.set_xlabel("Input ASVs")
    ax_b.set_ylabel("Peak RSS (GiB)")
    ax_b.set_title("Peak Memory Scaling vs. ASV Count", loc="left", fontsize=11.5, fontweight="bold")

    fig.suptitle("PGPTracker v1.6 Runtime and Memory Scaling", y=1.03, fontsize=13.5, fontweight="bold", color=_INK_DARK)
    return _save_composite(fig, out_dir, "fig1_scaling_runtime_rss", formats, dpi)


# ---------------------------------------------------------------------------
# Figure 2: Archaea rescue and NSTI distribution summary
# ---------------------------------------------------------------------------
def build_fig2_archaea_nsti_summary(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    """Composite Figure 2: Dual-domain archaea summary (A) and NSTI distribution by domain (B)."""
    domain_rows = []
    nsti_groups: List[Tuple[str, np.ndarray, str]] = []

    for rec in records:
        bench = rec.get("bench") or {}
        metrics = bench.get("metrics") if isinstance(bench.get("metrics"), dict) else bench
        n_bac = metrics.get("n_bacteria_assigned")
        n_arc = metrics.get("n_archaea_assigned")
        n_exc = metrics.get("n_nsti_excluded", 0)
        if n_bac is not None or n_arc is not None:
            gg2 = bench.get("gg2_archaea_crosscheck") or {}
            domain_rows.append({
                "label": rec["label"],
                "n_bac": int(n_bac or 0),
                "n_arc": int(n_arc or 0),
                "n_nsti_exc": int(n_exc or 0),
                "gg2_recall": gg2.get("gg2_archaea_assigned_to_archaea_pct"),
            })

        ptsv = rec.get("placement_tsv")
        if ptsv is not None and ptsv.exists():
            try:
                df_p = pl.read_csv(ptsv, separator="\t", null_values=["NA", "nan", ""])
                if {"domain", "bac_nsti", "arc_nsti"}.issubset(df_p.columns):
                    bac_vals = (
                        df_p.filter(pl.col("domain") == "bacteria")
                        .get_column("bac_nsti")
                        .cast(pl.Float64, strict=False)
                        .drop_nulls()
                        .to_numpy()
                    )
                    arc_vals = (
                        df_p.filter(pl.col("domain") == "archaea")
                        .get_column("arc_nsti")
                        .cast(pl.Float64, strict=False)
                        .drop_nulls()
                        .to_numpy()
                    )
                    if bac_vals.size > 0:
                        nsti_groups.append((f"{rec['label']}\nBacteria", bac_vals, OKABE_ITO_PALETTE[0]))
                    if arc_vals.size > 0:
                        nsti_groups.append((f"{rec['label']}\nArchaea", arc_vals, OKABE_ITO_PALETTE[2]))
            except Exception:
                pass

    if not domain_rows and not nsti_groups:
        print("  [make_figures] Skipping Fig 2 (no domain/placement_summary data found).")
        return []

    fig = plt.figure(figsize=(12.2, 5.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.2], wspace=0.30)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel A: Archaea assigned and NSTI-excluded counts per dataset
    _style_panel(ax_a, grid_axis="y")
    _add_panel_tag(ax_a, "A")
    if domain_rows:
        x = np.arange(len(domain_rows), dtype=float)
        width = 0.34
        arc_counts = [r["n_arc"] for r in domain_rows]
        exc_counts = [r["n_nsti_exc"] for r in domain_rows]

        b1 = ax_a.bar(x - width / 2, arc_counts, width=width, color=OKABE_ITO_PALETTE[2], edgecolor="white", label="Archaea Assigned")
        b2 = ax_a.bar(x + width / 2, exc_counts, width=width, color=OKABE_ITO_PALETTE[5], edgecolor="white", label="NSTI > 1.7 Excluded")

        max_h = max(max(arc_counts + exc_counts, default=1), 1)
        for bar, row in zip(b1, domain_rows):
            h = bar.get_height()
            pct = 100.0 * row["n_arc"] / max(1, row["n_bac"] + row["n_arc"])
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + max_h * 0.02, f"{int(h)}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.0, color=_INK_DARK)
        for bar in b2:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + max_h * 0.02, f"{int(h)}", ha="center", va="bottom", fontsize=8.0, color=_INK_MUTED)

        ax_a.set_xticks(x)
        ax_a.set_xticklabels([r["label"] for r in domain_rows])
        ax_a.set_ylim(0, max_h * 1.28)
        ax_a.set_ylabel("ASV Count")
        ax_a.set_title("Archaea Rescue & NSTI Filtering", loc="left", fontsize=11.5, fontweight="bold")
        ax_a.legend(loc="upper right", frameon=False, fontsize=8.5)
    else:
        ax_a.text(0.5, 0.5, "No domain summary metrics", ha="center", va="center", color=_INK_MUTED)

    # Panel B: NSTI distribution by dataset and domain
    _style_panel(ax_b, grid_axis="y")
    _add_panel_tag(ax_b, "B")
    if nsti_groups:
        positions = np.arange(1, len(nsti_groups) + 1, dtype=float)
        arrays = [g[1] for g in nsti_groups]
        bp_kwargs: Dict[str, Any] = {
            "positions": positions,
            "widths": 0.5,
            "patch_artist": True,
            "showfliers": False,
            "medianprops": {"color": _INK_DARK, "linewidth": 1.6},
            "whiskerprops": {"color": _INK_MUTED, "linewidth": 1.1},
            "capprops": {"color": _INK_MUTED, "linewidth": 1.1},
        }
        if _USE_BOXPLOT_ORIENTATION:
            bp_kwargs["orientation"] = "vertical"
        else:
            bp_kwargs["vert"] = True

        bp = ax_b.boxplot(arrays, **bp_kwargs)
        for patch, (_, _, color) in zip(bp["boxes"], nsti_groups):
            patch.set_facecolor(color)
            patch.set_alpha(0.40)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.2)

        ax_b.axhline(1.7, color="#D55E00", linestyle="--", linewidth=1.2, label="NSTI Cutoff (1.7)")
        ax_b.set_xticks(positions)
        ax_b.set_xticklabels([f"{g[0]}\n(n={g[1].size})" for g in nsti_groups], fontsize=8.4)
        ax_b.set_ylabel("Nearest Sequenced Taxon Index (NSTI)")
        ax_b.set_title("NSTI Distribution by Assigned Domain", loc="left", fontsize=11.5, fontweight="bold")
        ax_b.legend(loc="upper right", frameon=False, fontsize=8.5)
    else:
        ax_b.text(0.5, 0.5, "No placement_summary.tsv available", ha="center", va="center", color=_INK_MUTED)

    fig.suptitle("Dual-Domain Placement & Archaea Summary", y=1.03, fontsize=13.5, fontweight="bold", color=_INK_DARK)
    return _save_composite(fig, out_dir, "fig2_archaea_nsti_summary", formats, dpi)


# ---------------------------------------------------------------------------
# Figure 3: Cross-dataset differential PGPT heatmap + overlap / UpSet
# ---------------------------------------------------------------------------
def build_fig3_cross_dataset_effects(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
    top_n_pgpts: int = 20,
) -> List[Path]:
    """Composite Figure 3: Cross-dataset PGPT significance/effect heatmap (A) and overlap (B)."""
    per_ds: Dict[str, pl.DataFrame] = {}
    for rec in records:
        dt = rec.get("diff_tsv")
        if dt is not None and dt.exists():
            try:
                df = pl.read_csv(dt, separator="\t")
                if {"Feature", "q_value"}.issubset(df.columns):
                    per_ds[rec["label"]] = df
            except Exception:
                pass

    if not per_ds:
        print("  [make_figures] Skipping Fig 3 (no differential_abundance_results.tsv found).")
        return []

    ds_names = list(per_ds.keys())
    all_features = sorted({
        str(f)
        for df in per_ds.values()
        for f in df["Feature"].drop_nulls().to_list()
    })

    # Prefer epsilon_sq if present across ALL loaded datasets, else use -log10(q_value) capped at 10
    use_eps = all("epsilon_sq" in df.columns for df in per_ds.values())
    score_mat = np.full((len(all_features), len(ds_names)), np.nan, dtype=float)
    q_mat = np.full((len(all_features), len(ds_names)), np.nan, dtype=float)

    sig_sets: Dict[str, set] = {name: set() for name in ds_names}
    feat_idx = {f: i for i, f in enumerate(all_features)}

    for c_idx, name in enumerate(ds_names):
        df = per_ds[name]
        for row in df.iter_rows(named=True):
            f = str(row["Feature"])
            r_idx = feat_idx.get(f)
            if r_idx is None:
                continue
            qv = row.get("q_value")
            if qv is not None and np.isfinite(float(qv)):
                qf = float(qv)
                q_mat[r_idx, c_idx] = qf
                if qf < 0.05:
                    sig_sets[name].add(f)
                if use_eps and row.get("epsilon_sq") is not None:
                    score_mat[r_idx, c_idx] = float(row["epsilon_sq"])
                else:
                    score_mat[r_idx, c_idx] = min(10.0, -np.log10(max(qf, 1e-10)))

    # Rank features by number of datasets significant, then mean score
    sig_counts = np.sum(np.where(np.isfinite(q_mat), q_mat < 0.05, False), axis=1)
    mean_scores = np.nanmean(np.where(np.isfinite(score_mat), score_mat, 0.0), axis=1)
    rank_order = np.lexsort((-mean_scores, -sig_counts))[:top_n_pgpts]

    sel_feats = [all_features[i] for i in rank_order]
    sel_scores = score_mat[rank_order, :]
    sel_q = q_mat[rank_order, :]
    disp_feats = deduplicate_labels([format_pgpt_name(f, max_len=38) for f in sel_feats])

    fig_h = max(6.2, 0.31 * len(sel_feats) + 2.0)
    fig = plt.figure(figsize=(13.0, fig_h))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.40)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel A: Cross-dataset heatmap
    _add_panel_tag(ax_a, "A")
    cmap = cmc.batlow if cmc is not None else plt.get_cmap("viridis")
    vmax = 1.0 if use_eps else max(2.0, float(np.nanmax(sel_scores)) if np.isfinite(sel_scores).any() else 5.0)
    im = ax_a.imshow(np.nan_to_num(sel_scores, nan=0.0), aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax)

    ax_a.set_yticks(np.arange(len(disp_feats)))
    ax_a.set_yticklabels(disp_feats, fontsize=8.4)
    ax_a.set_xticks(np.arange(len(ds_names)))
    ax_a.set_xticklabels(ds_names, rotation=25, ha="right", fontsize=9.0)
    ax_a.set_title("Top Recurrent PGPT Effects Across Datasets", loc="left", fontsize=11.5, fontweight="bold")

    # Add FDR significance stars
    for r in range(sel_q.shape[0]):
        for c in range(sel_q.shape[1]):
            qv = sel_q[r, c]
            if np.isfinite(qv) and qv < 0.05:
                star = "***" if qv < 0.001 else ("**" if qv < 0.01 else "*")
                val_norm = (sel_scores[r, c] / vmax) if vmax > 0 and np.isfinite(sel_scores[r, c]) else 0.0
                txt_col = "white" if val_norm < 0.58 else _INK_DARK
                ax_a.text(c, r, star, ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax_a, fraction=0.045, pad=0.03)
    cbar.set_label("Epsilon-squared (ε²)" if use_eps else "-log10(FDR q-value), capped at 10", fontsize=8.8)

    # Panel B: Cross-dataset significant PGPT overlap (UpSet-style intersection bars)
    _style_panel(ax_b, grid_axis="x")
    _add_panel_tag(ax_b, "B")

    # Compute exact exclusive intersections across non-empty combinations of datasets
    intersections: List[Tuple[str, int]] = []
    n_ds = len(ds_names)
    for bits in itertools.product([0, 1], repeat=n_ds):
        if sum(bits) == 0:
            continue
        included = [ds_names[i] for i, b in enumerate(bits) if b == 1]
        excluded = [ds_names[i] for i, b in enumerate(bits) if b == 0]
        members = set.intersection(*(sig_sets[d] for d in included))
        for d in excluded:
            members = members - sig_sets[d]
        if members:
            lbl = " ∩ ".join(included)
            intersections.append((lbl, len(members)))

    intersections.sort(key=lambda kv: kv[1], reverse=True)
    intersections = intersections[:12]

    if intersections:
        y_int = np.arange(len(intersections), dtype=float)
        counts = [kv[1] for kv in intersections]
        int_labels = [kv[0] for kv in intersections]
        bar_cols = [
            OKABE_ITO_PALETTE[0] if "∩" in lbl else OKABE_ITO_PALETTE[4]
            for lbl in int_labels
        ]
        ax_b.barh(y_int[::-1], counts, height=0.58, color=bar_cols, edgecolor="white")
        max_c = max(counts)
        for y, cnt in zip(y_int[::-1], counts):
            ax_b.text(cnt + max(0.3, max_c * 0.03), y, str(cnt), va="center", ha="left", fontsize=8.6, color=_INK_DARK)
        ax_b.set_yticks(y_int[::-1])
        ax_b.set_yticklabels(int_labels, fontsize=8.6)
        ax_b.set_xlim(0, max_c * 1.22 + 1)
        ax_b.set_xlabel("Significant PGPT Count (FDR q < 0.05)")
        note = "upsetplot active" if upsetplot is not None else "UpSet fallback"
        ax_b.set_title(f"Significant PGPT Overlap ({note})", loc="left", fontsize=11.5, fontweight="bold")
    else:
        ax_b.text(0.5, 0.5, "0 features passed FDR q < 0.05 across datasets", ha="center", va="center", color=_INK_MUTED)
        ax_b.set_title("Significant PGPT Overlap", loc="left", fontsize=11.5, fontweight="bold")

    fig.suptitle("Cross-Dataset PGPT Differential Abundance Summary", y=1.02, fontsize=13.5, fontweight="bold", color=_INK_DARK)
    return _save_composite(fig, out_dir, "fig3_cross_dataset_effects", formats, dpi)


# ---------------------------------------------------------------------------
# Figure 4: Mass conservation and classified vs unclassified taxonomic share
# ---------------------------------------------------------------------------
def build_fig4_conservation_summary(
    records: List[Dict[str, Any]],
    out_dir: Path,
    formats: Sequence[str],
    dpi: int,
) -> List[Path]:
    """Composite Figure 4: Mass conservation error vs tolerance (A) and classified share (B)."""
    rows = []
    for rec in records:
        cons = rec.get("conservation")
        if not cons:
            continue
        rows.append({
            "label": rec["label"],
            "max_abs_error": float(cons.get("max_abs_error", 0.0)),
            "tolerance": float(cons.get("tolerance", 1e-6)),
            "unclassified_pct": float(cons.get("unclassified_pct", 0.0)),
            "classified_pct": 100.0 - float(cons.get("unclassified_pct", 0.0)),
        })

    if not rows:
        print("  [make_figures] Skipping Fig 4 (no mass_conservation metrics found).")
        return []

    fig = plt.figure(figsize=(11.8, max(4.4, 0.7 * len(rows) + 2.8)))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    y_pos = np.arange(len(rows), dtype=float)
    labels = [r["label"] for r in rows]

    # Panel A: Max abs conservation error on log10 scale
    _style_panel(ax_a, grid_axis="x")
    _add_panel_tag(ax_a, "A")

    errs = [max(1e-16, r["max_abs_error"]) for r in rows]
    tol = rows[0]["tolerance"]
    ax_a.hlines(y_pos, 1e-16, errs, color=OKABE_ITO_PALETTE[0], linewidth=2.2)
    ax_a.scatter(errs, y_pos, color=OKABE_ITO_PALETTE[0], s=68, edgecolors="white", zorder=3)
    ax_a.axvline(tol, color="#D55E00", linestyle="--", linewidth=1.3, label=f"Tolerance ({tol:.0e})")
    ax_a.set_xscale("log")
    ax_a.set_xlim(1e-12, 1e-4)
    for y, err in zip(y_pos, errs):
        ax_a.text(err * 1.8, y, f"{err:.2e}", va="center", ha="left", fontsize=8.3, color=_INK_DARK)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels)
    ax_a.set_xlabel("Max Absolute Conservation Error (log scale)")
    ax_a.set_title("Unstratified vs. Stratified Mass Conservation", loc="left", fontsize=11.5, fontweight="bold")
    ax_a.legend(loc="lower right", frameon=False, fontsize=8.5)

    # Panel B: Classified vs Unclassified Family share (100% stacked)
    _style_panel(ax_b, grid_axis="x")
    _add_panel_tag(ax_b, "B")

    cls_vals = np.array([r["classified_pct"] for r in rows], dtype=float)
    unc_vals = np.array([r["unclassified_pct"] for r in rows], dtype=float)
    ax_b.barh(y_pos, cls_vals, height=0.55, color=OKABE_ITO_PALETTE[2], edgecolor="white", label="Classified Family")
    ax_b.barh(y_pos, unc_vals, left=cls_vals, height=0.55, color="#CBD5E0", edgecolor="white", label="Unclassified Family")

    for y, c_pct, u_pct in zip(y_pos, cls_vals, unc_vals):
        ax_b.text(c_pct * 0.5, y, f"{c_pct:.1f}%", va="center", ha="center", fontsize=8.4, color="white", fontweight="bold")
        if u_pct >= 4.0:
            ax_b.text(c_pct + u_pct * 0.5, y, f"{u_pct:.1f}%", va="center", ha="center", fontsize=8.0, color=_INK_DARK)

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels)
    ax_b.set_xlim(0.0, 100.0)
    ax_b.set_xlabel("Share of Total PGPT Abundance (%)")
    ax_b.set_title("Taxonomic Assignment Coverage (Family)", loc="left", fontsize=11.5, fontweight="bold")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.6)

    fig.suptitle("Abundance Mass Conservation Summary", y=1.03, fontsize=13.5, fontweight="bold", color=_INK_DARK)
    return _save_composite(fig, out_dir, "fig4_conservation_summary", formats, dpi)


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
            "Build publication-ready 300 DPI multi-panel composite figures from finalized "
            "PGPTracker Stage 1/2 TSV and JSON outputs without re-running the pipeline."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 scripts/paper/make_figures.py --manifest-tsv datasets.tsv --out-dir paper_figs\n"
            "  python3 scripts/paper/make_figures.py --smoke-test --out-dir validation_v16/paper_figs_smoke\n"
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
        help="Output directory for composite figures (PNG/PDF/SVG).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf", "svg"],
        choices=["png", "pdf", "svg"],
        help="Output image formats (default: png pdf svg).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution in DPI for raster formats (default: 300).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a smoke test against existing EMP + PRJNA686132 Stage 1/2 TSVs under validation_v16/.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    apply_publication_theme()

    print("PGPTracker Manuscript Composite Figure Builder")
    print("Optional styling packages:")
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

    generated: List[Path] = []
    generated.extend(build_fig1_scaling_runtime_rss(records, out_dir, args.formats, args.dpi))
    generated.extend(build_fig2_archaea_nsti_summary(records, out_dir, args.formats, args.dpi))
    generated.extend(build_fig3_cross_dataset_effects(records, out_dir, args.formats, args.dpi))
    generated.extend(build_fig4_conservation_summary(records, out_dir, args.formats, args.dpi))

    print(f"\nGenerated {len(generated)} figure file(s) in {out_dir}:")
    for p in generated:
        size_kb = p.stat().st_size / 1024.0
        print(f"  -> {p.name} ({size_kb:.1f} KiB)")

    if args.smoke_test:
        expected_stems = {
            "fig1_scaling_runtime_rss",
            "fig2_archaea_nsti_summary",
            "fig3_cross_dataset_effects",
            "fig4_conservation_summary",
        }
        produced_stems = {p.stem for p in generated if p.stat().st_size > 0}
        missing = expected_stems - produced_stems
        if missing:
            print(f"[Smoke Test] FAILED: missing expected figures: {sorted(missing)}", file=sys.stderr)
            return 1
        print("[Smoke Test] PASS: all 4 composite figures rendered cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
