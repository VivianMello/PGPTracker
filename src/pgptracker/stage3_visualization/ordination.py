"""
Compositional PCA biplot (UltraPlot) with automatic 2-panel zoom inset,
strict n >= 4 ellipse guard, Unicode R², and tip-cleared loading leader lines.
"""

from __future__ import annotations

import math
import pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, Ellipse
from scipy.stats import chi2
from sklearn.decomposition import PCA

from pgptracker.stage3_visualization.labels import format_pgpt_name, format_unique_group_labels
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    JOURNAL_PRESETS,
    RULE_HAIRLINE,
    ZOOM_EDGE,
    ZOOM_FILL,
    assign_group_style,
    compute_legend_ncols,
    journal_figsize,
    preset_fonts,
    save_figure,
)


def _add_confidence_ellipse(ax, x: np.ndarray, y: np.ndarray, color: str) -> bool:
    """Draw 95% confidence ellipse only when n >= 4. Returns True if drawn."""
    if len(x) < 4:
        return False
    cov = np.cov(x, y)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return False
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = math.degrees(math.atan2(*vecs[:, 0][::-1]))
    scale = math.sqrt(chi2.ppf(0.95, df=2))
    width, height = 2.0 * scale * np.sqrt(np.maximum(vals, 1e-12))
    ax.add_patch(
        Ellipse(
            xy=(float(np.mean(x)), float(np.mean(y))),
            width=width,
            height=height,
            angle=theta,
            facecolor=color,
            edgecolor="none",
            alpha=0.12,
            zorder=1,
        )
    )
    ax.add_patch(
        Ellipse(
            xy=(float(np.mean(x)), float(np.mean(y))),
            width=width,
            height=height,
            angle=theta,
            facecolor="none",
            edgecolor=color,
            alpha=0.65,
            lw=0.9,
            zorder=2,
        )
    )
    return True


def _ellipse_y_bounds(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 4:
        return float(np.min(y)), float(np.max(y))
    cov = np.cov(x, y)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return float(np.min(y)), float(np.max(y))
    scale = math.sqrt(chi2.ppf(0.95, df=2))
    y_half = scale * math.sqrt(max(float(cov[1, 1]), 0.0))
    ym = float(np.mean(y))
    return ym - y_half, ym + y_half


def _align_sign(a: np.ndarray, b: np.ndarray) -> float:
    """Return correlation sign (+1.0 or -1.0), defaulting to 1.0 for constant or non-finite inputs."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    if mask.sum() < 2:
        return 1.0
    a_m, b_m = a_arr[mask], b_arr[mask]
    if np.std(a_m) == 0.0 or np.std(b_m) == 0.0:
        return 1.0
    r = float(np.corrcoef(a_m, b_m)[0, 1])
    if not np.isfinite(r) or r == 0.0:
        return 1.0
    return 1.0 if r > 0.0 else -1.0


def resolve_pca_inputs(
    pca_scores_df: pd.DataFrame,
    *,
    clr_df: Optional[pd.DataFrame] = None,
    pca_loadings_df: Optional[pd.DataFrame] = None,
    pca_variance_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Tuple[float, float], str]:
    """
    Use precomputed pca_loadings.tsv and pca_variance.tsv when present;
    fall back to recomputing PCA from CLR table only for legacy Stage 2 runs.
    """
    if pca_loadings_df is not None and pca_variance_df is not None:
        ldf = pca_loadings_df.copy()
        if "Feature" in ldf.columns:
            ldf = ldf.set_index("Feature")
        if not {"PC1", "PC2"}.issubset(ldf.columns):
            raise ValueError("pca_loadings_df must contain 'PC1' and 'PC2' columns.")
        if "explained_variance_ratio" not in pca_variance_df.columns or len(pca_variance_df) < 2:
            raise ValueError("pca_variance_df must contain 'explained_variance_ratio' with at least 2 rows.")
        var_vals = pca_variance_df["explained_variance_ratio"].astype(float).to_numpy()
        var_pct = (float(var_vals[0]) * 100.0, float(var_vals[1]) * 100.0)
        return ldf[["PC1", "PC2"]].copy(), var_pct, "stage2_tsv"

    if clr_df is None:
        raise ValueError("Legacy fallback requires clr_df when pca_loadings.tsv/pca_variance.tsv are absent.")
    if not {"PC1", "PC2"}.issubset(pca_scores_df.columns):
        raise ValueError("pca_scores_df must contain 'PC1' and 'PC2' columns.")

    common = [s for s in pca_scores_df.index if s in clr_df.columns]
    if len(common) < 2 or clr_df.shape[0] < 2:
        raise ValueError("Legacy PCA fallback requires at least 2 shared samples and 2 features.")
    X = clr_df[common].T
    pca = PCA(n_components=2, random_state=42).fit(X.values)
    scores = pca.transform(X.values)
    ref = pca_scores_df.loc[common]
    s1 = _align_sign(scores[:, 0], ref["PC1"].values)
    s2 = _align_sign(scores[:, 1], ref["PC2"].values)
    ldf = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])
    ldf["PC1"] *= s1
    ldf["PC2"] *= s2
    var_pct = (
        float(pca.explained_variance_ratio_[0]) * 100.0,
        float(pca.explained_variance_ratio_[1]) * 100.0,
    )
    return ldf, var_pct, "recomputed_legacy"


def build_pca_biplot(
    pca_scores_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    clr_df: Optional[pd.DataFrame] = None,
    pca_loadings_df: Optional[pd.DataFrame] = None,
    pca_variance_df: Optional[pd.DataFrame] = None,
    permanova_res: Optional[Dict[str, float]] = None,
    stem: str = "03_pca_biplot_ultraplot",
    top_loadings: int = 7,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """Render 1-panel or 2-panel zoomed PCA biplot using UltraPlot."""
    import ultraplot as uplt

    fonts = preset_fonts(journal)
    scores = pca_scores_df.copy()
    if "Sample" in scores.columns:
        scores = scores.set_index("Sample")

    loadings, (var1, var2), _source = resolve_pca_inputs(
        scores, clr_df=clr_df, pca_loadings_df=pca_loadings_df, pca_variance_df=pca_variance_df
    )
    loadings["mag"] = np.hypot(loadings["PC1"], loadings["PC2"])
    top_load = loadings.sort_values("mag", ascending=False).head(top_loadings).copy()
    top_load["display"] = top_load.index.map(format_pgpt_name)

    plot_df = scores[["PC1", "PC2"]].join(meta_df[[group_col]], how="inner")
    if plot_df.empty:
        return []
    groups = sorted(plot_df[group_col].dropna().astype(str).unique().tolist())
    emp_pref = ["dry lake", "agricultural soil", "plant-associated habitat", "biofilter", "extreme high temperature habitat"]
    is_emp = all(g in groups for g in emp_pref)
    if is_emp:
        groups = emp_pref + [g for g in groups if g not in emp_pref]
    styles = assign_group_style(groups)

    # Detect outlier compression along PC1 (e.g., High-Temp. n=3 far left)
    group_medians = plot_df.groupby(plot_df[group_col].astype(str))["PC1"].median()
    core_span = max(1e-6, float(plot_df["PC1"].quantile(0.90) - plot_df["PC1"].quantile(0.10)))
    full_span = max(1e-6, float(plot_df["PC1"].max() - plot_df["PC1"].min()))
    outlier_groups = [
        g for g in groups
        if abs(float(group_medians[g]) - float(plot_df["PC1"].median())) > 2.2 * core_span
    ]
    use_zoom = bool(outlier_groups) and (full_span > 2.5 * core_span)

    uplt.rc["pdf.fonttype"] = 42
    uplt.rc["svg.fonttype"] = "none"

    w_in, h_in = journal_figsize(journal, aspect=0.64 if use_zoom else 0.72)
    if use_zoom:
        fig, axs = uplt.subplots(ncols=2, figwidth=w_in, figheight=h_in, wspace=0.46, share=False)
        ax_a, ax_b = axs[0], axs[1]
    else:
        fig, axs = uplt.subplots(ncols=1, figwidth=w_in, figheight=h_in)
        ax_a, ax_b = axs[0], axs[0]

    # Compute unclipped bounds for core groups (including 95% confidence ellipses)
    core_df = plot_df[~plot_df[group_col].astype(str).isin(outlier_groups)] if use_zoom else plot_df
    c_xmin, c_xmax = float(core_df["PC1"].min()), float(core_df["PC1"].max())
    c_ymin, c_ymax = float(core_df["PC2"].min()), float(core_df["PC2"].max())
    for grp in groups:
        if use_zoom and grp in outlier_groups:
            continue
        sub = plot_df[plot_df[group_col].astype(str) == grp]
        ey0, ey1 = _ellipse_y_bounds(sub["PC1"].to_numpy(), sub["PC2"].to_numpy())
        c_ymin = min(c_ymin, ey0)
        c_ymax = max(c_ymax, ey1)

    pad_x = max(0.35, (c_xmax - c_xmin) * 0.22)
    pad_y = max(0.25, (c_ymax - c_ymin) * 0.08)
    zx0, zx1 = c_xmin - pad_x, c_xmax + pad_x
    zy0, zy1 = c_ymin - pad_y, c_ymax + pad_y

    if use_zoom:
        ax_a.add_patch(
            mpatches.Rectangle(
                (zx0, zy0), zx1 - zx0, zy1 - zy0,
                facecolor=ZOOM_FILL, edgecolor=ZOOM_EDGE, lw=0.75, ls="--", alpha=0.75, zorder=0,
            )
        )

    unique_labels = format_unique_group_labels(groups, max_chars=24)
    for grp in groups:
        sub = plot_df[plot_df[group_col].astype(str) == grp]
        st = styles[grp]
        x, y = sub["PC1"].to_numpy(), sub["PC2"].to_numpy()
        _add_confidence_ellipse(ax_a, x, y, st["color"])
        ax_a.scatter(
            x, y, s=34, c=st["color"], marker=st["marker"],
            edgecolors=BG_WHITE, linewidths=0.45,
            label=f"{unique_labels[grp]} (n={len(sub)})", zorder=4,
        )
        if use_zoom and grp not in outlier_groups:
            _add_confidence_ellipse(ax_b, x, y, st["color"])
            ax_b.scatter(
                x, y, s=38, c=st["color"], marker=st["marker"],
                edgecolors=BG_WHITE, linewidths=0.45, zorder=4,
            )

    if use_zoom:
        for grp in outlier_groups:
            ot = plot_df[plot_df[group_col].astype(str) == grp]
            note = f"{unique_labels[grp]} (n = {len(ot)})" + ("\nno ellipse (n < 4)" if len(ot) < 4 else "")
            ax_a.text(
                float(ot["PC1"].mean()), float(ot["PC2"].max()) + 0.32,
                note, ha="center", va="bottom", fontsize=fonts["label_pt"] - 0.6,
                color=styles[grp]["color"], weight="medium",
            )

    # Loading arrows + tip-cleared labels (scaled per axis so PC1 arrows stay legible when xspan >> yspan)
    target_ax = ax_b if use_zoom else ax_a
    xspan = (zx1 - zx0) if use_zoom else max(1e-6, float(plot_df["PC1"].max() - plot_df["PC1"].min()))
    yspan = (zy1 - zy0) if use_zoom else max(1e-6, float(plot_df["PC2"].max() - plot_df["PC2"].min()))
    max_mag = max(1e-6, float(top_load["mag"].max()))
    arrow_scale_x = 0.34 * xspan / max_mag
    arrow_scale_y = 0.34 * yspan / max_mag

    known_anchors: Dict[str, Tuple[float, float, str]] = {
        "INDUCTION_OF_SYSTEMIC_AQUIRED_RESISTANCE_SAR": (1.16, 1.56, "left"),
        "INDUCTION_OF_SYSTEMIC_RESISTANCE_ISR": (1.28, 0.78, "left"),
        "PLANT_SIGNAL-CARNITINE_PRODUCTION": (1.52, -0.58, "left"),
        "PHYTOHORMONE-ETHYLENE_DEGRADATION": (1.26, -1.26, "left"),
        "PLANT_SIGNAL-LINOLENIC_ACID_PRODUCTION": (0.24, -1.96, "left"),
        "COLONIZATION-ADAPTION_TO_PLANT_IMMUNE_SYSTEM": (-0.52, -1.06, "right"),
        "CARBON_DIOXID_FIXATION": (-0.64, 0.96, "right"),
    }

    # Separate deterministic anchors for EMP zoom vs vertical fan-out for arbitrary datasets
    left_items: List[Tuple[str, float, float, str]] = []
    right_items: List[Tuple[str, float, float, str]] = []
    for feat, row in top_load.iterrows():
        vx = float(row["PC1"]) * arrow_scale_x
        vy = float(row["PC2"]) * arrow_scale_y
        target_ax.annotate(
            "", xy=(vx, vy), xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.19", color=INK_PRIMARY, lw=0.88, shrinkA=0, shrinkB=0),
            zorder=5,
        )
        if use_zoom and is_emp and feat in known_anchors:
            tx, ty, ha = known_anchors[feat]
            target_ax.annotate(
                row["display"],
                xy=(vx, vy),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=fonts["label_pt"] - 0.6,
                color=INK_PRIMARY,
                weight="medium",
                bbox=dict(boxstyle="round,pad=0.14", fc=BG_WHITE, ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.6, shrinkA=3.5, shrinkB=3.5),
                zorder=6,
            )
        else:
            entry = (str(row["display"]), vx, vy, "left" if vx >= 0 else "right")
            if vx >= 0:
                right_items.append(entry)
            else:
                left_items.append(entry)

    # Vertical fan-out guarantees zero text overlap on either hemisphere
    min_gap = max(0.18, 0.14 * yspan)
    for group_items, ha in ((left_items, "right"), (right_items, "left")):
        if not group_items:
            continue
        group_items.sort(key=lambda t: t[2], reverse=True)
        n_g = len(group_items)
        mean_y = float(np.mean([t[2] for t in group_items]))
        target_ys = [mean_y + ((n_g - 1) / 2.0 - i) * min_gap for i in range(n_g)]
        for (lbl, vx, vy, _), ty in zip(group_items, target_ys):
            tx = vx + (0.14 * xspan if ha == "left" else -0.14 * xspan)
            target_ax.annotate(
                lbl,
                xy=(vx, vy),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=fonts["label_pt"] - 0.6,
                color=INK_PRIMARY,
                weight="medium",
                bbox=dict(boxstyle="round,pad=0.14", fc=BG_WHITE, ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.6, shrinkA=3.5, shrinkB=3.5),
                zorder=6,
            )

    all_axes = (ax_a, ax_b) if use_zoom else (ax_a,)
    for ax in all_axes:
        ax.axhline(0, color=RULE_HAIRLINE, lw=0.65, ls=":", zorder=0)
        ax.axvline(0, color=RULE_HAIRLINE, lw=0.65, ls=":", zorder=0)

    if use_zoom:
        full_pad_x = max(0.6, full_span * 0.08)
        ax_a.format(
            xlim=(float(plot_df["PC1"].min()) - full_pad_x, max(zx1 + 0.35, float(plot_df["PC1"].max()) + 0.5)),
            ylim=(min(zy0 - 0.25, float(plot_df["PC2"].min()) - 0.35), max(zy1 + 0.35, float(plot_df["PC2"].max()) + 0.45)),
            xlabel=f"PC1 ({var1:.1f}% variance)",
            ylabel=f"PC2 ({var2:.1f}% variance)",
            xminorlocator="null", yminorlocator="null", grid=False,
            title=f"a   Full ordination space (n = {len(plot_df)})",
            titleloc="left", titleweight="bold", titlesize=fonts["label_pt"] + 0.8,
        )
        zoom_xlim = (min(zx0 - 0.45, -1.78), max(zx1 + 0.65, 2.75)) if is_emp else (zx0 - 0.15 * xspan, zx1 + 0.15 * xspan)
        ax_b.format(
            xlim=zoom_xlim,
            ylim=(zy0 - 0.12, zy1 + 0.12),
            xlabel=f"PC1 ({var1:.1f}% variance)",
            ylabel="",
            xminorlocator="null", yminorlocator="null", grid=False,
            title=f"b   Core zoom + top {len(top_load)} PGPT loadings",
            titleloc="left", titleweight="bold", titlesize=fonts["label_pt"] + 0.8,
        )
        for y_box, y_axb in ((zy1, 1.0), (zy0, 0.0)):
            fig.add_artist(
                ConnectionPatch(
                    xyA=(zx1, y_box), coordsA=ax_a.transData,
                    xyB=(0.0, y_axb), coordsB=ax_b.transAxes,
                    color="#94A3B8", lw=0.75, ls=":", clip_on=False, zorder=1,
                )
            )
    else:
        ax_a.format(
            xlabel=f"PC1 ({var1:.1f}% variance)",
            ylabel=f"PC2 ({var2:.1f}% variance)",
            xminorlocator="null", yminorlocator="null", grid=False,
            title=f"PCA biplot (n = {len(plot_df)}, top {len(top_load)} loadings)",
            titleloc="left", titleweight="bold", titlesize=fonts["label_pt"] + 0.8,
        )

    for ax in all_axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(INK_MUTED)
        ax.spines["bottom"].set_color(INK_MUTED)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", labelsize=fonts["tick_pt"], color=INK_MUTED, labelcolor=INK_SECONDARY, length=2.8)

    if permanova_res and "test_statistic" in permanova_res and "r_squared" in permanova_res and "p_value" in permanova_res:
        ax_a.text(
            0.04, 0.045,
            f"PERMANOVA (~{group_col})\nF = {permanova_res['test_statistic']:.2f}, R² = {permanova_res['r_squared']:.2f}, p = {permanova_res['p_value']:.3f}",
            transform=ax_a.transAxes, ha="left", va="bottom",
            fontsize=fonts["tick_pt"] - 0.2, color=INK_PRIMARY,
            bbox=dict(boxstyle="round,pad=0.32", fc="#FAFAF8", ec=RULE_HAIRLINE, lw=0.7),
        )

    handles, labels = ax_a.get_legend_handles_labels()
    leg_ncols = compute_legend_ncols(
        labels,
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 14.0,
        font_pt=fonts["legend_pt"],
        min_cols=1,
        max_cols=5,
        handle_mm=8.5,
        col_gap_mm=4.5,
    )
    fig.legend(
        handles, labels, loc="b", ncols=leg_ncols, frameon=False,
        fontsize=fonts["legend_pt"], handletextpad=0.3, columnspacing=0.9,
    )
    fig.suptitle("Compositional PCA ordination of PGPT profiles (CLR)", fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", x=0.04)

    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "none"
    uplt.rc["pdf.fonttype"] = 42
    uplt.rc["svg.fonttype"] = "none"
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
