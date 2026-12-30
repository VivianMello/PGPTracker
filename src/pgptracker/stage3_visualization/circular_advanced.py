"""
Advanced circular PGPT visualization figures (pyCirclize):
- 09_circular_multitrack_heatmap: Multi-ring concentric CLR heatmap + -log10(q_FDR)
  scatter (with optional Boruta biomarker highlight) + effect size bars (+ optional
  functional redundancy ring).
- 10_circular_synergy_network: Cross-category PGPT Spearman synergy/trade-off ribbon
  network (BH-FDR q < 0.05, |r| >= r_thresh) with prevalence bars and effect scatter.
"""

from __future__ import annotations

import math
import pathlib
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycirclize import Circos
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from pgptracker.stage3_visualization.circular import _draw_radial_label
from pgptracker.stage3_visualization.labels import (
    LV2_META,
    format_pgpt_name,
    get_arc_label,
    get_lv2_category,
    load_plabase_lv3_to_lv2,
    format_unique_group_labels,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CMAP_DIVERGING,
    COL_AMBER,
    COL_MAGENTA,
    COL_SLATE,
    COL_TURQUOISE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    JOURNAL_PRESETS,
    RULE_HAIRLINE,
    compute_legend_ncols,
    journal_figsize,
    preset_fonts,
    save_figure,
)


def _extract_boruta_confirmed(boruta_df: Optional[pd.DataFrame]) -> set[str]:
    """Return set of Boruta-confirmed feature names from a Stage 2 boruta_results.tsv DataFrame."""
    if boruta_df is None or boruta_df.empty:
        return set()
    feat_col = next(
        (c for c in ("Feature", "feature", "PGPT", "pgpt") if c in boruta_df.columns),
        boruta_df.columns[0],
    )
    dec_col = next(
        (c for c in ("Decision", "decision", "Confirmed", "confirmed", "Status", "status") if c in boruta_df.columns),
        None,
    )
    if dec_col is None:
        return set()
    confirmed: set[str] = set()
    for _, row in boruta_df.iterrows():
        val = row[dec_col]
        if isinstance(val, bool):
            is_conf = val
        else:
            s = str(val).strip().lower()
            is_conf = s in ("confirmed", "true", "1", "yes")
        if is_conf:
            confirmed.add(str(row[feat_col]).strip())
    return confirmed


def _safe_arc_label(lv2_key: str, n_items: int) -> str:
    """Return arc label sized to avoid sector-edge clipping on circular multi-track/network plots."""
    if lv2_key == "PHYTOHORMONE|PLANT_SIGNAL_PRODUCTION":
        if n_items <= 4:
            return "Phyto."
        if n_items <= 12:
            return "Phyto. & Sig."
        return "Phyto. & Signals"
    if lv2_key == "PLANT_IMMUNE_RESPONSE_STIMULATION":
        if n_items <= 1:
            return "Imm."
        return "Immune"
    if lv2_key == "BIO-REMEDIATION":
        if n_items <= 1:
            return "Rem."
        if n_items <= 3:
            return "Bio-rem."
        return "Bio-remed."
    if lv2_key == "COMPETITIVE_EXCLUSION|CE" and n_items <= 7:
        return "Comp. Excl."
    if lv2_key == "COLONIZING_PLANT_SYSTEM" and n_items <= 6:
        return "Colon."
    if lv2_key == "BIO-FERTILIZATION" and n_items <= 6:
        return "Bio-fert."
    return get_arc_label(lv2_key, n_items)


def _ordered_groups(meta_df: pd.DataFrame, group_col: str) -> List[str]:
    groups = sorted(meta_df[group_col].dropna().astype(str).unique().tolist())
    emp_pref = [
        "dry lake",
        "agricultural soil",
        "plant-associated habitat",
        "biofilter",
        "extreme high temperature habitat",
    ]
    if all(g in groups for g in emp_pref):
        groups = emp_pref + [g for g in groups if g not in emp_pref]
    return groups


def _compute_group_clr_centered(
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    groups: Sequence[str],
    features: Sequence[str],
) -> pd.DataFrame:
    """Compute group mean CLR and center each feature row around zero."""
    rows: Dict[str, List[float]] = {}
    grp_samples = {
        g: meta_df.index[meta_df[group_col].astype(str) == str(g)].intersection(clr_df.columns)
        for g in groups
    }
    for feat in features:
        if feat not in clr_df.index:
            rows[feat] = [0.0] * len(groups)
            continue
        vals = [
            float(clr_df.loc[feat, s].mean()) if len(s) > 0 else np.nan
            for s in grp_samples.values()
        ]
        arr = np.asarray(vals, dtype=float)
        finite = arr[np.isfinite(arr)]
        center = float(np.mean(finite)) if finite.size else 0.0
        centered = np.where(np.isfinite(arr), arr - center, 0.0)
        rows[feat] = centered.tolist()
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(groups))


def build_circular_multitrack_heatmap(
    da_df: pd.DataFrame,
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    stem: str = "09_circular_multitrack_heatmap",
    top_n: int = 28,
    boruta_df: Optional[pd.DataFrame] = None,
    redundancy_df: Optional[pd.DataFrame] = None,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    n_samples: Optional[int] = None,
    title: Optional[str] = None,
) -> List[pathlib.Path]:
    """
    Build circular multi-track figure combining:
    - Outer concentric heatmap: mean row-centered CLR per group (symmetric p95 clip)
    - Middle scatter track: -log10(q_FDR) with optional Boruta-confirmed marker highlight
    - Inner bar track: effect size (epsilon_sq or |cliffs_delta|)
    - Optional compact innermost ring: functional redundancy (effective families)
    """
    if da_df is None or da_df.empty or clr_df is None or clr_df.empty:
        return []
    if meta_df is None or group_col not in meta_df.columns:
        return []

    lv3_map = load_plabase_lv3_to_lv2()
    fonts = preset_fonts(journal)
    eff_col = "epsilon_sq" if "epsilon_sq" in da_df.columns else (
        "cliffs_delta" if "cliffs_delta" in da_df.columns else None
    )
    has_eff = eff_col is not None

    df = da_df.copy()
    df["Feature"] = df["Feature"].astype(str)
    df["Lv2"] = df["Feature"].map(lambda f: get_lv2_category(f, lv3_map))
    df["display"] = df["Feature"].map(format_pgpt_name)
    df["neglog10_q"] = -np.log10(np.clip(pd.to_numeric(df["q_value"], errors="coerce").astype(float), 1e-300, 1.0))
    df["eff_abs"] = pd.to_numeric(df[eff_col], errors="coerce").astype(float).abs() if has_eff else np.nan
    df["sort_key"] = df["eff_abs"].fillna(df["neglog10_q"]).fillna(0.0)
    df = df[df["Feature"].isin(clr_df.index)].copy()
    if df.empty:
        return []

    if len(df) > 30 and top_n is not None:
        df = df.sort_values(["sort_key", "neglog10_q"], ascending=[False, False]).head(top_n).copy()

    groups = _ordered_groups(meta_df, group_col)
    if not groups:
        return []

    hm_df = _compute_group_clr_centered(clr_df, meta_df, group_col, groups, df["Feature"].tolist())
    abs_vals = np.abs(hm_df.to_numpy(dtype=float))
    abs_vals = abs_vals[np.isfinite(abs_vals)]
    vlim = float(np.percentile(abs_vals, 95)) if abs_vals.size else 1.0
    if vlim <= 1e-9:
        vlim = 1.0

    boruta_confirmed = _extract_boruta_confirmed(boruta_df)
    has_boruta = len(boruta_confirmed) > 0

    red_map: Dict[str, float] = {}
    has_red = False
    if redundancy_df is not None and not redundancy_df.empty:
        feat_c = "PGPT" if "PGPT" in redundancy_df.columns else redundancy_df.columns[0]
        val_c = "Effective_Families" if "Effective_Families" in redundancy_df.columns else (
            "Shannon_H" if "Shannon_H" in redundancy_df.columns else None
        )
        if val_c is not None:
            red_map = dict(zip(redundancy_df[feat_c].astype(str), redundancy_df[val_c].astype(float)))
            has_red = any(f in red_map for f in df["Feature"])
    red_max = max(1.0, max((red_map.get(f, 0.0) for f in df["Feature"]), default=1.0)) if has_red else 1.0

    if has_eff:
        eff_finite = df["eff_abs"].to_numpy(dtype=float)
        eff_finite = eff_finite[np.isfinite(eff_finite)]
        if eff_finite.size > 0:
            eff_max = float(eff_finite.max())
            eff_axis_max = max(0.1, math.ceil(eff_max * 10.0) / 10.0)
            df["eff_abs"] = df["eff_abs"].fillna(0.0)
        else:
            has_eff = False
            eff_max = 0.0
            eff_axis_max = 1.0
    else:
        eff_max = 0.0
        eff_axis_max = 1.0

    nlq_finite = df["neglog10_q"].to_numpy(dtype=float)
    nlq_finite = nlq_finite[np.isfinite(nlq_finite)]
    if nlq_finite.size > 0:
        nlq_max = float(nlq_finite.max())
        nlq_axis_max = max(2.0, float(math.ceil(nlq_max)))
    else:
        nlq_max = 0.0
        nlq_axis_max = 2.0
    df["neglog10_q"] = df["neglog10_q"].fillna(0.0)
    q05 = -math.log10(0.05)

    ordered_lv2 = [k for k in LV2_META if k in set(df["Lv2"])]
    sectors = {lv2: int((df["Lv2"] == lv2).sum()) for lv2 in ordered_lv2}
    circos = Circos(sectors, space=4.0, start=0, end=360)

    r_band = (86.0, 91.5)
    r_label = 94.0
    hm_height = min(18.0, max(9.5, 2.8 * len(groups)))
    r_hm = (r_band[0] - 2.0 - hm_height, r_band[0] - 2.0)
    r_scat = (r_hm[0] - 15.5, r_hm[0] - 3.5)
    r_eff = (r_scat[0] - 15.0, r_scat[0] - 3.8) if has_eff else None
    red_top = (r_eff[0] - 2.8) if r_eff is not None else (r_scat[0] - 3.2)
    r_red = (max(17.0, red_top - 5.8), red_top) if has_red else None

    for s_idx, sector in enumerate(circos.sectors):
        lv2 = sector.name
        lmeta = LV2_META.get(lv2, LV2_META["OTHER"])
        color = lmeta["color"]
        sub = df[df["Lv2"] == lv2].sort_values("sort_key", ascending=False).reset_index(drop=True)
        xs = np.arange(len(sub)) + 0.5

        t_band = sector.add_track(r_band)
        t_band.axis(fc=color, ec=BG_WHITE, lw=0.8)
        t_band.text(
            _safe_arc_label(lv2, len(sub)),
            x=sector.center,
            r=(r_band[0] + r_band[1]) / 2.0,
            color=BG_WHITE,
            size=max(4.6, fonts["tick_pt"] - (1.0 if len(sub) >= 2 else 1.7)),
            weight="bold",
            orientation="horizontal",
            adjust_rotation=True,
        )

        lbl_size = max(4.5, fonts["tick_pt"] - (1.2 if len(df) <= 24 else 1.7))
        for xi, row in zip(xs, sub.itertuples()):
            _draw_radial_label(sector, float(xi), row.display, r=r_label, size=lbl_size, color=INK_PRIMARY)

        # Outer concentric heatmap: rows are groups (outermost = first group)
        sub_mat = np.clip(hm_df.loc[sub["Feature"].tolist(), groups].to_numpy(dtype=float).T, -vlim, vlim)
        t_hm = sector.add_track(r_hm)
        t_hm.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.4)
        t_hm.heatmap(
            sub_mat,
            vmin=-vlim,
            vmax=vlim,
            cmap=CMAP_DIVERGING,
            rect_kws={"ec": BG_WHITE, "lw": 0.35},
        )
        if s_idx == 0:
            ring_pos = np.linspace(0.5, len(groups) - 0.5, len(groups))[::-1]
            t_hm.yticks(
                ring_pos.tolist(),
                labels=[f"G{i + 1}" for i in range(len(groups))],
                vmin=0,
                vmax=len(groups),
                side="left",
                tick_length=0.5,
                label_size=max(4.1, fonts["tick_pt"] - 2.6),
                label_margin=0.6,
                line_kws={"color": INK_MUTED, "lw": 0.4},
                text_kws={"color": INK_SECONDARY},
            )

        # Middle scatter track: -log10(q_FDR)
        t_scat = sector.add_track(r_scat)
        t_scat.axis(fc="#F8FAFC", ec=RULE_HAIRLINE, lw=0.45)
        t_scat.line([0, sector.size], [q05, q05], vmin=0, vmax=nlq_axis_max, color=COL_AMBER, lw=0.75, ls="--", zorder=2)

        nlq_vals = sub["neglog10_q"].to_numpy(dtype=float)
        if has_boruta:
            is_conf = np.array([f in boruta_confirmed for f in sub["Feature"].tolist()], dtype=bool)
            if (~is_conf).any():
                t_scat.scatter(
                    xs[~is_conf], nlq_vals[~is_conf],
                    vmin=0, vmax=nlq_axis_max, s=16, c=COL_SLATE,
                    edgecolors=BG_WHITE, lw=0.3, zorder=3,
                )
            if is_conf.any():
                t_scat.scatter(
                    xs[is_conf], nlq_vals[is_conf],
                    vmin=0, vmax=nlq_axis_max, s=30, c=COL_TURQUOISE,
                    marker="D", edgecolors=INK_PRIMARY, lw=0.45, zorder=4,
                )
        else:
            t_scat.scatter(
                xs, nlq_vals,
                vmin=0, vmax=nlq_axis_max, s=18, c=INK_PRIMARY,
                edgecolors=BG_WHITE, lw=0.3, zorder=3,
            )
        if s_idx == 0:
            q_ratio = q05 / nlq_axis_max
            if 0.24 <= q_ratio <= 0.80:
                scat_ticks = [0.0, nlq_axis_max]
                scat_labels = ["0", f"{int(nlq_axis_max)}"]
                # Offset ".05" label slightly above the dashed q_FDR=0.05 line so they never collide.
                q_nudge = min(nlq_axis_max * 0.88, q05 + 0.14 * nlq_axis_max)
                t_scat.yticks(
                    [q_nudge],
                    labels=[".05"],
                    vmin=0, vmax=nlq_axis_max, side="left", tick_length=0.0,
                    label_size=max(4.0, fonts["tick_pt"] - 2.7), label_margin=0.6,
                    line_kws={"color": "none", "lw": 0.0}, text_kws={"color": COL_AMBER},
                )
            else:
                scat_ticks = [0.0, nlq_axis_max]
                scat_labels = ["0", f"{int(nlq_axis_max)}"]
            t_scat.yticks(
                scat_ticks,
                labels=scat_labels,
                vmin=0, vmax=nlq_axis_max, side="left", tick_length=0.5,
                label_size=max(4.0, fonts["tick_pt"] - 2.7), label_margin=0.6,
                line_kws={"color": INK_MUTED, "lw": 0.4}, text_kws={"color": INK_SECONDARY},
            )

        # Inner radial bar track: effect size (only when real effect column exists)
        if has_eff and r_eff is not None:
            t_eff = sector.add_track(r_eff)
            t_eff.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.45)
            t_eff.bar(
                xs, sub["eff_abs"].to_numpy(dtype=float),
                width=0.66, vmin=0, vmax=eff_axis_max,
                fc=color, ec="none", alpha=0.88, zorder=3,
            )
            if s_idx == 0:
                t_eff.yticks(
                    [0.0, eff_axis_max],
                    labels=["0", f"{eff_axis_max:.1f}"],
                    vmin=0, vmax=eff_axis_max, side="left", tick_length=0.5,
                    label_size=max(4.0, fonts["tick_pt"] - 2.7), label_margin=0.6,
                    line_kws={"color": INK_MUTED, "lw": 0.4}, text_kws={"color": INK_SECONDARY},
                )

        # Optional compact redundancy ring
        if has_red and r_red is not None:
            t_red = sector.add_track(r_red)
            t_red.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.35)
            r_vals = np.clip(
                np.array([[red_map.get(f, 0.0) for f in sub["Feature"].tolist()]], dtype=float),
                0.0,
                red_max,
            )
            t_red.heatmap(
                r_vals,
                vmin=0.0,
                vmax=red_max,
                cmap=mcolors.LinearSegmentedColormap.from_list("red_seq", ["#F1F5F9", COL_TURQUOISE]),
                rect_kws={"ec": BG_WHITE, "lw": 0.25},
            )
            if s_idx == 0:
                t_red.yticks(
                    [0.5],
                    labels=["Red."],
                    vmin=0.0, vmax=1.0, side="left", tick_length=0.0,
                    label_size=max(3.9, fonts["tick_pt"] - 2.8), label_margin=0.6,
                    line_kws={"color": "none", "lw": 0.0}, text_kws={"color": INK_SECONDARY},
                )

    eff_lbl = "epsilon²" if eff_col == "epsilon_sq" else "|Cliff's delta|" if eff_col == "cliffs_delta" else None
    if title is None:
        if eff_lbl:
            title = f"Multi-track PGPT profile: abundance, significance, and {eff_lbl}"
        else:
            title = "Multi-track PGPT profile: abundance and significance"
    ring_label_map = format_unique_group_labels(groups, max_chars=26)
    ring_desc = ", ".join(f"G{i + 1}: {ring_label_map[g]}" for i, g in enumerate(groups))
    subtitle_raw = f"Outer rings (row-centered mean CLR, ±{vlim:.2f}): {ring_desc}"
    subtitle = textwrap.fill(subtitle_raw, width=82)
    n_sub_lines = subtitle.count("\n") + 1

    # Wider horizontal aspect ensures generous right-side room between labels and colorbar
    w_in, h_in = journal_figsize(journal, aspect=0.98 + 0.03 * max(0, n_sub_lines - 1))
    fig = circos.plotfig(figsize=(w_in, h_in))
    fig.set_layout_engine(None)
    top_margin = max(0.66, 0.76 - 0.030 * max(0, n_sub_lines - 1))
    fig.subplots_adjust(top=top_margin, bottom=0.14, left=0.02, right=0.80)
    ax = fig.axes[0]
    ax.set_ylim(0, 148)

    # Colorbar placed well clear of rightmost radial labels
    cax = fig.add_axes([0.922, 0.28, 0.017, 0.34])
    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    sm = plt.cm.ScalarMappable(cmap=CMAP_DIVERGING, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb_ticks = [-vlim, -vlim / 2.0, 0.0, vlim / 2.0, vlim]
    cb.set_ticks(cb_ticks)
    cb.set_ticklabels([f"{t:+.2f}" if abs(t) > 1e-6 else "0.00" for t in cb_ticks])
    cb.ax.tick_params(labelsize=max(5.3, fonts["tick_pt"] - 1.0), color=INK_MUTED, labelcolor=INK_SECONDARY)
    cb.outline.set_edgecolor(RULE_HAIRLINE)
    cb.outline.set_linewidth(0.6)
    cb.set_label("Centered CLR\n(p95 clip)", fontsize=max(5.7, fonts["tick_pt"] - 0.5), color=INK_PRIMARY)

    n_sig = int((df["q_value"].astype(float) < 0.05).sum())
    ns_txt = f" (n = {n_samples})" if n_samples is not None else ""
    ax.text(
        0, 0,
        f"Multi-track\nPGPT Profile\n{len(df)} traits{ns_txt}\n{n_sig}/{len(df)} q < 0.05",
        ha="center", va="center",
        fontsize=max(5.6, fonts["base_pt"] - 1.2), color=INK_PRIMARY, linespacing=1.28, weight="medium",
    )

    fig.text(0.03, 0.980, title, fontsize=fonts["title_pt"] - (0.6 if len(title) > 52 else 0.0), weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.938, subtitle, fontsize=max(6.2, fonts["base_pt"] - 0.7), color=INK_SECONDARY, ha="left", va="top", linespacing=1.22)

    legend_handles = []
    if has_eff and eff_lbl:
        legend_handles.append(
            mpatches.Patch(facecolor=COL_SLATE, alpha=0.88, label=f"Inner bars: {eff_lbl} (0 to {eff_axis_max:.1f})")
        )
    legend_handles.append(
        plt.Line2D([0], [0], color=COL_AMBER, lw=0.9, ls="--", label="q_FDR = 0.05 (-log10 = 1.30)")
    )
    if has_boruta:
        legend_handles.append(
            plt.Line2D([0], [0], marker="D", linestyle="None", markersize=5.4,
                       markerfacecolor=COL_TURQUOISE, markeredgecolor=INK_PRIMARY, markeredgewidth=0.5,
                       label="Boruta-confirmed biomarker")
        )
        legend_handles.append(
            plt.Line2D([0], [0], marker="o", linestyle="None", markersize=4.6,
                       markerfacecolor=COL_SLATE, markeredgecolor=BG_WHITE,
                       label="Other trait (-log10 q_FDR)")
        )
    else:
        legend_handles.append(
            plt.Line2D([0], [0], marker="o", linestyle="None", markersize=4.6,
                       markerfacecolor=INK_PRIMARY, markeredgecolor=BG_WHITE,
                       label="Middle dots: -log10(q_FDR)")
        )
    if has_red:
        red_min = max(0.0, min((red_map.get(f, 0.0) for f in df["Feature"] if f in red_map), default=0.0))
        legend_handles.append(
            mpatches.Patch(
                facecolor=COL_TURQUOISE, alpha=0.75,
                label=f"Red. ring: eff. families ({red_min:.1f}–{red_max:.1f}; light=low, teal=high)",
            )
        )

    leg_fs = max(5.6, fonts["legend_pt"] - 0.5)
    leg_ncols = compute_legend_ncols(
        [h.get_label() for h in legend_handles],
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 16.0,
        font_pt=leg_fs,
        min_cols=1,
        max_cols=3,
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.45, 0.014),
        ncol=leg_ncols,
        frameon=False,
        fontsize=leg_fs,
        labelcolor=INK_SECONDARY,
        columnspacing=1.1,
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def compute_synergy_network(
    clr_df: pd.DataFrame,
    *,
    r_thresh: float = 0.7,
    q_thresh: float = 0.05,
    max_edges: int = 30,
    lv3_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Compute pairwise Spearman correlations across CLR PGPT rows with BH-FDR correction
    on the upper triangle, keeping cross-category pairs passing thresholds.
    Constant rows are handled safely without producing NaN correlations.
    """
    cols = ["Feature_A", "Feature_B", "Lv2_A", "Lv2_B", "spearman_r", "p_value", "q_value"]
    if clr_df is None or clr_df.shape[0] < 2 or clr_df.shape[1] < 3:
        return pd.DataFrame(columns=cols)

    table = lv3_map if lv3_map is not None else load_plabase_lv3_to_lv2()
    features = [str(f) for f in clr_df.index]
    mat = clr_df.to_numpy(dtype=float)
    n_feat = mat.shape[0]

    # Identify constant (zero-variance or insufficient finite observations) rows
    valid_row = np.zeros(n_feat, dtype=bool)
    for i in range(n_feat):
        vals = mat[i]
        fin = vals[np.isfinite(vals)]
        valid_row[i] = fin.size >= 3 and np.nanstd(fin) > 0.0

    # Pairwise Spearman using scipy.stats.spearmanr (handles ties and NaNs)
    iu, ju = np.triu_indices(n_feat, k=1)
    r_all = np.zeros(len(iu), dtype=float)
    p_all = np.ones(len(iu), dtype=float)

    for k, (i, j) in enumerate(zip(iu, ju)):
        if not (valid_row[i] and valid_row[j]):
            continue
        xi, xj = mat[i], mat[j]
        mask = np.isfinite(xi) & np.isfinite(xj)
        if mask.sum() < 3:
            continue
        if np.std(xi[mask]) == 0.0 or np.std(xj[mask]) == 0.0:
            continue
        res = spearmanr(xi[mask], xj[mask])
        rv = float(res.statistic)
        pv = float(res.pvalue)
        if np.isfinite(rv) and np.isfinite(pv):
            r_all[k] = rv
            p_all[k] = pv

    _, q_all, _, _ = multipletests(p_all, method="fdr_bh")
    lv2_list = [get_lv2_category(f, table) for f in features]

    rows: List[Dict[str, object]] = []
    for k, (i, j) in enumerate(zip(iu, ju)):
        if lv2_list[i] == lv2_list[j]:
            continue
        rv = float(r_all[k])
        qv = float(q_all[k])
        if abs(rv) >= r_thresh and qv < q_thresh:
            rows.append({
                "Feature_A": features[i],
                "Feature_B": features[j],
                "Lv2_A": lv2_list[i],
                "Lv2_B": lv2_list[j],
                "spearman_r": rv,
                "p_value": float(p_all[k]),
                "q_value": qv,
            })

    if not rows:
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(rows)
    out["_abs_r"] = out["spearman_r"].abs()
    out = out.sort_values(["_abs_r", "q_value"], ascending=[False, True]).drop(columns=["_abs_r"])
    if max_edges is not None and max_edges > 0:
        out = out.head(max_edges)
    return out.reset_index(drop=True)


def _compute_prevalence_pct(
    features: Sequence[str],
    clr_df: pd.DataFrame,
    raw_otu_df: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compute sample prevalence (%) using raw OTU counts when available, else CLR fallback."""
    prev: Dict[str, float] = {}
    use_raw = raw_otu_df is not None and not raw_otu_df.empty
    for feat in features:
        if use_raw and feat in raw_otu_df.index:
            vals = raw_otu_df.loc[feat].to_numpy(dtype=float)
            fin = vals[np.isfinite(vals)]
            prev[feat] = float((fin > 0.0).mean() * 100.0) if fin.size else 0.0
        elif feat in clr_df.index:
            vals = clr_df.loc[feat].to_numpy(dtype=float)
            fin = vals[np.isfinite(vals)]
            if fin.size == 0:
                prev[feat] = 0.0
            else:
                rmin = float(np.min(fin))
                prev[feat] = float((fin > rmin + 1e-9).mean() * 100.0)
        else:
            prev[feat] = 0.0
    return prev


def build_circular_synergy_network(
    clr_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    da_df: Optional[pd.DataFrame] = None,
    raw_otu_df: Optional[pd.DataFrame] = None,
    stem: str = "10_circular_synergy_network",
    r_thresh: float = 0.7,
    q_thresh: float = 0.05,
    max_edges: int = 30,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    n_samples: Optional[int] = None,
    title: Optional[str] = None,
) -> List[pathlib.Path]:
    """
    Build circular cross-category PGPT synergy/trade-off ribbon network.
    Outer tracks show prevalence (%) slim bars and significance/effect scatter.
    Degrades cleanly with a central note if zero cross-category pairs pass thresholds.
    """
    if clr_df is None or clr_df.empty:
        return []

    lv3_map = load_plabase_lv3_to_lv2()
    fonts = preset_fonts(journal)
    edges_df = compute_synergy_network(
        clr_df, r_thresh=r_thresh, q_thresh=q_thresh, max_edges=max_edges, lv3_map=lv3_map
    )

    features = [str(f) for f in clr_df.index]
    feat_df = pd.DataFrame({
        "Feature": features,
        "Lv2": [get_lv2_category(f, lv3_map) for f in features],
        "display": [format_pgpt_name(f) for f in features],
    })
    prev_map = _compute_prevalence_pct(features, clr_df, raw_otu_df=raw_otu_df)
    feat_df["prevalence_pct"] = feat_df["Feature"].map(prev_map)

    eff_map: Dict[str, float] = {}
    eff_label = "effect"
    if da_df is not None and not da_df.empty and "Feature" in da_df.columns:
        eff_col = "epsilon_sq" if "epsilon_sq" in da_df.columns else (
            "cliffs_delta" if "cliffs_delta" in da_df.columns else (
                "q_value" if "q_value" in da_df.columns else None
            )
        )
        if eff_col == "epsilon_sq":
            eff_map = dict(zip(da_df["Feature"].astype(str), da_df[eff_col].astype(float).abs()))
            eff_label = "epsilon²"
        elif eff_col == "cliffs_delta":
            eff_map = dict(zip(da_df["Feature"].astype(str), da_df[eff_col].astype(float).abs()))
            eff_label = "|Cliff's delta|"
        elif eff_col == "q_value":
            nlq = -np.log10(np.clip(da_df["q_value"].astype(float), 1e-300, 1.0))
            eff_map = dict(zip(da_df["Feature"].astype(str), nlq))
            eff_label = "-log10(q_FDR)"

    feat_df["eff_val"] = feat_df["Feature"].map(lambda f: eff_map.get(f, 0.0))
    eff_axis_max = max(0.5, float(math.ceil(max(feat_df["eff_val"].max(), 0.1) * 10.0) / 10.0))
    if eff_label == "epsilon²" and eff_axis_max < 1.0:
        eff_axis_max = max(0.2, float(math.ceil(max(feat_df["eff_val"].max(), 0.1) * 10.0) / 10.0))

    # Order categories using canonical LV2_META order + any extra unseen keys
    ordered_lv2 = [k for k in LV2_META if k in set(feat_df["Lv2"])]
    for k in sorted(set(feat_df["Lv2"])):
        if k not in ordered_lv2:
            ordered_lv2.append(k)

    sectors = {lv2: int((feat_df["Lv2"] == lv2).sum()) for lv2 in ordered_lv2}
    circos = Circos(sectors, space=4.0, start=0, end=360)

    r_band = (86.5, 92.0)
    r_label = 94.5
    r_prev = (75.5, 84.5)
    r_scat = (62.5, 72.0)
    r_link = 61.0

    pos_lookup: Dict[str, Tuple[str, float]] = {}

    for s_idx, sector in enumerate(circos.sectors):
        lv2 = sector.name
        lmeta = LV2_META.get(lv2, LV2_META["OTHER"])
        color = lmeta["color"]
        sub = feat_df[feat_df["Lv2"] == lv2].sort_values("prevalence_pct", ascending=False).reset_index(drop=True)
        xs = np.arange(len(sub)) + 0.5

        t_band = sector.add_track(r_band)
        t_band.axis(fc=color, ec=BG_WHITE, lw=0.8)
        t_band.text(
            _safe_arc_label(lv2, len(sub)),
            x=sector.center,
            r=(r_band[0] + r_band[1]) / 2.0,
            color=BG_WHITE,
            size=max(4.6, fonts["tick_pt"] - (1.0 if len(sub) >= 2 else 1.7)),
            weight="bold",
            orientation="horizontal",
            adjust_rotation=True,
        )

        lbl_size = max(4.6, fonts["tick_pt"] - (1.0 if len(feat_df) <= 30 else 1.8))
        for xi, row in zip(xs, sub.itertuples()):
            pos_lookup[row.Feature] = (lv2, float(xi))
            _draw_radial_label(sector, float(xi), row.display, r=r_label, size=lbl_size, color=INK_PRIMARY)

        # Outer prevalence slim bar track
        t_prev = sector.add_track(r_prev)
        t_prev.axis(fc="#F8FAFC", ec=RULE_HAIRLINE, lw=0.4)
        t_prev.bar(
            xs, sub["prevalence_pct"].to_numpy(dtype=float),
            width=0.52, vmin=0.0, vmax=100.0,
            fc=color, ec="none", alpha=0.82, zorder=3,
        )
        if s_idx == 0:
            t_prev.yticks(
                [0.0, 100.0], labels=["0", "100%"],
                vmin=0.0, vmax=100.0, side="left", tick_length=0.5,
                label_size=max(4.0, fonts["tick_pt"] - 2.7), label_margin=0.6,
                line_kws={"color": INK_MUTED, "lw": 0.4}, text_kws={"color": INK_SECONDARY},
            )

        # Inner scatter track: effect size / significance (no line plot on categorical axis)
        t_scat = sector.add_track(r_scat)
        t_scat.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.4)
        t_scat.scatter(
            xs, sub["eff_val"].to_numpy(dtype=float),
            vmin=0.0, vmax=eff_axis_max,
            s=14 if len(feat_df) <= 35 else 10,
            c=INK_PRIMARY, edgecolors=BG_WHITE, lw=0.25, zorder=3,
        )
        if s_idx == 0 and eff_map:
            t_scat.yticks(
                [0.0, eff_axis_max], labels=["0", f"{eff_axis_max:.1f}"],
                vmin=0.0, vmax=eff_axis_max, side="left", tick_length=0.5,
                label_size=max(4.0, fonts["tick_pt"] - 2.7), label_margin=0.6,
                line_kws={"color": INK_MUTED, "lw": 0.4}, text_kws={"color": INK_SECONDARY},
            )

    # Central cross-category co-abundance / compositional correlation ribbons
    n_pos = 0
    n_neg = 0
    for row in edges_df.itertuples():
        if row.Feature_A not in pos_lookup or row.Feature_B not in pos_lookup:
            continue
        sec1, x1 = pos_lookup[row.Feature_A]
        sec2, x2 = pos_lookup[row.Feature_B]
        rv = float(row.spearman_r)
        is_pos = rv > 0
        if is_pos:
            n_pos += 1
        else:
            n_neg += 1
        half_w = min(0.38, max(0.14, (abs(rv) - r_thresh + 0.15) * 0.65))
        ribbon_col = COL_TURQUOISE if is_pos else COL_MAGENTA
        circos.link(
            (sec1, max(0.0, x1 - half_w), min(float(sectors[sec1]), x1 + half_w)),
            (sec2, max(0.0, x2 - half_w), min(float(sectors[sec2]), x2 + half_w)),
            r1=r_link,
            r2=r_link,
            color=ribbon_col,
            alpha=0.52,
            height_ratio=0.55,
            lw=0.25,
            ec=BG_WHITE,
        )

    ns_txt = f" (n = {n_samples})" if n_samples is not None else ""
    if title is None:
        title = "Cross-category PGPT co-abundance network"
    subtitle_raw = (
        f"Top {len(edges_df)} Spearman CLR links (compositional correlation; |r| >= {r_thresh:.2f}, q_FDR < {q_thresh:.2f}){ns_txt}: "
        f"{n_pos} positive, {n_neg} negative"
    )
    subtitle = textwrap.fill(subtitle_raw, width=88)
    n_sub_lines = subtitle.count("\n") + 1

    w_in, h_in = journal_figsize(journal, aspect=1.16 + 0.02 * max(0, n_sub_lines - 1))
    fig = circos.plotfig(figsize=(w_in, h_in))
    fig.set_layout_engine(None)
    top_margin = max(0.74, 0.80 - 0.025 * max(0, n_sub_lines - 1))
    fig.subplots_adjust(top=top_margin, bottom=0.14, left=0.04, right=0.96)
    ax = fig.axes[0]
    ax.set_ylim(0, 134)

    if len(edges_df) == 0:
        ax.text(
            0, 0,
            f"0 cross-category pairs\npass |r| >= {r_thresh:.2f}\nand q_FDR < {q_thresh:.2f}",
            ha="center", va="center",
            fontsize=max(6.4, fonts["base_pt"] - 0.6),
            color=INK_SECONDARY,
            linespacing=1.35,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#F8FAFC", "ec": RULE_HAIRLINE, "lw": 0.7},
        )

    fig.text(0.03, 0.980, title, fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.942, subtitle, fontsize=max(6.2, fonts["base_pt"] - 0.6), color=INK_SECONDARY, ha="left", va="top", linespacing=1.2)

    prev_src = "raw OTU" if (raw_otu_df is not None and not raw_otu_df.empty) else "CLR fallback"
    handles = [
        mpatches.Patch(facecolor=COL_TURQUOISE, alpha=0.65, label="Positive co-abundance (r > 0)"),
        mpatches.Patch(facecolor=COL_MAGENTA, alpha=0.65, label="Negative co-abundance (r < 0)"),
        mpatches.Patch(facecolor=COL_SLATE, alpha=0.80, label=f"Outer bars: prevalence % ({prev_src})"),
        plt.Line2D([0], [0], marker="o", linestyle="None", markersize=4.4,
                   markerfacecolor=INK_PRIMARY, markeredgecolor=BG_WHITE,
                   label=f"Inner dots: {eff_label}"),
    ]
    leg_fs = max(5.8, fonts["legend_pt"] - 0.4)
    leg_ncols = compute_legend_ncols(
        [h.get_label() for h in handles],
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 14.0,
        font_pt=leg_fs,
        min_cols=1,
        max_cols=2,
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=leg_ncols,
        frameon=False,
        fontsize=leg_fs,
        labelcolor=INK_SECONDARY,
        columnspacing=1.4,
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
