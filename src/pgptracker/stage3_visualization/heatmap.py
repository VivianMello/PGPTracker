"""
Row-centered CLR heatmap (pure Matplotlib grid + pcolormesh, zero tick stubble).
"""

from __future__ import annotations

import math
import pathlib
import textwrap
from typing import List, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage

from pgptracker.stage3_visualization.labels import (
    LV2_META,
    format_pgpt_name,
    format_unique_group_labels,
    get_lv2_category,
    load_plabase_lv3_to_lv2,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CMAP_DIVERGING,
    COL_AMBER,
    COL_SLATE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    JOURNAL_PRESETS,
    RULE_HAIRLINE,
    assign_group_style,
    compute_legend_ncols,
    journal_figsize,
    preset_fonts,
    save_figure,
)


def build_heatmap_clr_centered(
    da_df: pd.DataFrame,
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    stem: str = "02_heatmap_clr_centered",
    top_n: int = 24,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """
    Plot row-centered CLR enrichment (clipped symmetrically at p95) grouped by
    PLaBAse Lv2 category (rows) and metadata group (columns).
    """
    lv3_map = load_plabase_lv3_to_lv2()
    fonts = preset_fonts(journal)

    df = da_df.copy()
    df = df[df["Feature"].isin(clr_df.index)].copy()
    if df.empty:
        return []

    df["Lv2"] = df["Feature"].map(lambda f: get_lv2_category(f, lv3_map))
    df["display"] = df["Feature"].map(format_pgpt_name)
    df["neglog10_q"] = -np.log10(np.clip(df["q_value"].astype(float), 1e-300, 1.0))

    n_sig_fdr = int((df["q_value"].astype(float) < 0.05).sum())
    eff_col = "epsilon_sq" if "epsilon_sq" in df.columns else (
        "cliffs_delta" if "cliffs_delta" in df.columns else None
    )
    if n_sig_fdr == 0:
        top_df = df.sort_values("p_value", ascending=True).head(top_n).copy()
        title_txt = f"Top {len(top_df)} PGPTs by nominal p-value (0 passed FDR q < 0.05)"
    elif eff_col:
        df["_eff_abs"] = df[eff_col].astype(float).abs()
        top_df = df.sort_values(["_eff_abs", "neglog10_q"], ascending=[False, False]).head(top_n).copy()
        title_txt = f"Row-centered CLR enrichment across top {len(top_df)} PGPTs"
    else:
        top_df = df.sort_values("q_value", ascending=True).head(top_n).copy()
        title_txt = f"Row-centered CLR enrichment across top {len(top_df)} PGPTs"

    row_groups: List[Tuple[str, pd.DataFrame]] = []
    for lv2 in LV2_META:
        sub = top_df[top_df["Lv2"] == lv2]
        if len(sub) > 0:
            row_groups.append((lv2, sub))

    if not row_groups:
        return []

    all_features = [f for _, g in row_groups for f in g["Feature"].tolist()]
    clr_sub = clr_df.loc[all_features].copy()
    clr_centered = clr_sub.sub(clr_sub.mean(axis=1), axis=0)

    raw_groups = sorted(meta_df[group_col].dropna().astype(str).unique().tolist())
    emp_pref = ["dry lake", "agricultural soil", "plant-associated habitat", "biofilter", "extreme high temperature habitat"]
    if all(g in raw_groups for g in emp_pref):
        raw_groups = emp_pref + [g for g in raw_groups if g not in emp_pref]
    grp_styles = assign_group_style(raw_groups)

    col_groups: List[Tuple[str, List[str]]] = []
    for grp in raw_groups:
        samps = [s for s in meta_df.index[meta_df[group_col].astype(str) == grp].tolist() if s in clr_centered.columns]
        if not samps:
            continue
        if len(samps) >= 3 and len(all_features) >= 2:
            try:
                order = leaves_list(linkage(clr_centered[samps].T.values, method="ward"))
                samps = [samps[i] for i in order]
            except Exception:
                pass
        col_groups.append((grp, samps))

    if not col_groups:
        return []

    all_samples = [s for _, ss in col_groups for s in ss]
    mat_rc = clr_centered[all_samples].values
    abs_rc = np.abs(mat_rc)
    clip_p95 = float(np.nanpercentile(abs_rc, 95)) if np.isfinite(abs_rc).any() else 1.0
    vlim = round(clip_p95, 2) if (np.isfinite(clip_p95) and clip_p95 > 1e-6) else 1.0

    nlq_max = float(df["neglog10_q"].max())
    if not np.isfinite(nlq_max) or nlq_max < 0.0:
        nlq_max = 0.0
    bar_xmax = max(2.0, float(math.ceil(nlq_max)))
    q05 = -math.log10(0.05)

    row_heights = [len(g) for _, g in row_groups]
    col_widths = [len(ss) for _, ss in col_groups]

    left_margin = 0.24
    strip_w = 0.014
    strip_gap = 0.007
    matrix_left = left_margin + strip_w + strip_gap
    matrix_total_w = 0.505
    col_gap = 0.007
    avail_w = matrix_total_w - col_gap * max(0, len(col_groups) - 1)
    total_cols = sum(col_widths)

    bar_gap = 0.032
    bar_left = matrix_left + matrix_total_w + bar_gap
    bar_w = 0.155

    col_xspans: List[Tuple[float, float]] = []
    cur_x = matrix_left
    for cw in col_widths:
        w = avail_w * (cw / total_cols)
        col_xspans.append((cur_x, w))
        cur_x += w + col_gap

    # Prepare concise unique headers and compute exact rotated header height so labels
    # never collide with title/subtitle or the right-hand -log10(q_FDR) heading.
    header_entries: List[Tuple[str, float]] = []
    any_rotated = any(w < 0.16 for _x0, w in col_xspans)
    max_chars = 18 if any_rotated else 22
    unique_labels = format_unique_group_labels([grp for grp, _s in col_groups], max_chars=max_chars)
    for (grp, samps), (_x0, w) in zip(col_groups, col_xspans):
        angle = 30.0 if w < 0.16 else 0.0
        hdr = f"{unique_labels[grp]} (n={len(samps)})"
        header_entries.append((hdr, angle))

    subtitle_raw = (
        f"Each trait row is centered at its own mean (n = {len(all_samples)}): "
        "turquoise (+) enriched, magenta (-) depleted. Columns Ward-ordered within group."
    )
    subtitle_txt = textwrap.fill(subtitle_raw, width=96)
    n_sub_lines = subtitle_txt.count("\n") + 1
    subtitle_y = 0.928
    subtitle_bottom_est = subtitle_y - 0.028 * n_sub_lines

    header_pt = max(5.8, fonts["label_pt"] - (1.0 if len(col_groups) >= 5 else 0.3))
    w_in, h_in = journal_figsize(journal, aspect=0.86 if any_rotated else 0.80)
    if any_rotated:
        max_rot_len = max((len(t) for t, ang in header_entries if ang > 0), default=0)
        # Project rotated text width onto vertical axis in figure coordinates.
        proj_in = (max_rot_len * header_pt * 0.56 / 72.0) * math.sin(math.radians(30.0)) + (header_pt * 1.15 / 72.0)
        needed_hdr_frac = proj_in / h_in
    else:
        needed_hdr_frac = (header_pt * 1.35 / 72.0) / h_in

    hab_bar_h = 0.016
    hab_bar_gap_below = 0.010
    hdr_gap_above_bar = 0.008
    clearance_below_sub = 0.026
    top_y = min(0.755, max(0.56, subtitle_bottom_est - clearance_below_sub - needed_hdr_frac - hdr_gap_above_bar - hab_bar_h - hab_bar_gap_below))
    bottom_y = 0.225
    row_gap = 0.010
    avail_h = (top_y - bottom_y) - row_gap * max(0, len(row_groups) - 1)
    total_rows = sum(row_heights)

    fig = plt.figure(figsize=(w_in, h_in), facecolor=BG_WHITE)

    row_yspans: List[Tuple[float, float]] = []
    cur_y = top_y
    for rh in row_heights:
        h = avail_h * (rh / total_rows)
        row_yspans.append((cur_y - h, h))
        cur_y -= h + row_gap

    hab_bar_y = top_y + hab_bar_gap_below
    for (grp, _samps), (x0, w), (hdr_txt, angle) in zip(col_groups, col_xspans, header_entries):
        ax_hb = fig.add_axes([x0, hab_bar_y, w, hab_bar_h])
        ax_hb.set_facecolor(grp_styles[grp]["color"])
        for sp in ax_hb.spines.values():
            sp.set_visible(False)
        ax_hb.set_xticks([])
        ax_hb.set_yticks([])

        fig.text(
            x0 + (w * 0.35 if angle else w * 0.5),
            hab_bar_y + hab_bar_h + hdr_gap_above_bar,
            hdr_txt,
            fontsize=header_pt,
            weight="medium",
            color=INK_PRIMARY,
            ha="left" if angle else "center",
            va="bottom",
            rotation=angle,
            rotation_mode="anchor",
        )

    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    mesh_ref = None

    for r_idx, ((lv2, sub), (y0, h)) in enumerate(zip(row_groups, row_yspans)):
        feats = sub["Feature"].tolist()
        disp_names = sub["display"].tolist()
        nlqs = sub["neglog10_q"].to_numpy()
        n_r = len(feats)

        ax_st = fig.add_axes([left_margin, y0, strip_w, h])
        ax_st.set_facecolor(LV2_META.get(lv2, LV2_META["OTHER"])["color"])
        for sp in ax_st.spines.values():
            sp.set_visible(False)
        ax_st.set_xticks([])
        ax_st.set_ylim(n_r, 0)
        ax_st.set_yticks(np.arange(n_r) + 0.5)
        ax_st.set_yticklabels(disp_names, fontsize=fonts["label_pt"] - 0.3, color=INK_PRIMARY)
        ax_st.tick_params(axis="y", length=0, pad=5)

        for (grp, samps), (x0, w) in zip(col_groups, col_xspans):
            ax_hm = fig.add_axes([x0, y0, w, h])
            mesh_ref = ax_hm.pcolormesh(
                clr_centered.loc[feats, samps].values,
                cmap=CMAP_DIVERGING,
                norm=norm,
                edgecolors="none",
                shading="flat",
                rasterized=False,
            )
            ax_hm.set_xlim(0, len(samps))
            ax_hm.set_ylim(n_r, 0)
            ax_hm.set_xticks([])
            ax_hm.set_yticks([])
            ax_hm.tick_params(which="both", length=0)
            for sp in ax_hm.spines.values():
                sp.set_edgecolor(RULE_HAIRLINE)
                sp.set_linewidth(0.4)

        ax_bar = fig.add_axes([bar_left, y0, bar_w, h])
        ax_bar.set_facecolor(BG_WHITE)
        y_pos = np.arange(n_r) + 0.5
        ax_bar.axvline(q05, color=COL_AMBER, lw=0.8, ls="--", zorder=1)
        ax_bar.axvline(bar_xmax / 2.0, color=RULE_HAIRLINE, lw=0.5, zorder=1)
        ax_bar.barh(y_pos, nlqs, height=0.60, color=COL_SLATE, alpha=0.86, edgecolor="none", zorder=3)
        for yi, val in zip(y_pos, nlqs):
            ax_bar.text(val + bar_xmax * 0.03, yi, f"{val:.1f}", va="center", ha="left", fontsize=fonts["tick_pt"] - 0.6, color=INK_SECONDARY)
        ax_bar.set_xlim(0, bar_xmax * 1.24)
        ax_bar.set_ylim(n_r, 0)
        ax_bar.set_yticks([])
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.spines["left"].set_color(RULE_HAIRLINE)
        ax_bar.spines["left"].set_linewidth(0.6)

        if r_idx == len(row_groups) - 1:
            ax_bar.spines["bottom"].set_color(INK_MUTED)
            ax_bar.spines["bottom"].set_linewidth(0.6)
            mid = bar_xmax / 2.0
            ax_bar.set_xticks([0, mid, bar_xmax])
            ax_bar.set_xticklabels(["0", f"{mid:.1f}", f"{int(bar_xmax)}"], fontsize=fonts["tick_pt"] - 0.4, color=INK_SECONDARY, rotation=0)
            ax_bar.tick_params(axis="x", length=2.4, width=0.6, color=INK_MUTED, pad=2)
            ax_bar.set_xlabel("-log10(q_FDR)", fontsize=fonts["label_pt"] - 0.4, color=INK_PRIMARY, labelpad=3)
        else:
            ax_bar.spines["bottom"].set_visible(False)
            ax_bar.set_xticks([])
            ax_bar.tick_params(axis="x", length=0)

    # Align the q_FDR heading to the right edge of the bar column so it clears rotated headers.
    fig.text(
        bar_left + bar_w,
        hab_bar_y + hab_bar_h + hdr_gap_above_bar,
        "-log10(q_FDR)\n(dash: q=0.05)",
        fontsize=max(5.5, fonts["tick_pt"] - 0.6),
        color=INK_SECONDARY,
        ha="right",
        va="bottom",
        linespacing=1.18,
    )

    cb_w = 0.32
    cb_x = matrix_left + (matrix_total_w - cb_w) / 2.0
    cb_ax = fig.add_axes([cb_x, 0.135, cb_w, 0.017])
    cb = fig.colorbar(mesh_ref, cax=cb_ax, orientation="horizontal")
    cb.outline.set_edgecolor(RULE_HAIRLINE)
    cb.outline.set_linewidth(0.6)
    cb.set_ticks([-vlim, -vlim / 2.0, 0.0, vlim / 2.0, vlim])
    cb.set_ticklabels([f"-{vlim:.2f}", f"-{vlim/2:.2f}", "0", f"+{vlim/2:.2f}", f"+{vlim:.2f}"])
    cb.ax.tick_params(which="minor", length=0)
    cb.ax.tick_params(which="major", labelsize=fonts["tick_pt"] - 0.3, length=2.2, width=0.5, color=INK_MUTED, labelcolor=INK_SECONDARY)
    cb.set_label(
        f"Row-centered CLR (clipped symmetrically at +/-{vlim:.2f}, p95)",
        fontsize=fonts["label_pt"] - 0.2,
        color=INK_PRIMARY,
        labelpad=3,
    )

    lv2_handles = [
        mpatches.Patch(facecolor=LV2_META.get(lv2, LV2_META["OTHER"])["color"], edgecolor="none", label=LV2_META.get(lv2, LV2_META["OTHER"])["label"])
        for lv2, _ in row_groups
    ]
    leg_fs = fonts["legend_pt"] - 0.4
    leg_ncols = compute_legend_ncols(
        [h.get_label() for h in lv2_handles],
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 14.0,
        font_pt=leg_fs,
        min_cols=2,
        max_cols=4,
    )
    fig.legend(
        handles=lv2_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.008),
        ncol=leg_ncols,
        frameon=False,
        fontsize=leg_fs,
        labelcolor=INK_SECONDARY,
        handlelength=1.1,
        columnspacing=1.0,
    )

    fig.text(0.025, 0.968, title_txt, fontsize=fonts["title_pt"] - (0.6 if len(title_txt) > 54 else 0.0), weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(
        0.025, subtitle_y,
        subtitle_txt,
        fontsize=fonts["base_pt"] - 0.3,
        color=INK_SECONDARY,
        ha="left",
        va="top",
        linespacing=1.22,
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written

