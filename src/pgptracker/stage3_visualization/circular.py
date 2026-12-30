"""
Circular PGPT summary figures (pyCirclize) and Family -> PLaBAse Lv2 chord diagram.

Provides all 3 signature variants:
- circular_top16_habitat: Top 16 PGPTs with epsilon^2 bars + dominant habitat dot/shape + -log10(q_FDR)
- circular_top16_clean: Top 16 PGPTs with epsilon^2 bars + minimal -log10(q_FDR) lollipops
- circular_all43: Full dataset PGPT profile (supplementary)
Plus chord_family_pgpt linking top 8 families to active PLaBAse Lv2 categories.
"""

from __future__ import annotations

import math
import pathlib
import textwrap
from typing import Dict, List, Optional, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycirclize import Circos

from pgptracker.stage3_visualization.labels import (
    LV2_META,
    clean_family_name,
    format_group_col_label,
    format_pgpt_name,
    format_unique_group_labels,
    get_arc_label,
    get_lv2_category,
    load_plabase_lv3_to_lv2,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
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


def _draw_radial_label(
    sector,
    xi: float,
    text: str,
    r: float,
    size: float,
    color: str = INK_PRIMARY,
    weight: str = "normal",
) -> None:
    rad = sector.x_to_rad(float(xi))
    deg = math.degrees(rad) % 360.0
    if deg < 180.0:
        rot = 90.0 - deg
        ha = "left"
    else:
        rot = 270.0 - deg
        ha = "right"
    sector.text(
        text,
        x=float(xi),
        r=r,
        adjust_rotation=False,
        rotation=rot,
        rotation_mode="anchor",
        ha=ha,
        va="center",
        size=size,
        weight=weight,
        color=color,
    )


def _dominant_group_map(
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    groups: Sequence[str],
    features: Sequence[str],
) -> Dict[str, str]:
    dom: Dict[str, str] = {}
    grp_samples = {
        g: meta_df.index[meta_df[group_col].astype(str) == str(g)].intersection(clr_df.columns)
        for g in groups
    }
    for feat in features:
        if feat not in clr_df.index:
            continue
        means = {
            g: float(clr_df.loc[feat, s].mean())
            for g, s in grp_samples.items()
            if len(s) > 0
        }
        if means:
            dom[feat] = max(means, key=means.get)
    return dom


def build_circular_pgpt(
    da_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    stem: str,
    clr_df: Optional[pd.DataFrame] = None,
    meta_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    top_n: Optional[int] = 16,
    show_dominant_habitat: bool = False,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    n_samples: Optional[int] = None,
    title: Optional[str] = None,
) -> List[pathlib.Path]:
    """Build one circular PGPT summary figure using accurate PLaBAse Lv2 sector labels."""
    lv3_map = load_plabase_lv3_to_lv2()
    fonts = preset_fonts(journal)

    eff_col = "epsilon_sq" if "epsilon_sq" in da_df.columns else (
        "cliffs_delta" if "cliffs_delta" in da_df.columns else None
    )
    has_eff = eff_col is not None
    df = da_df.copy()
    df["Lv2"] = df["Feature"].map(lambda f: get_lv2_category(f, lv3_map))
    df["display"] = df["Feature"].map(format_pgpt_name)
    df["neglog10_q"] = -np.log10(np.clip(pd.to_numeric(df["q_value"], errors="coerce").astype(float), 1e-300, 1.0))
    df["eff_abs"] = pd.to_numeric(df[eff_col], errors="coerce").astype(float).abs() if has_eff else np.nan
    df["sort_key"] = df["eff_abs"].fillna(df["neglog10_q"]).fillna(0.0)

    if top_n is not None and len(df) > top_n:
        df = df.sort_values(["sort_key", "neglog10_q"], ascending=[False, False]).head(top_n).copy()

    n_sig = int((pd.to_numeric(df["q_value"], errors="coerce").astype(float) < 0.05).sum())
    nlq_finite = df["neglog10_q"].to_numpy(dtype=float)
    nlq_finite = nlq_finite[np.isfinite(nlq_finite)]
    if nlq_finite.size > 0:
        nlq_min, nlq_max = float(nlq_finite.min()), float(nlq_finite.max())
        nlq_axis_max = max(2.0, float(math.ceil(nlq_max)))
    else:
        nlq_min, nlq_max = 0.0, 0.0
        nlq_axis_max = 2.0
    df["neglog10_q"] = df["neglog10_q"].fillna(0.0)

    if has_eff:
        eff_finite = df["eff_abs"].to_numpy(dtype=float)
        eff_finite = eff_finite[np.isfinite(eff_finite)]
        if eff_finite.size > 0:
            eff_min, eff_max = float(eff_finite.min()), float(eff_finite.max())
            eff_axis_max = max(0.1, math.ceil(eff_max * 10.0) / 10.0) if eff_col == "epsilon_sq" else max(0.5, math.ceil(eff_max * 10.0) / 10.0)
            if eff_col == "epsilon_sq" and eff_axis_max < 0.70 and eff_max <= 0.70:
                eff_axis_max = 0.70
            df["eff_abs"] = df["eff_abs"].fillna(0.0)
        else:
            has_eff = False
            eff_min = eff_max = 0.0
            eff_axis_max = 1.0
    else:
        eff_min = eff_max = 0.0
        eff_axis_max = 1.0

    ordered_lv2 = [k for k in LV2_META if k in set(df["Lv2"])]
    sectors = {lv2: int((df["Lv2"] == lv2).sum()) for lv2 in ordered_lv2}
    is_compact = top_n is not None and top_n <= 20
    circos = Circos(sectors, space=6.0 if is_compact else 3.8, start=0, end=360)

    r_band_in, r_band_out = (79.0, 88.0) if is_compact else (82.0, 89.5)
    r_label = r_band_out + (3.2 if is_compact else 2.8)
    r_eff = (56.0, 76.5) if is_compact else (59.5, 79.5)
    r_inner = (38.0, 53.0) if (is_compact and show_dominant_habitat) else (34.0, 53.5)

    groups: List[str] = []
    group_styles: Dict[str, Dict[str, str]] = {}
    dom_map: Dict[str, str] = {}
    if show_dominant_habitat and clr_df is not None and meta_df is not None and group_col in meta_df.columns:
        groups = sorted(meta_df[group_col].dropna().astype(str).unique().tolist())
        # Keep EMP canonical order if present for visual stability
        emp_pref = ["dry lake", "agricultural soil", "plant-associated habitat", "biofilter", "extreme high temperature habitat"]
        if all(g in groups for g in emp_pref):
            groups = emp_pref + [g for g in groups if g not in emp_pref]
        group_styles = assign_group_style(groups)
        dom_map = _dominant_group_map(clr_df, meta_df, group_col, groups, df["Feature"].tolist())

    for s_idx, sector in enumerate(circos.sectors):
        lv2 = sector.name
        lmeta = LV2_META.get(lv2, LV2_META["OTHER"])
        color = lmeta["color"]
        sub = df[df["Lv2"] == lv2].sort_values("sort_key", ascending=False).reset_index(drop=True)
        xs = np.arange(len(sub)) + 0.5

        t_band = sector.add_track((r_band_in, r_band_out))
        t_band.axis(fc=color, ec=BG_WHITE, lw=0.9)
        arc_text = get_arc_label(lv2, len(sub))
        if lv2 == "PHYTOHORMONE|PLANT_SIGNAL_PRODUCTION":
            arc_text = "Phyto." if len(sub) <= 3 else ("Phyto. & Sig." if len(sub) <= 6 else "Phyto. & Signals")
        elif lv2 == "COMPETITIVE_EXCLUSION|CE" and 2 <= len(sub) <= 4:
            arc_text = "Comp. Excl."
        elif lv2 == "COLONIZING_PLANT_SYSTEM" and 2 <= len(sub) <= 3:
            arc_text = "Colon."
        elif lv2 == "BIO-FERTILIZATION" and 2 <= len(sub) <= 3:
            arc_text = "Bio-fert."
        t_band.text(
            arc_text,
            x=sector.center,
            r=(r_band_in + r_band_out) / 2.0,
            color=BG_WHITE,
            size=max(5.2, fonts["tick_pt"] - (0.6 if len(sub) >= 2 else 1.2)),
            weight="bold",
            orientation="horizontal",
            adjust_rotation=True,
        )

        lbl_size = max(5.6, fonts["label_pt"] + 0.1) if is_compact else max(5.1, fonts["tick_pt"] - 1.2)
        for xi, row in zip(xs, sub.itertuples()):
            _draw_radial_label(sector, float(xi), row.display, r=r_label, size=lbl_size, color=INK_PRIMARY)

        # Middle track: effect size bars (only when real effect column exists; avoid duplicating -log10 q_FDR)
        if has_eff:
            t_eff = sector.add_track(r_eff)
            t_eff.axis(fc="#F8FAFC", ec=RULE_HAIRLINE, lw=0.5)
            for frac in (0.33, 0.67):
                gv = eff_axis_max * frac
                t_eff.line([0, sector.size], [gv, gv], vmin=0, vmax=eff_axis_max, color=RULE_HAIRLINE, lw=0.45, zorder=1)
            t_eff.bar(
                xs,
                sub["eff_abs"].to_numpy(),
                width=0.62 if is_compact else 0.68,
                vmin=0,
                vmax=eff_axis_max,
                fc=color,
                ec="none",
                alpha=0.88,
                zorder=3,
            )
            if s_idx == 0:
                mid = eff_axis_max / 2.0
                t_eff.yticks(
                    [0.0, mid, eff_axis_max],
                    labels=["0", f"{mid:.2f}", f"{eff_axis_max:.1f}"],
                    vmin=0,
                    vmax=eff_axis_max,
                    side="left",
                    tick_length=0.8,
                    label_size=max(5.0, fonts["tick_pt"] - 1.6),
                    label_margin=0.6,
                    line_kws={"color": INK_MUTED, "lw": 0.5},
                    text_kws={"color": INK_SECONDARY},
                )

        # Inner track: dominant group dot+shape OR -log10(q_FDR) lollipops
        if show_dominant_habitat and dom_map:
            t_dom = sector.add_track(r_inner)
            t_dom.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.5)
            for xi, row in zip(xs, sub.itertuples()):
                grp = dom_map.get(row.Feature)
                if grp is not None:
                    st = group_styles[grp]
                    t_dom.scatter(
                        [float(xi)],
                        [0.68],
                        vmin=0,
                        vmax=1.0,
                        s=64,
                        c=st["color"],
                        marker=st["marker"],
                        edgecolors=BG_WHITE,
                        lw=0.7,
                        zorder=4,
                    )
                t_dom.text(
                    f"{row.neglog10_q:.1f}",
                    x=float(xi),
                    r=r_inner[0] + (r_inner[1] - r_inner[0]) * 0.24,
                    size=max(5.0, fonts["tick_pt"] - 1.2),
                    color=INK_SECONDARY,
                    weight="medium",
                    adjust_rotation=True,
                )
        else:
            t_nlq = sector.add_track(r_inner)
            t_nlq.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.5)
            q05 = -math.log10(0.05)
            for gv in (nlq_axis_max / 2.0, nlq_axis_max):
                t_nlq.line([0, sector.size], [gv, gv], vmin=0, vmax=nlq_axis_max, color=RULE_HAIRLINE, lw=0.4, zorder=1)
            t_nlq.line([0, sector.size], [q05, q05], vmin=0, vmax=nlq_axis_max, color=COL_AMBER, lw=0.85, ls="--", zorder=2)
            for xi, val in zip(xs, sub["neglog10_q"].to_numpy()):
                t_nlq.line([float(xi), float(xi)], [0.0, float(val)], vmin=0, vmax=nlq_axis_max, color="#64748B", lw=1.05 if is_compact else 0.85, zorder=3)
            t_nlq.scatter(
                xs,
                sub["neglog10_q"].to_numpy(),
                vmin=0,
                vmax=nlq_axis_max,
                s=28 if is_compact else 14,
                c=INK_PRIMARY,
                edgecolors=BG_WHITE,
                lw=0.35,
                zorder=4,
            )
            if s_idx == 0:
                t_nlq.yticks(
                    [0.0, q05, nlq_axis_max / 2.0, nlq_axis_max],
                    labels=["0", "q=.05", f"{nlq_axis_max/2.0:.1f}", f"{int(nlq_axis_max)}"],
                    vmin=0,
                    vmax=nlq_axis_max,
                    side="left",
                    tick_length=0.8,
                    label_size=max(4.8, fonts["tick_pt"] - 1.8),
                    label_margin=0.6,
                    line_kws={"color": INK_MUTED, "lw": 0.5},
                    text_kws={"color": INK_SECONDARY},
                )

    has_dom_legend = bool(show_dominant_habitat and dom_map)
    hab_label_map = format_unique_group_labels(groups, max_chars=24) if has_dom_legend else {}
    hab_labels = [hab_label_map[g] for g in groups] if has_dom_legend else []
    leg_ncols = compute_legend_ncols(
        hab_labels,
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 14.0,
        font_pt=fonts["legend_pt"],
        min_cols=2,
        max_cols=5,
    ) if hab_labels else 1
    n_leg_rows = math.ceil(len(hab_labels) / leg_ncols) if hab_labels else 0

    aspect = 1.24 if has_dom_legend else 1.15
    if has_dom_legend and n_leg_rows >= 2:
        aspect += 0.045 * (n_leg_rows - 1)
    w_in, h_in = journal_figsize(journal, aspect=aspect)
    fig = circos.plotfig(figsize=(w_in, h_in))
    fig.set_layout_engine(None)

    bottom_margin = (0.20 + 0.032 * max(0, n_leg_rows - 1)) if has_dom_legend else 0.16
    fig.subplots_adjust(top=0.80, bottom=bottom_margin, left=0.04, right=0.96)
    ax = fig.axes[0]
    ax.set_ylim(0, 144 if has_dom_legend else 136)

    ns_txt = f" (n = {n_samples})" if n_samples is not None else ""
    sig_line = f"{n_sig}/{len(df)} q_FDR < 0.05" if n_sig < len(df) else "All q_FDR < 0.05"
    ax.text(
        0, 0,
        f"PGPT Profile{ns_txt}\n{len(df)} traits\n{sig_line}",
        ha="center", va="center", fontsize=fonts["base_pt"], color=INK_PRIMARY, linespacing=1.35, weight="medium",
    )

    eff_lbl = "epsilon²" if eff_col == "epsilon_sq" else "|Cliff's delta|" if eff_col == "cliffs_delta" else None
    grp_label = format_group_col_label(group_col, default="group")
    if title is None:
        title = (
            f"Top {len(df)} differentiated PGPTs and dominant {grp_label.lower()}"
            if (has_dom_legend and top_n is not None)
            else f"Top {len(df)} differentiated PGPTs by PLaBAse category"
            if top_n is not None
            else f"All {len(df)} PGPTs by PLaBAse Lv2 category"
        )
    if has_eff and eff_lbl:
        subtitle = f"Effect size ({eff_lbl}: {eff_min:.2f} to {eff_max:.2f}) and significance (-log10 q_FDR: {nlq_min:.2f} to {nlq_max:.2f})"
    else:
        subtitle = f"No effect-size column; showing significance only (-log10 q_FDR: {nlq_min:.2f} to {nlq_max:.2f})"
    if n_sig == 0:
        subtitle += " [0 passed FDR q < 0.05]"
    subtitle = textwrap.fill(subtitle, width=90)

    fig.text(0.03, 0.980, title, fontsize=fonts["title_pt"] - (0.6 if len(title) > 52 else 0.0), weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.942, subtitle, fontsize=fonts["base_pt"] - 0.2, color=INK_SECONDARY, ha="left", va="top", linespacing=1.2)

    if has_dom_legend:
        hab_handles = [
            plt.Line2D(
                [0], [0],
                marker=group_styles[g]["marker"],
                linestyle="None",
                markersize=6.6,
                markerfacecolor=group_styles[g]["color"],
                markeredgecolor=BG_WHITE,
                markeredgewidth=0.6,
                label=lbl,
            )
            for g, lbl in zip(groups, hab_labels)
        ]
        bar_handles = []
        if has_eff and eff_lbl:
            bar_handles.append(
                mpatches.Patch(facecolor=COL_SLATE, edgecolor="none", alpha=0.88, label=f"Middle bars: {eff_lbl} (0 to {eff_axis_max:.1f})")
            )
        bar_handles.append(
            plt.Line2D([0], [0], linestyle="None", marker="", label="Inner values: -log10(q_FDR)")
        )
        fig.legend(
            handles=hab_handles, loc="lower center", bbox_to_anchor=(0.5, 0.044),
            ncol=leg_ncols, frameon=False, fontsize=fonts["legend_pt"],
            title=f"Dominant {grp_label.lower()} (highest mean CLR)", title_fontsize=fonts["legend_pt"],
            handletextpad=0.35, columnspacing=1.0,
        )
        fig.legend(
            handles=bar_handles, loc="lower center", bbox_to_anchor=(0.5, 0.008),
            ncol=max(1, len(bar_handles)), frameon=False, fontsize=fonts["legend_pt"] - 0.3,
            labelcolor=INK_SECONDARY, columnspacing=1.4,
        )
    else:
        handles = []
        if has_eff and eff_lbl:
            handles.append(
                mpatches.Patch(facecolor=COL_SLATE, edgecolor="none", alpha=0.88, label=f"Middle bars: {eff_lbl} (0 to {eff_axis_max:.1f}, sorted descending per sector)")
            )
        handles += [
            plt.Line2D([0], [0], color="#64748B", lw=1.0, marker="o", markersize=4.8, markerfacecolor=INK_PRIMARY, markeredgecolor=BG_WHITE, label=f"Inner lollipops: -log10(q_FDR) ({nlq_min:.2f} to {nlq_max:.2f}; scale 0 to {int(nlq_axis_max)})"),
            plt.Line2D([0], [0], color=COL_AMBER, lw=0.95, ls="--", label="Significance threshold: q_FDR = 0.05 (-log10 = 1.30)"),
        ]
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
            ncol=1, frameon=False, fontsize=fonts["legend_pt"], labelcolor=INK_SECONDARY, handlelength=1.8,
        )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def build_chord_family_pgpt(
    strat_otu_df: pd.DataFrame,
    strat_tax_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    stem: str = "01d_chord_family_pgpt",
    top_k_families: int = 8,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    n_samples: Optional[int] = None,
) -> List[pathlib.Path]:
    """Build chord diagram linking top K families (neutral slate) to active PLaBAse Lv2 categories."""
    if strat_otu_df is None or strat_otu_df.empty or strat_tax_df is None or strat_tax_df.empty:
        return []
    common_idx = strat_otu_df.index.intersection(strat_tax_df.index)
    if len(common_idx) == 0:
        return []
    otu_aligned = strat_otu_df.loc[common_idx]
    tax_aligned = strat_tax_df.loc[common_idx]

    lv3_map = load_plabase_lv3_to_lv2()
    fonts = preset_fonts(journal)

    totals = otu_aligned.sum(axis=1)
    tax_col = "Taxon" if "Taxon" in tax_aligned.columns else tax_aligned.columns[0]
    pgpt_col = "PGPT" if "PGPT" in tax_aligned.columns else tax_aligned.columns[-1]

    df = pd.DataFrame({
        "Family": tax_aligned[tax_col].map(clean_family_name),
        "PGPT": tax_aligned[pgpt_col],
        "Abundance": totals,
    }, index=common_idx)
    df["Lv2"] = df["PGPT"].map(lambda p: get_lv2_category(p, lv3_map))
    df = df[df["Lv2"] != "OTHER"]
    if df.empty:
        return []

    top_fams = df.groupby("Family")["Abundance"].sum().sort_values(ascending=False).head(top_k_families).index.tolist()
    sub = df[df["Family"].isin(top_fams)]
    mat = sub.pivot_table(index="Family", columns="Lv2", values="Abundance", aggfunc="sum", fill_value=0.0) / 1e6

    top2_pairs = set()
    active_lv2 = set()
    for fam in top_fams:
        for lv2 in mat.loc[fam].sort_values(ascending=False).head(2).index.tolist():
            if float(mat.loc[fam, lv2]) > 0:
                top2_pairs.add((fam, lv2))
                active_lv2.add(lv2)

    all_lv2 = [k for k in LV2_META if k in mat.columns]
    omitted_lv2 = [LV2_META[k]["label"] for k in all_lv2 if k not in active_lv2]
    kept_lv2 = [k for k in all_lv2 if k in active_lv2]
    if not kept_lv2:
        return []

    lv2_labels = [LV2_META[k]["label"] for k in kept_lv2]
    label_to_lv2 = {LV2_META[k]["label"]: k for k in kept_lv2}
    nodes = top_fams + lv2_labels
    sq = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for fam in top_fams:
        for lv2 in kept_lv2:
            lbl = LV2_META[lv2]["label"]
            val = float(mat.loc[fam, lv2])
            sq.loc[fam, lbl] = val
            sq.loc[lbl, fam] = val
    if float(sq.to_numpy(dtype=float).sum()) <= 0.0:
        return []

    cmap: Dict[str, str] = {fam: "#CFD8DC" for fam in top_fams}
    for lv2 in kept_lv2:
        cmap[LV2_META[lv2]["label"]] = LV2_META[lv2]["color"]

    spaces = [4.5] * max(0, len(top_fams) - 1) + [15.0] + [5.0] * max(0, len(lv2_labels) - 1) + [15.0]

    def link_kws_handler(s1: str, s2: str) -> Dict[str, object]:
        fam = s1 if s1 in top_fams else s2
        lbl = s2 if s1 in top_fams else s1
        lv2 = label_to_lv2.get(lbl)
        if lv2 is not None and (fam, lv2) in top2_pairs:
            return {"fc": LV2_META[lv2]["color"], "alpha": 0.72, "ec": BG_WHITE, "lw": 0.3, "zorder": 3}
        return {"fc": "#ECEFF1", "alpha": 0.25, "ec": "none", "lw": 0.0, "zorder": 1}

    circos = Circos.chord_diagram(
        sq,
        start=0,
        end=360,
        space=spaces,
        r_lim=(86, 92.5),
        cmap=cmap,
        label_kws={"size": 1, "color": "none"},
        link_kws_handler=link_kws_handler,
    )

    for sector in circos.sectors:
        is_fam = sector.name in top_fams
        for track in sector.tracks:
            track.axis(fc=cmap[sector.name], ec="#90A4AE" if is_fam else BG_WHITE, lw=0.35)
        _draw_radial_label(
            sector,
            sector.center,
            sector.name,
            r=96.0,
            size=fonts["label_pt"] if not is_fam else fonts["tick_pt"],
            color=INK_PRIMARY if is_fam else cmap[sector.name],
            weight="bold" if not is_fam else "normal",
        )

    ns_txt = f" (n = {n_samples})" if n_samples is not None else ""
    omitted_raw = f"Omitted zero top-2 arcs: {', '.join(omitted_lv2)}." if omitted_lv2 else "All categories carry top-2 links."
    omitted_note = textwrap.fill(omitted_raw, width=86)
    sub_body = (
        f"Top {len(top_fams)} families (right, slate) linked to PLaBAse Lv2 categories (left); "
        f"ribbon width encodes summed stratified abundance{ns_txt}."
    )
    subtitle_txt = f"{textwrap.fill(sub_body, width=86)}\n{omitted_note}"
    n_sub_lines = subtitle_txt.count("\n") + 1

    w_in, h_in = journal_figsize(journal, aspect=1.20)
    fig = circos.plotfig(figsize=(w_in, h_in))
    fig.set_layout_engine(None)
    top_margin = max(0.68, 0.75 - 0.020 * max(0, n_sub_lines - 2))
    fig.subplots_adjust(top=top_margin, bottom=0.04, left=0.04, right=0.96)
    fig.axes[0].set_ylim(0, 150)

    fig.text(0.03, 0.980, "Dominant bacterial families and top PLaBAse links", fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(
        0.03, 0.942,
        subtitle_txt,
        fontsize=fonts["base_pt"] - 0.5,
        color=INK_SECONDARY,
        ha="left",
        va="top",
        linespacing=1.26,
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
