"""
Functional taxonomic turnover by habitat (100% stacked horizontal bars).

Selects top driving families by mean relative contribution across habitats
(equal weight per habitat so smaller habitats are not swamped by sample count).
"""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from pgptracker.stage3_visualization.labels import (
    clean_family_name,
    clean_habitat_label,
    format_pgpt_name,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CATEGORICAL_PALETTE,
    COL_OTHER_GREY,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    RULE_HAIRLINE,
    journal_figsize,
    preset_fonts,
    save_figure,
)


def compute_turnover_tables(
    strat_otu_df: pd.DataFrame,
    strat_tax_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    *,
    selected_pgpts: Optional[Sequence[str]] = None,
    n_pgpts: int = 6,
    top_n_families: int = 7,
) -> Tuple[List[str], List[str], List[str], Dict[str, int], Dict[str, pd.DataFrame], Dict[str, float]]:
    """
    Compute per-habitat relative family shares and select top driving families
    by mean relative contribution across habitats (balanced across groups).
    """
    if strat_otu_df is None or strat_otu_df.empty or strat_tax_df is None or strat_tax_df.empty:
        return [], [], [], {}, {}, {}
    if meta_df is None or meta_df.empty or not group_col or group_col not in meta_df.columns:
        return [], [], [], {}, {}, {}

    common_idx = strat_otu_df.index.intersection(strat_tax_df.index)
    if len(common_idx) == 0:
        return [], [], [], {}, {}, {}
    otu_aligned = strat_otu_df.loc[common_idx]
    tax_aligned = strat_tax_df.loc[common_idx]

    tax_col = "Taxon" if "Taxon" in tax_aligned.columns else tax_aligned.columns[0]
    pgpt_col = "PGPT" if "PGPT" in tax_aligned.columns else tax_aligned.columns[-1]

    groups = sorted(meta_df[group_col].dropna().astype(str).unique().tolist())
    emp_pref = ["dry lake", "agricultural soil", "plant-associated habitat", "biofilter", "extreme high temperature habitat"]
    if all(g in groups for g in emp_pref):
        groups = emp_pref + [g for g in groups if g not in emp_pref]

    hab_counts: Dict[str, int] = {}
    hab_means: Dict[str, pd.Series] = {}
    kept_groups: List[str] = []
    for grp in groups:
        samps = meta_df.index[meta_df[group_col].astype(str) == grp].intersection(otu_aligned.columns)
        if len(samps) == 0:
            continue
        kept_groups.append(grp)
        hab_counts[grp] = len(samps)
        hab_means[grp] = otu_aligned[samps].mean(axis=1)

    if len(kept_groups) < 2:
        return [], [], kept_groups, hab_counts, {}, {}

    hmat = pd.DataFrame(hab_means, index=common_idx)
    hmat["Family"] = tax_aligned[tax_col].map(clean_family_name)
    hmat["PGPT"] = tax_aligned[pgpt_col]

    all_rel: Dict[str, pd.DataFrame] = {}
    all_bc: Dict[str, float] = {}
    for pgpt, g in hmat.groupby("PGPT"):
        fam_tab = g.groupby("Family")[kept_groups].sum()
        col_sums = fam_tab.sum(axis=0)
        if (col_sums <= 0).any():
            continue
        rel = fam_tab.div(col_sums, axis=1) * 100.0
        all_rel[str(pgpt)] = rel
        all_bc[str(pgpt)] = float(pdist((rel / 100.0).T.values, metric="braycurtis").mean())

    if selected_pgpts is not None:
        chosen = [p for p in selected_pgpts if p in all_rel]
    else:
        chosen = sorted(all_bc, key=lambda p: all_bc[p], reverse=True)[:n_pgpts]

    if not chosen:
        return [], [], kept_groups, hab_counts, {}, {}

    # Balanced selection: mean relative contribution across habitats averaged across chosen PGPTs
    fam_score = pd.Series(dtype=float)
    for p in chosen:
        rel = all_rel[p]
        per_hab_mean = rel.mean(axis=1)
        fam_score = fam_score.add(per_hab_mean, fill_value=0.0)
    fam_score = fam_score / float(len(chosen))
    top_fams = fam_score.sort_values(ascending=False).head(top_n_families).index.tolist()

    return (
        chosen,
        top_fams,
        kept_groups,
        hab_counts,
        {p: all_rel[p] for p in chosen},
        {p: all_bc[p] for p in chosen},
    )


def build_functional_turnover(
    strat_otu_df: pd.DataFrame,
    strat_tax_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    stem: str = "04_functional_turnover_by_habitat",
    selected_pgpts: Optional[Sequence[str]] = None,
    n_pgpts: int = 6,
    top_n_families: int = 7,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """Render multi-panel 100% stacked horizontal bars showing taxonomic turnover per PGPT."""
    fonts = preset_fonts(journal)
    chosen, top_fams, groups, hab_counts, rel_tables, bc_scores = compute_turnover_tables(
        strat_otu_df,
        strat_tax_df,
        meta_df,
        group_col,
        selected_pgpts=selected_pgpts,
        n_pgpts=n_pgpts,
        top_n_families=top_n_families,
    )
    if not chosen:
        return []

    ncols = min(3, len(chosen))
    nrows = int(np.ceil(len(chosen) / ncols))
    fam_colors = {fam: CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i, fam in enumerate(top_fams)}

    w_in, h_in = journal_figsize(journal, aspect=0.66 if nrows == 2 else 0.42)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w_in, h_in), sharey=True, sharex=True, facecolor=BG_WHITE)
    axes_list = np.atleast_1d(axes).ravel().tolist()
    fig.subplots_adjust(left=0.16, right=0.985, top=0.77, bottom=0.20, wspace=0.15, hspace=0.44)

    y_labels = [f"{clean_habitat_label(g)} (n={hab_counts[g]})" for g in groups]
    y_pos = np.arange(len(groups))[::-1]

    for ax, pgpt in zip(axes_list, chosen):
        rel = rel_tables[pgpt]
        left = np.zeros(len(groups))
        for fam in top_fams:
            vals = rel.loc[fam, groups].to_numpy() if fam in rel.index else np.zeros(len(groups))
            ax.barh(y_pos, vals, left=left, height=0.66, color=fam_colors[fam], edgecolor=BG_WHITE, lw=0.45, zorder=2)
            left += vals
        other = np.maximum(0.0, 100.0 - left)
        ax.barh(y_pos, other, left=left, height=0.66, color=COL_OTHER_GREY, edgecolor=BG_WHITE, lw=0.45, zorder=2)

        ax.set_xlim(0, 100)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=fonts["label_pt"] - 0.5, color=INK_PRIMARY)
        ax.set_xticks([0, 50, 100])
        ax.set_xticklabels(["0%", "50%", "100%"], fontsize=fonts["tick_pt"] - 0.4, color=INK_SECONDARY)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="x", length=2.2, color=INK_MUTED, pad=2)
        ax.tick_params(axis="y", length=0, pad=4)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(RULE_HAIRLINE)
        ax.set_title(
            f"{format_pgpt_name(pgpt)}\n(mean BC = {bc_scores[pgpt]:.2f})",
            fontsize=fonts["label_pt"] + 0.1,
            weight="bold",
            color=INK_PRIMARY,
            loc="left",
            pad=5,
        )

    for ax in axes_list[len(chosen):]:
        ax.axis("off")

    handles = [mpatches.Patch(facecolor=fam_colors[f], edgecolor="none", label=f) for f in top_fams]
    handles.append(mpatches.Patch(facecolor=COL_OTHER_GREY, edgecolor="none", label="Other families"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.015),
        ncol=min(4, max(2, len(handles))),
        frameon=False,
        fontsize=fonts["legend_pt"],
        labelcolor=INK_SECONDARY,
        handlelength=1.2,
        columnspacing=1.1,
    )

    fig.text(0.025, 0.968, "Functional taxonomic turnover of key PGPTs across habitats", fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(
        0.025, 0.916,
        "Same function, different bacteria: % of each PGPT carried by top families per habitat; BC = 0 identical taxa, 1 complete turnover.",
        fontsize=fonts["base_pt"] - 0.3,
        color=INK_SECONDARY,
        ha="left",
        va="top",
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
