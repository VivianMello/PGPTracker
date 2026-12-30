"""
Functional redundancy analysis and visualization (13_functional_redundancy):
- Computes Shannon diversity (log2) and effective number of families (2^H) contributing
  to each PGPT trait, plus dominant-family share and mean abundance.
- Exports stage3_functional_redundancy.tsv and plots a quadrant scatter separating
  generalist (resilient) from specialist (vulnerable) PGPT functions.
"""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text

from pgptracker.stage3_visualization.labels import (
    LV2_META,
    clean_family_name,
    format_group_col_label,
    format_pgpt_name,
    get_lv2_category,
    load_plabase_lv3_to_lv2,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    COL_AMBER,
    COL_TURQUOISE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    RULE_HAIRLINE,
    journal_figsize,
    preset_fonts,
    save_figure,
)


def compute_functional_redundancy(
    strat_otu_df: pd.DataFrame,
    strat_tax_df: pd.DataFrame,
    *,
    lv3_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Compute per-PGPT family-level functional redundancy metrics:
    Shannon_H (log2), Effective_Families (2^H), Dominant_Family,
    Dominant_Family_Share, N_Families, Mean_Abundance, and Lv2.

    Edge cases:
    - Single contributing family yields Shannon_H == 0.0 and Effective_Families == 1.0.
    - Uniform k contributing families yield Shannon_H == log2(k) and Effective_Families == k.
    """
    cols = [
        "PGPT",
        "Display_Name",
        "Lv2",
        "Shannon_H",
        "Effective_Families",
        "Dominant_Family",
        "Dominant_Family_Share",
        "N_Families",
        "Mean_Abundance",
        "Total_Abundance",
    ]
    if strat_otu_df is None or strat_otu_df.empty or strat_tax_df is None or strat_tax_df.empty:
        return pd.DataFrame(columns=cols)

    table = lv3_map if lv3_map is not None else load_plabase_lv3_to_lv2()
    common_idx = strat_otu_df.index.intersection(strat_tax_df.index)
    if len(common_idx) == 0:
        return pd.DataFrame(columns=cols)

    otu = strat_otu_df.loc[common_idx]
    tax = strat_tax_df.loc[common_idx]

    tax_col = "Taxon" if "Taxon" in tax.columns else tax.columns[0]
    pgpt_col = "PGPT" if "PGPT" in tax.columns else tax.columns[-1]

    row_totals = otu.sum(axis=1).to_numpy(dtype=float)
    row_totals = np.where(np.isfinite(row_totals) & (row_totals > 0.0), row_totals, 0.0)
    n_samples = max(1, int(otu.shape[1]))

    df = pd.DataFrame({
        "Family": tax[tax_col].astype(str).map(clean_family_name).to_numpy(),
        "PGPT": tax[pgpt_col].astype(str).to_numpy(),
        "Total": row_totals,
    })
    grouped = df.groupby(["PGPT", "Family"], as_index=False)["Total"].sum()

    records: List[Dict[str, object]] = []
    for pgpt, sub in grouped.groupby("PGPT"):
        pos = sub[sub["Total"] > 0.0]
        if pos.empty:
            continue
        vals = pos["Total"].to_numpy(dtype=float)
        total = float(vals.sum())
        probs = vals / total
        # Shannon entropy base 2: exact 0.0 for single family
        if probs.size == 1:
            shannon_h = 0.0
        else:
            shannon_h = float(-np.sum(probs * np.log2(probs)))
            if abs(shannon_h) < 1e-15:
                shannon_h = 0.0
        eff_fam = float(2.0 ** shannon_h)
        dom_idx = int(np.argmax(probs))
        dom_fam = str(pos.iloc[dom_idx]["Family"])
        dom_share = float(probs[dom_idx])

        records.append({
            "PGPT": str(pgpt),
            "Display_Name": format_pgpt_name(str(pgpt)),
            "Lv2": get_lv2_category(str(pgpt), table),
            "Shannon_H": shannon_h,
            "Effective_Families": eff_fam,
            "Dominant_Family": dom_fam,
            "Dominant_Family_Share": dom_share,
            "N_Families": int(pos.shape[0]),
            "Mean_Abundance": total / n_samples,
            "Total_Abundance": total,
        })

    if not records:
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(records).sort_values("Effective_Families", ascending=False).reset_index(drop=True)
    return out


def build_functional_redundancy(
    strat_otu_df: pd.DataFrame,
    strat_tax_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    da_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    stem: str = "13_functional_redundancy",
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    n_labels: int = 12,
    title: Optional[str] = None,
) -> tuple[pd.DataFrame, List[pathlib.Path]]:
    """
    Compute functional redundancy, export stage3_functional_redundancy.tsv, and render
    a quadrant scatter plot (Effective Families vs epsilon_sq or log10 Mean Abundance).
    Returns (redundancy_df, written_paths).
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    red_df = compute_functional_redundancy(strat_otu_df, strat_tax_df)
    if red_df.empty:
        return red_df, []

    tsv_path = out_dir / "stage3_functional_redundancy.tsv"
    red_df.to_csv(tsv_path, sep="\t", index=False)

    fonts = preset_fonts(journal)
    plot_df = red_df.copy()

    use_eff = False
    if da_df is not None and not da_df.empty and "Feature" in da_df.columns:
        if "epsilon_sq" in da_df.columns:
            eff_map = dict(zip(da_df["Feature"].astype(str), pd.to_numeric(da_df["epsilon_sq"], errors="coerce")))
            plot_df["x_val"] = plot_df["PGPT"].map(eff_map)
            if plot_df["x_val"].notna().sum() >= 3:
                plot_df = plot_df.dropna(subset=["x_val"]).copy()
                x_label = "Effect size (Kruskal-Wallis epsilon²)"
                x_med = float(plot_df["x_val"].median())
                use_eff = True
        elif "cliffs_delta" in da_df.columns:
            eff_map = dict(zip(da_df["Feature"].astype(str), pd.to_numeric(da_df["cliffs_delta"], errors="coerce").abs()))
            plot_df["x_val"] = plot_df["PGPT"].map(eff_map)
            if plot_df["x_val"].notna().sum() >= 3:
                plot_df = plot_df.dropna(subset=["x_val"]).copy()
                x_label = "Effect size (|Cliff's delta|)"
                x_med = float(plot_df["x_val"].median())
                use_eff = True

    if not use_eff:
        plot_df["x_val"] = np.log10(np.clip(plot_df["Mean_Abundance"].to_numpy(dtype=float), 1e-6, None))
        x_label = "log10(mean stratified abundance)"
        x_med = float(plot_df["x_val"].median())

    y_col = "Effective_Families"
    y_med = float(plot_df[y_col].median())

    w_in, h_in = journal_figsize(journal, aspect=0.70)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
    ax.set_facecolor(BG_WHITE)

    # Quadrant guide lines
    vline = ax.axvline(x_med, color=INK_MUTED, lw=1.0, ls="--", alpha=0.75, zorder=1)
    hline = ax.axhline(y_med, color=INK_MUTED, lw=1.0, ls="--", alpha=0.75, zorder=1)

    def _bubble_size(dom_share_arr: np.ndarray) -> np.ndarray:
        return 22.0 + 210.0 * (1.0 - np.clip(dom_share_arr, 0.0, 1.0))

    for lv2 in sorted(plot_df["Lv2"].unique()):
        sub = plot_df[plot_df["Lv2"] == lv2]
        meta = LV2_META.get(lv2, LV2_META["OTHER"])
        ax.scatter(
            sub["x_val"],
            sub[y_col],
            s=_bubble_size(sub["Dominant_Family_Share"].to_numpy(dtype=float)),
            c=meta["color"],
            alpha=0.84,
            edgecolors=BG_WHITE,
            lw=0.55,
            label=meta["label"],
            zorder=3,
        )

    # Reserve margins on all sides so quadrant labels clear scatter points and adjust_text.
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = max(1e-6, xlim[1] - xlim[0])
    y_min_data = float(plot_df[y_col].min())
    y_max_data = float(plot_df[y_col].max())
    y_data_span = max(1e-6, y_max_data - y_min_data)
    ax.set_xlim(xlim[0] - 0.05 * x_span, xlim[1] + 0.06 * x_span)
    y_lo = min(ylim[0], y_min_data - 0.24 * y_data_span)
    y_hi = max(ylim[1], y_max_data + 0.28 * y_data_span)
    ax.set_ylim(y_lo, y_hi)
    y_ticks = [t for t in ax.get_yticks() if t >= 0.0 and y_lo <= t <= y_hi]
    if y_ticks:
        ax.set_yticks(y_ticks)
    ax.set_ylim(y_lo, y_hi)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # Draw quadrant annotations BEFORE adjust_text so trait labels avoid colliding with them.
    grp_label = format_group_col_label(group_col, default="Group")
    q_fs = max(5.2, fonts["tick_pt"] - 1.3)
    if use_eff:
        q_tl = f"Widespread generalists\n(low {grp_label.lower()} divergence)"
        q_tr = "Differentiated generalists"
        q_br = f"{grp_label}-driven specialists\n(low redundancy)"
    else:
        q_tl = "Low-abundance generalists"
        q_tr = "High-abundance generalists"
        q_br = "High-abundance specialists"

    quad_texts = [
        ax.text(
            xlim[0] + 0.02 * (xlim[1] - xlim[0]),
            ylim[1] - 0.02 * (ylim[1] - ylim[0]),
            q_tl,
            fontsize=q_fs, color=COL_TURQUOISE, va="top", ha="left", weight="medium",
            bbox={"boxstyle": "round,pad=0.12", "fc": BG_WHITE, "ec": "none", "alpha": 0.90},
            zorder=6,
        ),
        ax.text(
            xlim[1] - 0.02 * (xlim[1] - xlim[0]),
            ylim[1] - 0.02 * (ylim[1] - ylim[0]),
            q_tr,
            fontsize=q_fs, color=COL_TURQUOISE, va="top", ha="right", weight="medium",
            bbox={"boxstyle": "round,pad=0.12", "fc": BG_WHITE, "ec": "none", "alpha": 0.90},
            zorder=6,
        ),
        ax.text(
            xlim[1] - 0.02 * (xlim[1] - xlim[0]),
            ylim[0] + 0.02 * (ylim[1] - ylim[0]),
            q_br,
            fontsize=q_fs, color=COL_AMBER, va="bottom", ha="right", weight="medium",
            bbox={"boxstyle": "round,pad=0.12", "fc": BG_WHITE, "ec": "none", "alpha": 0.90},
            zorder=6,
        ),
    ]

    # Pick notable generalists, specialists, and top extreme x_val hits (largest effect/abundance)
    half = max(2, n_labels // 2)
    top_gen = plot_df.nlargest(half, y_col)
    top_spec = plot_df.nsmallest(half, y_col)
    top_eff = plot_df.nlargest(3, "x_val")
    to_label = pd.concat([top_gen, top_spec, top_eff]).drop_duplicates(subset=["PGPT"])

    texts = []
    for row in to_label.itertuples():
        texts.append(
            ax.text(
                row.x_val,
                getattr(row, y_col),
                row.Display_Name,
                fontsize=max(5.4, fonts["tick_pt"] - 1.0),
                color=INK_PRIMARY,
                bbox={"boxstyle": "round,pad=0.10", "fc": BG_WHITE, "ec": "none", "alpha": 0.85},
                zorder=5,
            )
        )
    if texts:
        try:
            adjust_text(
                texts,
                x=plot_df["x_val"].to_numpy(dtype=float),
                y=plot_df[y_col].to_numpy(dtype=float),
                objects=[vline, hline, *quad_texts],
                ax=ax,
                arrowprops={"arrowstyle": "-", "color": INK_MUTED, "lw": 0.45, "alpha": 0.75},
                expand=(1.35, 1.50),
                force_text=(0.75, 0.95),
                force_static=(1.10, 1.50),
                ensure_inside_axes=True,
                iter_lim=250,
            )
        except Exception:
            pass
        # Deterministic post-pass: nudge any trait label still touching a corner quadrant box toward center
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        q_bboxes = [(idx_q, qt.get_window_extent(renderer=renderer).expanded(1.04, 1.15)) for idx_q, qt in enumerate(quad_texts)]
        inv = ax.transData.inverted()
        for t in texts:
            tb = t.get_window_extent(renderer=renderer)
            for idx_q, qb in q_bboxes:
                if tb.overlaps(qb):
                    target_y_px = (qb.y0 - tb.height - 6.0) if idx_q in (0, 1) else (qb.y1 + 6.0)
                    _, new_y = inv.transform((tb.x0, target_y_px))
                    t.set_position((t.get_position()[0], float(new_y)))
                    tb = t.get_window_extent(renderer=renderer)

    ax.set_xlabel(x_label, fontsize=fonts["label_pt"], color=INK_PRIMARY)
    ax.set_ylabel("Effective contributing families ($2^H$)", fontsize=fonts["label_pt"], color=INK_PRIMARY)
    ax.tick_params(labelsize=fonts["tick_pt"], colors=INK_SECONDARY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE_HAIRLINE)
    ax.spines["bottom"].set_color(RULE_HAIRLINE)

    if title is None:
        title = "Functional redundancy of PGPT traits across bacterial families"
    subtitle = f"{len(plot_df)} PGPT traits; bubble size inversely tracks dominant-family share (dashed lines: medians)"
    fig.text(0.03, 0.98, title, fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.925, subtitle, fontsize=max(6.4, fonts["base_pt"] - 0.6), color=INK_SECONDARY, ha="left", va="top")

    cat_legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=min(4, max(2, plot_df["Lv2"].nunique())),
        frameon=False,
        fontsize=max(5.5, fonts["legend_pt"] - 0.7),
        labelcolor=INK_SECONDARY,
    )
    ax.add_artist(cat_legend)

    size_handles = [
        ax.scatter([], [], s=float(_bubble_size(np.array([share]))[0]),
                   color=INK_MUTED, alpha=0.65, edgecolors=BG_WHITE, lw=0.5,
                   label=f"{int(round(share * 100))}% dom.")
        for share in (0.20, 0.50, 0.80)
    ]
    ax.legend(
        handles=size_handles,
        title="Bubble size: dominant-family share",
        title_fontsize=max(5.2, fonts["legend_pt"] - 0.9),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=3,
        frameon=False,
        fontsize=max(5.2, fonts["legend_pt"] - 0.9),
        labelcolor=INK_SECONDARY,
        handletextpad=0.35,
        columnspacing=1.2,
    )
    fig.subplots_adjust(top=0.84, bottom=0.30, left=0.10, right=0.97)

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return red_df, written
