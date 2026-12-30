"""
Circular phylogenetic/hierarchical tree figures (pyCirclize):
- 11_circular_taxonomic_tree_pgpt: Taxonomic hierarchy (Phylum -> Class -> Order -> Family)
  of top K families with phylum-colored clades, PLaBAse Lv2 functional repertoire rings,
  prevalence (%) bars, and optional NSTI reliability alert track.
- 12_circular_sample_tree_aitchison: Aitchison distance hierarchical clustering dendrogram
  of samples colored by group, with optional outer Shannon alpha diversity bar ring.
"""

from __future__ import annotations

import io
import math
import pathlib
import re
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Phylo
from pycirclize import Circos
from scipy.cluster.hierarchy import linkage, to_tree
from scipy.spatial.distance import pdist, squareform

from pgptracker.stage3_visualization.labels import (
    LV2_META,
    clean_family_name,
    get_lv2_category,
    load_plabase_lv3_to_lv2,
    format_unique_group_labels,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CATEGORICAL_PALETTE,
    COL_AMBER,
    COL_MAGENTA,
    COL_SLATE,
    COL_TURQUOISE,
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


def _sanitize_newick_name(raw: str) -> str:
    """Replace Newick-reserved characters so Bio.Phylo parses leaf/node labels unambiguously."""
    s = str(raw).strip()
    s = re.sub(r"[\s:;(),\[\]'\"]+", "_", s)
    return s.strip("_") or "Unknown"


def _parse_taxonomy_ranks(strat_tax_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract Phylum, Class, Order, Family columns from either explicit rank columns
    or a semicolon-delimited Taxon string (GG2/SILVA/GTDB style). Falls back to Family only.
    """
    cols_lower = {c.lower(): c for c in strat_tax_df.columns}
    n = len(strat_tax_df)
    phylum = ["Uncl_Phylum"] * n
    cls = ["Uncl_Class"] * n
    order = ["Uncl_Order"] * n
    family = ["Unclassified"] * n

    has_explicit = any(r in cols_lower for r in ("phylum", "class", "order", "family"))
    if has_explicit:
        if "phylum" in cols_lower:
            phylum = [re.sub(r"^[a-z]__", "", str(v).strip()) or "Uncl_Phylum" for v in strat_tax_df[cols_lower["phylum"]]]
        if "class" in cols_lower:
            cls = [re.sub(r"^[a-z]__", "", str(v).strip()) or "Uncl_Class" for v in strat_tax_df[cols_lower["class"]]]
        if "order" in cols_lower:
            order = [re.sub(r"^[a-z]__", "", str(v).strip()) or "Uncl_Order" for v in strat_tax_df[cols_lower["order"]]]
        if "family" in cols_lower:
            family = [clean_family_name(re.sub(r"^[a-z]__", "", str(v).strip())) for v in strat_tax_df[cols_lower["family"]]]
    else:
        tax_col = cols_lower.get("taxon", strat_tax_df.columns[0])
        for i, raw in enumerate(strat_tax_df[tax_col].astype(str)):
            if ";" in raw:
                parts = [p.strip() for p in raw.split(";")]
                p_found = c_found = o_found = f_found = None
                for part in parts:
                    m = re.match(r"^([dkpcofgs])__(.*)$", part)
                    if m:
                        rank, val = m.group(1), m.group(2).strip()
                        if rank == "p" and val:
                            p_found = val
                        elif rank == "c" and val:
                            c_found = val
                        elif rank == "o" and val:
                            o_found = val
                        elif rank == "f" and val:
                            f_found = val
                if f_found is None and len(parts) >= 5:
                    f_found = re.sub(r"^[a-z]__", "", parts[4]).strip()
                if p_found:
                    phylum[i] = p_found
                if c_found:
                    cls[i] = c_found
                if o_found:
                    order[i] = o_found
                family[i] = clean_family_name(f_found or parts[-1])
            else:
                family[i] = clean_family_name(raw)

    return pd.DataFrame(
        {"Phylum": phylum, "Class": cls, "Order": order, "Family": family},
        index=strat_tax_df.index,
    )


def _build_taxonomy_newick(rank_df: pd.DataFrame) -> Tuple[str, Dict[str, str]]:
    """
    Build a nested Newick string Phylum -> Class -> Order -> Family with unit branch lengths.
    Returns (newick_str, leaf_id_to_display_name).
    """
    tree: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
    leaf_to_display: Dict[str, str] = {}
    seen_leaves: Dict[str, int] = {}

    for _, row in rank_df.drop_duplicates(subset=["Family"]).iterrows():
        p = _sanitize_newick_name(row["Phylum"])
        c = _sanitize_newick_name(row["Class"])
        o = _sanitize_newick_name(row["Order"])
        f_disp = str(row["Family"])
        f_id = _sanitize_newick_name(f_disp)
        if f_id in seen_leaves:
            seen_leaves[f_id] += 1
            f_id = f"{f_id}_{seen_leaves[f_id]}"
        else:
            seen_leaves[f_id] = 0
        leaf_to_display[f_id] = f_disp
        tree.setdefault(p, {}).setdefault(c, {}).setdefault(o, []).append(f_id)

    p_parts: List[str] = []
    for p in sorted(tree):
        c_parts: List[str] = []
        for c in sorted(tree[p]):
            o_parts: List[str] = []
            for o in sorted(tree[p][c]):
                f_parts = [f"{f}:1.0" for f in sorted(tree[p][c][o])]
                o_parts.append(f"({','.join(f_parts)}):1.0")
            c_parts.append(f"({','.join(o_parts)}):1.0")
        p_parts.append(f"({','.join(c_parts)}):1.0")

    return f"({','.join(p_parts)});", leaf_to_display


def _load_nsti_by_family(stage1_dir: Optional[pathlib.Path]) -> Dict[str, float]:
    """
    Best-effort loader for mean NSTI per family from Stage 1 output directory.
    Returns empty dict if absent or columns are missing (never raises).
    """
    if stage1_dir is None:
        return {}
    sdir = pathlib.Path(stage1_dir)
    if not sdir.exists():
        return {}

    candidates = [
        sdir / "nsti_per_asv.tsv",
        sdir / "asv_nsti.tsv",
        sdir / "functional_inference" / "nsti_per_asv.tsv",
        sdir / "marker_predicted_and_nsti.tsv",
        sdir / "marker_predicted_and_nsti.tsv.gz",
    ]
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        return {}

    try:
        df = pd.read_csv(found, sep="\t")
        nsti_col = next((c for c in df.columns if "nsti" in c.lower()), None)
        tax_col = next((c for c in df.columns if c.lower() in ("family", "taxon", "taxonomy")), None)
        if nsti_col is None or tax_col is None:
            return {}
        fams = df[tax_col].astype(str).map(
            lambda t: clean_family_name(
                next((p[3:] for p in t.split(";") if p.strip().startswith("f__")), t.split(";")[-1])
            )
        )
        vals = pd.to_numeric(df[nsti_col], errors="coerce")
        grouped = pd.DataFrame({"Family": fams, "NSTI": vals}).dropna().groupby("Family")["NSTI"].mean()
        return {str(k): float(v) for k, v in grouped.items()}
    except Exception:
        return {}


def build_circular_taxonomic_tree_pgpt(
    strat_otu_df: pd.DataFrame,
    strat_tax_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    meta_df: Optional[pd.DataFrame] = None,
    group_col: Optional[str] = None,
    stage1_dir: Optional[pathlib.Path] = None,
    stem: str = "11_circular_taxonomic_tree_pgpt",
    top_k_families: int = 32,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    n_samples: Optional[int] = None,
    title: Optional[str] = None,
) -> List[pathlib.Path]:
    """
    Build circular taxonomic hierarchy tree (Phylum -> Class -> Order -> Family) for top K
    families with phylum-colored clades, PLaBAse Lv2 functional repertoire heatmap rings,
    outer prevalence (%) bars, and optional NSTI alert track.
    """
    if strat_otu_df is None or strat_otu_df.empty or strat_tax_df is None or strat_tax_df.empty:
        return []

    lv3_map = load_plabase_lv3_to_lv2()
    fonts = preset_fonts(journal)

    ranks = _parse_taxonomy_ranks(strat_tax_df)
    pgpt_col = "PGPT" if "PGPT" in strat_tax_df.columns else strat_tax_df.columns[-1]
    lv2_series = strat_tax_df[pgpt_col].astype(str).map(lambda p: get_lv2_category(p, lv3_map))

    # Align indices defensively
    common_idx = strat_otu_df.index.intersection(strat_tax_df.index)
    if len(common_idx) == 0:
        return []
    otu = strat_otu_df.loc[common_idx]
    ranks = ranks.loc[common_idx]
    lv2_series = lv2_series.loc[common_idx]

    # Sample-wise relative abundance to rank families by mean contribution across habitats
    sample_sums = otu.sum(axis=0).replace(0.0, np.nan)
    rel_otu = otu.div(sample_sums, axis=1).fillna(0.0)
    fam_rel = rel_otu.groupby(ranks["Family"]).sum()

    if meta_df is not None and group_col and group_col in meta_df.columns:
        hab_means = []
        for grp in meta_df[group_col].dropna().astype(str).unique():
            samp = meta_df.index[meta_df[group_col].astype(str) == grp].intersection(fam_rel.columns)
            if len(samp) > 0:
                hab_means.append(fam_rel[samp].mean(axis=1))
        if hab_means:
            fam_score = pd.concat(hab_means, axis=1).mean(axis=1)
        else:
            fam_score = fam_rel.mean(axis=1)
    else:
        fam_score = fam_rel.mean(axis=1)

    top_fams = fam_score.sort_values(ascending=False).head(top_k_families).index.tolist()
    if len(top_fams) < 2:
        return []

    sub_mask = ranks["Family"].isin(top_fams)
    sub_ranks = ranks.loc[sub_mask].copy()
    sub_otu = otu.loc[sub_mask]
    sub_lv2 = lv2_series.loc[sub_mask]

    newick_str, leaf_to_display = _build_taxonomy_newick(sub_ranks)
    display_to_leaf = {v: k for k, v in leaf_to_display.items()}
    phylo_tree = Phylo.read(io.StringIO(newick_str), "newick")

    # Determine dominant phylum per family and assign phylum colors
    fam_phylum = sub_ranks.groupby("Family")["Phylum"].agg(lambda s: s.value_counts().index[0]).to_dict()
    unique_phyla = sorted(set(fam_phylum.values()))
    has_lineage = any(p not in ("Uncl_Phylum", "", "Unknown", "Unclassified") for p in unique_phyla)
    phylum_color = {
        ph: CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)]
        for i, ph in enumerate(unique_phyla)
    }

    # Precompute functional repertoire matrix (Family x Lv2), log1p normalized per row
    lv2_pivot = (
        sub_otu.sum(axis=1)
        .groupby([sub_ranks["Family"], sub_lv2])
        .sum()
        .unstack(fill_value=0.0)
    )
    active_lv2 = [k for k in LV2_META if k in lv2_pivot.columns and k != "OTHER"]
    if not active_lv2:
        active_lv2 = [c for c in lv2_pivot.columns]
    lv2_pivot = lv2_pivot.reindex(index=top_fams, columns=active_lv2, fill_value=0.0)
    row_totals = lv2_pivot.sum(axis=1).replace(0.0, 1.0)
    lv2_rel = lv2_pivot.div(row_totals, axis=0) * 100.0

    # Family prevalence (% samples with summed abundance > 0)
    fam_raw = sub_otu.groupby(sub_ranks["Family"]).sum()
    fam_prev = (fam_raw > 0.0).mean(axis=1) * 100.0

    # Optional NSTI lookup from Stage 1
    nsti_map = _load_nsti_by_family(stage1_dir)
    has_nsti = any(f in nsti_map for f in top_fams)

    def _format_tree_leaf(raw_name: str, max_len: int = 22) -> str:
        disp = clean_family_name(leaf_to_display.get(raw_name, raw_name))
        if len(disp) <= max_len:
            return disp
        # Drop order/class prefix before hyphen when present (e.g. 'Burkholderiales-Burkholderiaceae')
        if "-" in disp:
            tail = disp.rsplit("-", 1)[-1].strip()
            if tail and len(tail) <= max_len:
                return tail
            if tail:
                disp = tail
        if len(disp) <= max_len:
            return disp
        # Graceful abbreviation for long family names without mid-token chopping where possible
        if disp.endswith("aceae") and max_len >= 10:
            return disp[: max_len - 5] + "ac."
        return disp[: max_len - 1].rstrip(" -_") + "."

    # Reserve generous radial gap between leaf labels and inner heatmap ring
    r_tree = (12.0, 38.0) if has_lineage else (12.0, 30.0)
    start_ang = 0
    end_ang = 336  # Leave clean gap at top-left for Lv2 ring and prevalence labels
    circos, tv = Circos.initialize_from_tree(
        phylo_tree,
        start=start_ang,
        end=end_ang,
        r_lim=r_tree,
        outer=True,
        align_leaf_label=True,
        ignore_branch_length=True,
        leaf_label_size=max(3.9, fonts["tick_pt"] - 2.1),
        leaf_label_rmargin=1.2,
        line_kws={"color": COL_SLATE, "lw": 0.85},
        label_formatter=_format_tree_leaf,
    )

    # Color leaves and branches by Phylum when real lineage exists
    if has_lineage:
        for ph in unique_phyla:
            ph_leaves = [display_to_leaf[f] for f, p in fam_phylum.items() if p == ph and f in display_to_leaf]
            if ph_leaves:
                col = phylum_color[ph]
                for leaf_name in ph_leaves:
                    tv.set_node_line_props(leaf_name, color=col, lw=1.25, apply_label_color=True)

    sector = circos.sectors[0]
    leaf_order = [leaf_to_display.get(lbl, lbl) for lbl in tv.leaf_labels]

    # Outer concentric heatmap rings: PLaBAse Lv2 repertoire (%)
    # Reserve vertical budget for the optional NSTI ring so all tracks stay <= 99.0.
    r_hm_in = 62.0 if not has_nsti else 64.0
    if has_nsti:
        r_hm_out = r_hm_in + min(19.0, max(10.0, 2.35 * len(active_lv2)))
    else:
        r_hm_out = r_hm_in + min(24.0, max(12.0, 3.0 * len(active_lv2)))
    hm_data = lv2_rel.reindex(index=leaf_order, columns=active_lv2, fill_value=0.0).to_numpy(dtype=float).T
    t_hm = sector.add_track((r_hm_in, r_hm_out))
    t_hm.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.4)
    vmax_hm = max(10.0, float(np.percentile(hm_data, 98))) if hm_data.size else 100.0
    t_hm.heatmap(
        np.clip(hm_data, 0.0, vmax_hm),
        vmin=0.0,
        vmax=vmax_hm,
        cmap=mcolors.LinearSegmentedColormap.from_list("repertoire", ["#F8FAFC", "#80CBC4", COL_TURQUOISE]),
        rect_kws={"ec": BG_WHITE, "lw": 0.25},
    )
    if active_lv2:
        ring_pos = np.linspace(0.5, len(active_lv2) - 0.5, len(active_lv2))[::-1]
        ring_labels = [LV2_META.get(k, LV2_META["OTHER"])["arc_short"] for k in active_lv2]
        t_hm.yticks(
            ring_pos.tolist(),
            labels=ring_labels,
            vmin=0.0,
            vmax=float(len(active_lv2)),
            side="left",
            tick_length=0.5,
            label_size=max(3.5, fonts["tick_pt"] - 3.2),
            label_margin=0.8,
            line_kws={"color": INK_MUTED, "lw": 0.35},
            text_kws={"color": INK_SECONDARY},
        )

    # Outer prevalence (%) slim bar track
    r_prev = (r_hm_out + 1.8, r_hm_out + 8.5)
    t_prev = sector.add_track(r_prev)
    t_prev.axis(fc="#F8FAFC", ec=RULE_HAIRLINE, lw=0.4)
    xs = np.arange(len(leaf_order)) + 0.5
    prev_vals = np.array([float(fam_prev.get(f, 0.0)) for f in leaf_order], dtype=float)
    t_prev.bar(xs, prev_vals, width=0.62, vmin=0.0, vmax=100.0, fc=COL_SLATE, ec="none", alpha=0.82)
    t_prev.yticks(
        [0.0, 100.0],
        labels=["0", "100%"],
        vmin=0.0, vmax=100.0, side="left", tick_length=0.4,
        label_size=max(3.6, fonts["tick_pt"] - 2.9), label_margin=0.6,
        line_kws={"color": INK_MUTED, "lw": 0.35}, text_kws={"color": INK_SECONDARY},
    )

    # Optional NSTI alert track
    if has_nsti:
        r_nsti = (r_prev[1] + 1.2, r_prev[1] + 5.2)
        t_nsti = sector.add_track(r_nsti)
        t_nsti.axis(fc=BG_WHITE, ec=RULE_HAIRLINE, lw=0.35)
        nsti_vals = np.array([float(nsti_map.get(f, np.nan)) for f in leaf_order], dtype=float)
        nsti_vmax = max(0.5, float(np.nanmax(nsti_vals)) if np.isfinite(nsti_vals).any() else 2.0)
        bar_cols = [
            COL_MAGENTA if (np.isfinite(v) and v > 0.5) else (COL_AMBER if (np.isfinite(v) and v > 0.15) else COL_TURQUOISE)
            for v in nsti_vals
        ]
        for xi, val, bc in zip(xs, nsti_vals, bar_cols):
            if np.isfinite(val):
                t_nsti.bar([float(xi)], [float(val)], width=0.58, vmin=0.0, vmax=nsti_vmax, fc=bc, ec="none", alpha=0.88)

    w_in, h_in = journal_figsize(journal, aspect=1.18)
    fig = circos.plotfig(figsize=(w_in, h_in))
    fig.set_layout_engine(None)
    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.03, right=0.86)
    fig.axes[0].set_ylim(0, 128)

    # Colorbar for functional repertoire heatmap
    cax = fig.add_axes([0.89, 0.34, 0.018, 0.30])
    sm = plt.cm.ScalarMappable(
        cmap=mcolors.LinearSegmentedColormap.from_list("repertoire", ["#F8FAFC", "#80CBC4", COL_TURQUOISE]),
        norm=mcolors.Normalize(vmin=0.0, vmax=vmax_hm),
    )
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=max(5.2, fonts["tick_pt"] - 0.9), color=INK_MUTED, labelcolor=INK_SECONDARY)
    cb.outline.set_edgecolor(RULE_HAIRLINE)
    cb.set_label("PLaBAse Lv2\nshare (%)", fontsize=max(5.6, fonts["tick_pt"] - 0.5), color=INK_PRIMARY)

    ns_txt = f" (n = {n_samples})" if n_samples is not None else ""
    if title is None:
        if has_lineage:
            title = f"Taxonomic tree and PLaBAse Lv2 repertoire (top {len(leaf_order)} families)"
        else:
            title = f"Family functional repertoire (top {len(leaf_order)} families)"
    if has_lineage:
        subtitle_raw = (
            f"Phylum -> Class -> Order -> Family{ns_txt}; rings show Lv2 functional share (%) and prevalence (%)"
            + ("; outermost ring: mean NSTI" if has_nsti else "")
        )
    else:
        subtitle_raw = (
            f"Alphabetical order; upstream tax_table lacks Phylum/Class/Order ranks{ns_txt}"
            + ("; outermost ring: mean NSTI" if has_nsti else "")
        )
    subtitle = textwrap.fill(subtitle_raw, width=84)
    fig.text(0.03, 0.980, title, fontsize=fonts["title_pt"] - (0.6 if len(title) > 52 else 0.0), weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.942, subtitle, fontsize=max(6.0, fonts["base_pt"] - 0.7), color=INK_SECONDARY, ha="left", va="top", linespacing=1.2)

    if has_lineage:
        legend_handles = [
            mpatches.Patch(facecolor=phylum_color[ph], label=ph.replace("_", " "))
            for ph in unique_phyla[:7]
        ]
        legend_handles.append(
            mpatches.Patch(facecolor=COL_SLATE, alpha=0.82, label="Outer bars: prevalence (0–100%)")
        )
        legend_title = "Branch colors (Phylum) & tracks"
    else:
        legend_handles = [
            mpatches.Patch(facecolor=COL_SLATE, alpha=0.82, label="Outer gray bars: family prevalence (0–100% of samples)"),
            mpatches.Patch(facecolor=COL_TURQUOISE, alpha=0.82, label="Heatmap rings: PLaBAse Lv2 share (%)"),
        ]
        legend_title = None

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.46, 0.016),
        ncol=min(4, max(2, len(legend_handles))),
        frameon=False,
        fontsize=max(5.4, fonts["legend_pt"] - 0.6),
        title=legend_title,
        title_fontsize=max(5.6, fonts["legend_pt"] - 0.4),
        labelcolor=INK_SECONDARY,
        columnspacing=1.1,
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def _scipy_node_to_newick(node, leaf_names: Sequence[str], parent_dist: float) -> str:
    branch_len = max(0.0, float(parent_dist - node.dist))
    if node.is_leaf():
        return f"{leaf_names[node.id]}:{branch_len:.6f}"
    left = _scipy_node_to_newick(node.get_left(), leaf_names, node.dist)
    right = _scipy_node_to_newick(node.get_right(), leaf_names, node.dist)
    return f"({left},{right}):{branch_len:.6f}"


def compute_aitchison_ward_newick(
    clr_df: pd.DataFrame,
    method: str = "ward",
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Compute pairwise Aitchison distance matrix (Euclidean distance across CLR-transformed
    samples), hierarchical linkage matrix, and Newick tree string with non-negative branches.
    Returns (dist_matrix, linkage_matrix, newick_str).
    """
    if clr_df is None or clr_df.shape[1] < 2:
        raise ValueError("clr_df must contain at least 2 samples to compute Aitchison clustering.")

    # Samples x Features
    X = clr_df.to_numpy(dtype=float).T
    if not np.isfinite(X).all():
        col_means = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        inds = np.where(~np.isfinite(X))
        X[inds] = np.take(col_means, inds[1])

    condensed = pdist(X, metric="euclidean")
    dist_mat = squareform(condensed)
    np.fill_diagonal(dist_mat, 0.0)

    Z = linkage(condensed, method=method)
    root = to_tree(Z, rd=False)
    safe_names = [_sanitize_newick_name(c) for c in clr_df.columns]
    # Guarantee unique leaf identifiers
    seen: Dict[str, int] = {}
    unique_names: List[str] = []
    for nm in safe_names:
        if nm in seen:
            seen[nm] += 1
            unique_names.append(f"{nm}_{seen[nm]}")
        else:
            seen[nm] = 0
            unique_names.append(nm)

    newick = _scipy_node_to_newick(root, unique_names, root.dist) + ";"
    return dist_mat, Z, newick


def _extract_shannon_map(alpha_df: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Support both wide (Sample index/col + shannon col) and long (Sample/Metric/Value) alpha tables."""
    if alpha_df is None or alpha_df.empty:
        return {}
    cols_low = {c.lower(): c for c in alpha_df.columns}
    sample_col = cols_low.get("sample") or cols_low.get("#sampleid") or cols_low.get("sample_id")

    if "metric" in cols_low and "value" in cols_low and sample_col is not None:
        m_col, v_col = cols_low["metric"], cols_low["value"]
        sub = alpha_df[alpha_df[m_col].astype(str).str.lower() == "shannon"]
        return dict(zip(sub[sample_col].astype(str), pd.to_numeric(sub[v_col], errors="coerce").fillna(0.0)))

    shan_col = next((c for c in alpha_df.columns if "shannon" in c.lower()), None)
    if shan_col is None:
        return {}
    if sample_col is not None:
        return dict(zip(alpha_df[sample_col].astype(str), pd.to_numeric(alpha_df[shan_col], errors="coerce").fillna(0.0)))
    return dict(zip(alpha_df.index.astype(str), pd.to_numeric(alpha_df[shan_col], errors="coerce").fillna(0.0)))


def _format_sample_label(raw: str, n_samples: int, max_len: int = 12) -> str:
    """Truncate long sample IDs or hide them when n_samples > 40 to prevent bar overlap."""
    if n_samples > 40:
        return ""
    s = str(raw).strip()
    if len(s) <= max_len:
        return s
    # Keep concise trailing unique identifier (e.g., last 10 chars with leading ellipsis-free marker)
    return s[-max_len:]


def build_circular_sample_tree_aitchison(
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    alpha_df: Optional[pd.DataFrame] = None,
    method: str = "ward",
    stem: str = "12_circular_sample_tree_aitchison",
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    title: Optional[str] = None,
) -> List[pathlib.Path]:
    """
    Build circular Aitchison distance sample dendrogram colored by habitat/group,
    with optional outer bar ring of Shannon alpha diversity aligned to tv.leaf_labels.
    """
    if clr_df is None or clr_df.shape[1] < 2:
        return []
    if meta_df is None or group_col not in meta_df.columns:
        return []

    common_samples = [c for c in clr_df.columns if c in meta_df.index]
    if len(common_samples) < 2:
        return []
    clr_sub = clr_df[common_samples]
    fonts = preset_fonts(journal)

    _, _, newick_str = compute_aitchison_ward_newick(clr_sub, method=method)
    phylo_tree = Phylo.read(io.StringIO(newick_str), "newick")

    # Map sanitized leaf ID back to original sample ID
    orig_by_sanitized: Dict[str, str] = {}
    seen: Dict[str, int] = {}
    for orig in common_samples:
        nm = _sanitize_newick_name(orig)
        if nm in seen:
            seen[nm] += 1
            key = f"{nm}_{seen[nm]}"
        else:
            seen[nm] = 0
            key = nm
        orig_by_sanitized[key] = str(orig)

    groups = sorted(meta_df.loc[common_samples, group_col].dropna().astype(str).unique().tolist())
    emp_pref = [
        "dry lake",
        "agricultural soil",
        "plant-associated habitat",
        "biofilter",
        "extreme high temperature habitat",
    ]
    if all(g in groups for g in emp_pref):
        groups = emp_pref + [g for g in groups if g not in emp_pref]
    g_styles = assign_group_style(groups)

    shannon_map = _extract_shannon_map(alpha_df)
    has_alpha = any(orig_by_sanitized.get(s, s) in shannon_map for s in orig_by_sanitized)

    n_samp = len(common_samples)
    hide_ids = n_samp > 40
    leaf_pt = 5.4 if n_samp <= 40 else 3.6
    r_tree_max = 60.0 if hide_ids else 48.0

    circos, tv = Circos.initialize_from_tree(
        phylo_tree,
        start=0,
        end=346,
        r_lim=(12.0, r_tree_max),
        outer=True,
        align_leaf_label=True,
        ignore_branch_length=False,
        leaf_label_size=leaf_pt,
        leaf_label_rmargin=1.2,
        line_kws={"color": COL_SLATE, "lw": 0.85},
        label_formatter=lambda s: _format_sample_label(orig_by_sanitized.get(s, s), n_samp),
    )

    for leaf_id in tv.leaf_labels:
        orig_id = orig_by_sanitized.get(leaf_id, leaf_id)
        if orig_id in meta_df.index:
            grp = str(meta_df.loc[orig_id, group_col])
            if grp in g_styles:
                tv.set_node_line_props(leaf_id, color=g_styles[grp]["color"], lw=1.2, apply_label_color=True)

    shannon_range_note = ""
    if has_alpha:
        sector = circos.sectors[0]
        r_alpha = (65.0, 88.5) if hide_ids else (72.0, 89.5)
        t_alpha = sector.add_track(r_alpha)
        t_alpha.axis(fc="#F8FAFC", ec=RULE_HAIRLINE, lw=0.4)
        xs = np.arange(len(tv.leaf_labels)) + 0.5
        vals = np.array(
            [float(shannon_map.get(orig_by_sanitized.get(lid, lid), 0.0)) for lid in tv.leaf_labels],
            dtype=float,
        )
        cols = [
            g_styles.get(str(meta_df.loc[orig_by_sanitized.get(lid, lid), group_col]), {"color": COL_SLATE})["color"]
            if orig_by_sanitized.get(lid, lid) in meta_df.index
            else COL_SLATE
            for lid in tv.leaf_labels
        ]
        vmax = max(1.0, float(math.ceil(np.nanmax(vals) * 2.0) / 2.0)) if vals.size else 4.0
        vmin_obs = float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0
        vmax_obs = float(np.nanmax(vals)) if np.isfinite(vals).any() else 0.0
        shannon_range_note = f" (range {vmin_obs:.2f}–{vmax_obs:.2f})"
        for xi, v, c in zip(xs, vals, cols):
            t_alpha.bar([float(xi)], [float(v)], width=0.68, vmin=0.0, vmax=vmax, fc=c, ec="none", alpha=0.84)
        t_alpha.yticks(
            [0.0, vmax], labels=["0", f"{vmax:.1f}"],
            vmin=0.0, vmax=vmax, side="left", tick_length=0.5,
            label_size=max(4.0, fonts["tick_pt"] - 2.5), label_margin=0.6,
            line_kws={"color": INK_MUTED, "lw": 0.4}, text_kws={"color": INK_SECONDARY},
        )

    if title is None:
        title = f"Aitchison sample clustering dendrogram ({method.title()} linkage)"
    id_note = "; sample IDs omitted (n > 40)" if hide_ids else ""
    subtitle_raw = (
        f"Euclidean distance on CLR PGPT profiles (n = {n_samp} samples){id_note}"
        + (f"; outer bars show Shannon diversity{shannon_range_note}" if has_alpha else "")
    )
    subtitle = textwrap.fill(subtitle_raw, width=84)
    n_sub_lines = subtitle.count("\n") + 1

    leg_label_map = format_unique_group_labels(groups, max_chars=24)
    leg_labels = [leg_label_map[g] for g in groups]
    leg_fs = max(5.5, fonts["legend_pt"] - 0.5)
    leg_ncols = compute_legend_ncols(
        leg_labels,
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 14.0,
        font_pt=leg_fs,
        min_cols=2,
        max_cols=5,
    )
    n_leg_rows = math.ceil(len(leg_labels) / leg_ncols) if leg_labels else 1

    aspect = 1.16 + 0.03 * max(0, n_leg_rows - 1) + 0.02 * max(0, n_sub_lines - 1)
    w_in, h_in = journal_figsize(journal, aspect=aspect)
    fig = circos.plotfig(figsize=(w_in, h_in))
    fig.set_layout_engine(None)
    top_margin = max(0.75, 0.81 - 0.025 * max(0, n_sub_lines - 1))
    bottom_margin = 0.14 + 0.032 * max(0, n_leg_rows - 1)
    fig.subplots_adjust(top=top_margin, bottom=bottom_margin, left=0.04, right=0.96)
    fig.axes[0].set_ylim(0, 128)

    fig.text(0.03, 0.980, title, fontsize=fonts["title_pt"] - (0.6 if len(title) > 52 else 0.0), weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.942, subtitle, fontsize=max(6.0, fonts["base_pt"] - 0.7), color=INK_SECONDARY, ha="left", va="top", linespacing=1.2)

    handles = [
        mpatches.Patch(facecolor=g_styles[g]["color"], label=lbl)
        for g, lbl in zip(groups, leg_labels)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=leg_ncols,
        frameon=False,
        fontsize=leg_fs,
        labelcolor=INK_SECONDARY,
        columnspacing=1.1,
    )

    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
