"""
Orchestrator reading Stage 2 TSV/TXT outputs and generating Stage 3 figures,
optional CVD QA sheets, and standalone offline HTML report.
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

from pgptracker.stage3_visualization.circular import (
    build_chord_family_pgpt,
    build_circular_pgpt,
)
from pgptracker.stage3_visualization.circular_advanced import (
    build_circular_multitrack_heatmap,
    build_circular_synergy_network,
)
from pgptracker.stage3_visualization.cvd_qa import generate_cvd_qa_sheet
from pgptracker.stage3_visualization.gradients import build_environmental_gradients
from pgptracker.stage3_visualization.heatmap import build_heatmap_clr_centered
from pgptracker.stage3_visualization.labels import sanitize_group_slug
from pgptracker.stage3_visualization.ordination import build_pca_biplot
from pgptracker.stage3_visualization.redundancy import (
    build_functional_redundancy,
    compute_functional_redundancy,
)
from pgptracker.stage3_visualization.report_html import generate_stage3_html_report
from pgptracker.stage3_visualization.stats_plots import (
    plot_alpha_diversity,
    plot_ml_lollipop,
    plot_volcano,
)
from pgptracker.stage3_visualization.tokens import (
    configure_typography,
    parse_permanova_txt,
)
from pgptracker.stage3_visualization.trees import (
    build_circular_sample_tree_aitchison,
    build_circular_taxonomic_tree_pgpt,
)
from pgptracker.stage3_visualization.turnover import build_functional_turnover


@dataclass
class Stage3Result:
    out_dir: pathlib.Path
    written_files: List[pathlib.Path] = field(default_factory=list)
    cvd_qa_files: List[pathlib.Path] = field(default_factory=list)
    html_report: Optional[pathlib.Path] = None
    font_family: str = ""
    font_path: str = ""


def _read_tsv_preserve_ids(
    path: pathlib.Path,
    *,
    index_col: Optional[int] = None,
    id_cols: Sequence[str] = ("Sample", "#SampleID", "Feature", "FeatureID", "OTU/ASV_ID"),
    na_values: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Read a TSV while keeping sample/feature ID columns and headers as strings."""
    kwargs: dict = {"sep": "\t", "low_memory": False}
    if na_values is not None:
        kwargs["na_values"] = list(na_values)
    header_cols = list(pd.read_csv(path, sep="\t", nrows=0).columns)
    dtype_map: dict = {c: str for c in header_cols if c in id_cols}
    if index_col is not None and 0 <= index_col < len(header_cols):
        dtype_map[header_cols[index_col]] = str
    if dtype_map:
        kwargs["dtype"] = dtype_map
    df = pd.read_csv(path, **kwargs)
    df.columns = [str(c) for c in df.columns]
    if index_col is not None and 0 <= index_col < len(df.columns):
        idx_name = df.columns[index_col]
        df[idx_name] = df[idx_name].astype(str)
        df = df.set_index(idx_name)
    return df


def _load_clr_table(stage2_dir: pathlib.Path) -> Optional[pd.DataFrame]:
    """Load CLR table oriented as features x samples from Stage 2 exports or normalization dir."""
    phylo_clr = stage2_dir / "exports" / "r_phyloseq" / "clr_table.tsv"
    if phylo_clr.exists():
        return _read_tsv_preserve_ids(phylo_clr, index_col=0)
    nd_clr = stage2_dir / "normalization" / "clr_wide_N_D_data.tsv"
    if nd_clr.exists():
        df = _read_tsv_preserve_ids(nd_clr)
        id_col = "Sample" if "Sample" in df.columns else df.columns[0]
        df[id_col] = df[id_col].astype(str)
        out = df.set_index(id_col).T
        out.columns = [str(c) for c in out.columns]
        return out
    norm_dir = stage2_dir / "normalization"
    if norm_dir.exists():
        cands = sorted(norm_dir.glob("clr_wide_N_D*.tsv"))
        if cands:
            df = _read_tsv_preserve_ids(cands[0])
            id_col = "Sample" if "Sample" in df.columns else df.columns[0]
            df[id_col] = df[id_col].astype(str)
            out = df.set_index(id_col).T
            out.columns = [str(c) for c in out.columns]
            return out
    dn_clr = stage2_dir / "normalization" / "clr_wide_D_N_split_data.tsv"
    if dn_clr.exists():
        df = _read_tsv_preserve_ids(dn_clr)
        level_cols = [c for c in df.columns if c.startswith("Feature_Level_")]
        if level_cols:
            feat_idx = df[level_cols].fillna("Unclassified").astype(str).agg("|".join, axis=1)
            df = df.drop(columns=level_cols)
            df.index = feat_idx
            return df
        id_col = df.columns[0]
        return df.set_index(id_col)
    return None


def _load_stratified_from_raw_wide(
    stratified_dir: pathlib.Path,
) -> tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Fallback loader for stratified Stage 2 runs executed without --export-r."""
    raw_nd = stratified_dir / "normalization" / "raw_wide_N_D_data.tsv"
    if not raw_nd.exists():
        return None, None
    df = _read_tsv_preserve_ids(raw_nd)
    id_col = "Sample" if "Sample" in df.columns else df.columns[0]
    df[id_col] = df[id_col].astype(str)
    otu = df.set_index(id_col).T
    otu.columns = [str(c) for c in otu.columns]
    taxons: List[str] = []
    pgpts: List[str] = []
    for feat in otu.index.astype(str):
        if "|" in feat:
            t_part, p_part = feat.rsplit("|", 1)
        else:
            t_part, p_part = "Unassigned", feat
        taxons.append(t_part)
        pgpts.append(p_part)
    tax = pd.DataFrame({"Taxon": taxons, "PGPT": pgpts}, index=otu.index)
    return otu, tax


def _load_metadata(stage2_dir: pathlib.Path, metadata_path: Optional[pathlib.Path]) -> Optional[pd.DataFrame]:
    path = metadata_path
    if path is None:
        cand = stage2_dir / "exports" / "r_phyloseq" / "sample_data.tsv"
        path = cand if cand.exists() else None
    if path is None or not path.exists():
        return None
    df = _read_tsv_preserve_ids(path, na_values=["NA", "nan", "NaN", "null", ""])
    if "Sample" in df.columns:
        id_col = "Sample"
    elif "#SampleID" in df.columns:
        id_col = "#SampleID"
    else:
        id_col = df.columns[0]
    df[id_col] = df[id_col].astype(str)
    df = df.set_index(id_col)
    if df.index.has_duplicates:
        dup_ids = sorted(set(df.index[df.index.duplicated()].tolist()))
        logger.warning(
            "Duplicate Sample ID(s) detected in metadata (%s); keeping first occurrence.",
            dup_ids[:10],
        )
        df = df[~df.index.duplicated(keep="first")]
    return df


def run_stage3_visualization(
    stage2_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    group_col: str,
    metadata_path: Optional[pathlib.Path] = None,
    stratified_dir: Optional[pathlib.Path] = None,
    stage1_dir: Optional[pathlib.Path] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
    check_cvd: bool = False,
    include_all: bool = False,
    include_chord: bool = False,
    include_all_circular: bool = False,
    include_multitrack: bool = False,
    include_synergy: bool = False,
    include_taxonomic_tree: bool = False,
    include_sample_tree: bool = False,
    include_redundancy: bool = False,
    include_gradients: bool = False,
    write_html: bool = True,
) -> Stage3Result:
    """Run the complete Stage 3 publication visualization suite on Stage 2 outputs."""
    stage2_dir = pathlib.Path(stage2_dir)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    group_slug = sanitize_group_slug(group_col)

    if include_all:
        include_chord = True
        include_all_circular = True
        include_multitrack = True
        include_synergy = True
        include_taxonomic_tree = True
        include_sample_tree = True
        include_redundancy = True
        include_gradients = True

    font_family, font_path = configure_typography(journal)
    result = Stage3Result(out_dir=out_dir, font_family=font_family, font_path=font_path)

    meta_path = pathlib.Path(metadata_path) if metadata_path else None
    meta_df = _load_metadata(stage2_dir, meta_path)
    clr_df = _load_clr_table(stage2_dir)
    n_samples = int(clr_df.shape[1]) if clr_df is not None else (len(meta_df) if meta_df is not None else None)

    da_path = stage2_dir / "statistics" / "differential_abundance_results.tsv"
    da_df = pd.read_csv(da_path, sep="\t") if da_path.exists() else None

    raw_otu_p = stage2_dir / "exports" / "r_phyloseq" / "otu_table.tsv"
    if raw_otu_p.exists():
        raw_otu_df = _read_tsv_preserve_ids(raw_otu_p, index_col=0)
    else:
        raw_nd_p = stage2_dir / "normalization" / "raw_wide_N_D_data.tsv"
        if raw_nd_p.exists():
            _raw_nd = _read_tsv_preserve_ids(raw_nd_p)
            _id_c = "Sample" if "Sample" in _raw_nd.columns else _raw_nd.columns[0]
            _raw_nd[_id_c] = _raw_nd[_id_c].astype(str)
            raw_otu_df = _raw_nd.set_index(_id_c).T
            raw_otu_df.columns = [str(c) for c in raw_otu_df.columns]
        else:
            raw_otu_df = None

    boruta_p = stage2_dir / "machine_learning" / "boruta_selection.tsv"
    if not boruta_p.exists():
        boruta_p = stage2_dir / "machine_learning" / "boruta_results.tsv"
    boruta_df = pd.read_csv(boruta_p, sep="\t") if boruta_p.exists() else None

    cv_metrics: Optional[dict] = None
    cv_p = stage2_dir / "machine_learning" / "cv_metrics.json"
    if cv_p.exists():
        try:
            cv_metrics = json.loads(cv_p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse cv_metrics.json (%s): %s", cv_p, exc)

    ml_target_col: Optional[str] = None
    ml_meta_p = stage2_dir / "machine_learning" / "ml_run_metadata.json"
    if ml_meta_p.exists():
        try:
            ml_meta = json.loads(ml_meta_p.read_text(encoding="utf-8"))
            raw_target = ml_meta.get("target_col")
            if raw_target:
                ml_target_col = str(raw_target)
        except Exception as exc:
            logger.warning("Failed to parse ml_run_metadata.json (%s): %s", ml_meta_p, exc)

    alpha_p = stage2_dir / "diversity" / "alpha_diversity.tsv"
    alpha_df = _read_tsv_preserve_ids(alpha_p) if alpha_p.exists() else None

    pca_scores_p = stage2_dir / "diversity" / "pca_scores.tsv"
    pca_scores_df = _read_tsv_preserve_ids(pca_scores_p) if pca_scores_p.exists() else None
    var_p = stage2_dir / "diversity" / "pca_variance.tsv"
    pca_variance_df = pd.read_csv(var_p, sep="\t") if var_p.exists() else None

    # Pre-load stratified tables when available so redundancy_df can feed chart 09
    strat_otu: Optional[pd.DataFrame] = None
    strat_tax: Optional[pd.DataFrame] = None
    redundancy_df: Optional[pd.DataFrame] = None
    if stratified_dir is not None:
        sdir = pathlib.Path(stratified_dir)
        otu_p = sdir / "exports" / "r_phyloseq" / "otu_table.tsv"
        tax_p = sdir / "exports" / "r_phyloseq" / "tax_table.tsv"
        if otu_p.exists() and tax_p.exists():
            strat_otu = _read_tsv_preserve_ids(otu_p, index_col=0)
            strat_tax = _read_tsv_preserve_ids(tax_p, index_col=0)
        else:
            strat_otu, strat_tax = _load_stratified_from_raw_wide(sdir)
        if strat_otu is not None and strat_tax is not None:
            if include_redundancy:
                redundancy_df, red_files = build_functional_redundancy(
                    strat_otu, strat_tax, out_dir,
                    da_df=da_df, group_col=group_col,
                    journal=journal, formats=formats, dpi=dpi,
                )
                result.written_files += red_files
            elif include_multitrack:
                redundancy_df = compute_functional_redundancy(strat_otu, strat_tax)

    if da_df is not None and not da_df.empty:
        result.written_files += build_circular_pgpt(
            da_df, out_dir,
            stem=f"01a_circular_top16_{group_slug}",
            clr_df=clr_df, meta_df=meta_df, group_col=group_col,
            top_n=16, show_dominant_habitat=True,
            journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
        )
        result.written_files += build_circular_pgpt(
            da_df, out_dir,
            stem="01b_circular_top16_clean",
            top_n=16, show_dominant_habitat=False,
            journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
        )
        if include_all_circular:
            result.written_files += build_circular_pgpt(
                da_df, out_dir,
                stem="01c_circular_all43",
                top_n=None, show_dominant_habitat=False,
                journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
            )
        if clr_df is not None and meta_df is not None and group_col in meta_df.columns:
            result.written_files += build_heatmap_clr_centered(
                da_df, clr_df, meta_df, group_col, out_dir,
                journal=journal, formats=formats, dpi=dpi,
            )
        volcano_group_names = None
        if meta_df is not None and group_col in meta_df.columns:
            _uniq_grps = sorted(meta_df[group_col].dropna().astype(str).unique().tolist())
            if len(_uniq_grps) == 2:
                volcano_group_names = (_uniq_grps[0], _uniq_grps[1])
        result.written_files += plot_volcano(
            da_df, out_dir,
            group_names=volcano_group_names,
            journal=journal, formats=formats, dpi=dpi,
        )

    # PCA biplot (prefers diversity/pca_loadings.tsv + pca_variance.tsv)
    if pca_scores_df is not None and meta_df is not None and group_col in meta_df.columns:
        load_p = stage2_dir / "diversity" / "pca_loadings.tsv"
        has_precomputed_pca = load_p.exists() and pca_variance_df is not None
        if not has_precomputed_pca and clr_df is None:
            logger.warning(
                "Skipping PCA biplot: missing pca_loadings.tsv/pca_variance.tsv and CLR table."
            )
        else:
            perm_res = parse_permanova_txt(stage2_dir / "diversity" / "permanova_results.txt")
            result.written_files += build_pca_biplot(
                pca_scores_df, meta_df, group_col, out_dir,
                clr_df=clr_df,
                pca_loadings_df=pd.read_csv(load_p, sep="\t") if load_p.exists() else None,
                pca_variance_df=pca_variance_df,
                permanova_res=perm_res,
                journal=journal, formats=formats, dpi=dpi,
            )

    # Alpha diversity & ML importance
    if alpha_df is not None and meta_df is not None and group_col in meta_df.columns:
        result.written_files += plot_alpha_diversity(
            alpha_df, meta_df, group_col, out_dir,
            metric="shannon", journal=journal, formats=formats, dpi=dpi,
        )
    rf_p = stage2_dir / "machine_learning" / "random_forest_importance.tsv"
    if rf_p.exists():
        result.written_files += plot_ml_lollipop(
            pd.read_csv(rf_p, sep="\t"), out_dir,
            boruta_df=boruta_df,
            cv_metrics=cv_metrics,
            ml_target_col=ml_target_col,
            group_col=group_col,
            journal=journal, formats=formats, dpi=dpi,
        )

    # Stratified family chord + functional turnover
    if strat_otu is not None and strat_tax is not None:
        if include_chord:
            result.written_files += build_chord_family_pgpt(
                strat_otu, strat_tax, out_dir,
                journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
            )
        if meta_df is not None and group_col in meta_df.columns:
            result.written_files += build_functional_turnover(
                strat_otu, strat_tax, meta_df, group_col, out_dir,
                stem=f"04_functional_turnover_by_{group_slug}",
                journal=journal, formats=formats, dpi=dpi,
            )

    # Chart 09: Circular multi-track heatmap
    if include_multitrack and da_df is not None and not da_df.empty and clr_df is not None and meta_df is not None and group_col in meta_df.columns:
        mt_boruta = boruta_df
        if ml_target_col is not None and str(ml_target_col).strip() != str(group_col).strip():
            logger.warning(
                "Omitting Boruta markers on chart 09: ML target_col '%s' differs from plot group_col '%s'.",
                ml_target_col, group_col,
            )
            mt_boruta = None
        result.written_files += build_circular_multitrack_heatmap(
            da_df, clr_df, meta_df, group_col, out_dir,
            boruta_df=mt_boruta,
            redundancy_df=redundancy_df,
            journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
        )

    # Chart 10: Circular cross-category synergy network
    if include_synergy and clr_df is not None and not clr_df.empty:
        result.written_files += build_circular_synergy_network(
            clr_df, out_dir,
            da_df=da_df,
            raw_otu_df=raw_otu_df,
            journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
        )

    # Chart 11: Circular taxonomic hierarchy tree + PLaBAse Lv2 repertoire
    if include_taxonomic_tree and strat_otu is not None and strat_tax is not None:
        result.written_files += build_circular_taxonomic_tree_pgpt(
            strat_otu, strat_tax, out_dir,
            meta_df=meta_df,
            group_col=group_col,
            stage1_dir=pathlib.Path(stage1_dir) if stage1_dir is not None else None,
            journal=journal, formats=formats, dpi=dpi, n_samples=n_samples,
        )

    # Chart 12: Circular Aitchison sample dendrogram
    if include_sample_tree and clr_df is not None and clr_df.shape[1] >= 2 and meta_df is not None and group_col in meta_df.columns:
        result.written_files += build_circular_sample_tree_aitchison(
            clr_df, meta_df, group_col, out_dir,
            alpha_df=alpha_df,
            journal=journal, formats=formats, dpi=dpi,
        )

    # Charts 14a/14b: Environmental gradients & PCA envfit biplot
    if include_gradients and clr_df is not None and meta_df is not None:
        result.written_files += build_environmental_gradients(
            clr_df, meta_df, group_col, out_dir,
            pca_scores_df=pca_scores_df,
            pca_variance_df=pca_variance_df,
            numeric_cols=numeric_cols,
            journal=journal, formats=formats, dpi=dpi,
        )

    png_outputs = [p for p in result.written_files if p.suffix.lower() == ".png"]
    if check_cvd and png_outputs:
        for png in png_outputs:
            result.cvd_qa_files.append(generate_cvd_qa_sheet(png, out_dir))

    if write_html and png_outputs:
        result.html_report = generate_stage3_html_report(
            out_dir, png_outputs,
            title="PGPTracker Stage 3 Figure Report",
            subtitle=f"Source: {stage2_dir.name} | Group: {group_col} | Journal preset: {journal}",
        )

    return result
