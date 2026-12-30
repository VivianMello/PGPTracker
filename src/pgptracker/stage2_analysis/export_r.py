"""
Pure-Python exporter for R / phyloseq compatibility (no R or rpy2 dependency).

Exports Stage 2 normalized/raw tables, feature annotations, aligned sample
metadata, and a ready-to-run R loader script under ``exports/r_phyloseq/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import polars as pl

from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)

_R_LOADER_SCRIPT = """# PGPTracker -> phyloseq Loader Script
# Generated automatically by PGPTracker (no rpy2 required).
#
# Usage in R:
#   source("load_pgptracker_phyloseq.R")
#   # Creates `ps_raw` (raw counts) and `ps_clr` (CLR-transformed) phyloseq objects.

if (!requireNamespace("phyloseq", quietly = TRUE)) {
  stop("Package 'phyloseq' is required. Install via BiocManager::install('phyloseq').")
}

script_dir <- tryCatch({
  if (!is.null(sys.frame(1)$ofile)) dirname(sys.frame(1)$ofile) else "."
}, error = function(e) ".")

read_pgpt_matrix <- function(path) {
  df <- read.delim(path, sep = "\\t", header = TRUE, row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
  as.matrix(df)
}

otu_mat <- read_pgpt_matrix(file.path(script_dir, "otu_table.tsv"))
clr_mat <- read_pgpt_matrix(file.path(script_dir, "clr_table.tsv"))
tax_mat <- read_pgpt_matrix(file.path(script_dir, "tax_table.tsv"))
meta_df <- read.delim(
  file.path(script_dir, "sample_data.tsv"),
  sep = "\\t",
  header = TRUE,
  row.names = 1,
  check.names = FALSE,
  stringsAsFactors = FALSE
)

# Ensure sample order alignment
common_samples <- intersect(colnames(otu_mat), rownames(meta_df))
otu_mat <- otu_mat[, common_samples, drop = FALSE]
clr_mat <- clr_mat[, common_samples, drop = FALSE]
meta_df <- meta_df[common_samples, , drop = FALSE]

ps_raw <- phyloseq::phyloseq(
  phyloseq::otu_table(otu_mat, taxa_are_rows = TRUE),
  phyloseq::tax_table(tax_mat),
  phyloseq::sample_data(meta_df)
)

ps_clr <- phyloseq::phyloseq(
  phyloseq::otu_table(clr_mat, taxa_are_rows = TRUE),
  phyloseq::tax_table(tax_mat),
  phyloseq::sample_data(meta_df)
)

message(sprintf(
  "Loaded PGPTracker phyloseq objects: %d features x %d samples (ps_raw, ps_clr).",
  phyloseq::ntaxa(ps_raw),
  phyloseq::nsamples(ps_raw)
))
"""


def _wide_N_D_to_feature_by_sample(
    df_N_D: pl.DataFrame,
    sample_id_col: str,
    samples_ordered: List[str],
    features_ordered: List[str],
) -> pl.DataFrame:
    """Transpose an N×D (samples × features) table into D×N (Feature × samples)."""
    # Filter & reorder rows to match samples_ordered
    sample_order_df = pl.DataFrame({sample_id_col: samples_ordered})
    aligned = sample_order_df.join(
        df_N_D.select([sample_id_col] + features_ordered),
        on=sample_id_col,
        how="inner",
        maintain_order="left",
    )
    actual_samples = aligned[sample_id_col].to_list()
    numeric_cols = aligned.select(features_ordered)

    # Transpose using Polars (rows become columns)
    transposed = numeric_cols.transpose(
        include_header=True,
        header_name="Feature",
        column_names=actual_samples,
    )
    return transposed


def _build_tax_table(features: List[str]) -> pl.DataFrame:
    """
    Build a phyloseq-compatible tax_table DataFrame from feature names.

    For stratified features containing ``|`` (e.g. ``Bacillaceae|NITROGEN_FIXATION``),
    splits into ``Taxon`` and ``PGPT`` columns. Otherwise populates ``PGPT``.
    """
    has_pipe = any("|" in f for f in features)
    if has_pipe:
        taxons: List[str] = []
        pgpts: List[str] = []
        for f in features:
            if "|" in f:
                taxon, pgpt = f.rsplit("|", 1)
            else:
                taxon, pgpt = "Unassigned", f
            taxons.append(taxon)
            pgpts.append(pgpt)
        return pl.DataFrame({"Feature": features, "Taxon": taxons, "PGPT": pgpts})

    return pl.DataFrame({"Feature": features, "PGPT": features})


@profile_memory
def export_for_r_phyloseq(
    df_raw_N_D: pl.DataFrame,
    df_clr_N_D: pl.DataFrame,
    df_meta: pl.DataFrame,
    output_dir: Path,
    sample_id_col: str = "Sample",
) -> Dict[str, Path]:
    """
    Export Stage 2 tables and an R loader script for phyloseq under
    ``<output_dir>/exports/r_phyloseq/``.

    Files created:
        - ``otu_table.tsv``: raw abundances (Feature × Sample)
        - ``clr_table.tsv``: CLR-transformed abundances (Feature × Sample)
        - ``tax_table.tsv``: feature / taxonomy mapping (Feature × Rank/PGPT)
        - ``sample_data.tsv``: aligned sample metadata (Sample × Metadata cols)
        - ``load_pgptracker_phyloseq.R``: R script building ``ps_raw`` and ``ps_clr``

    Returns:
        Dictionary mapping logical names to written file paths.
    """
    export_dir = Path(output_dir) / "exports" / "r_phyloseq"
    export_dir.mkdir(parents=True, exist_ok=True)

    # Align intersecting samples preserving CLR table order (unique)
    raw_samples = set(df_raw_N_D[sample_id_col].cast(pl.Utf8).to_list())
    meta_samples = set(df_meta[sample_id_col].cast(pl.Utf8).to_list())
    clr_samples_list = df_clr_N_D[sample_id_col].cast(pl.Utf8).to_list()

    common_samples = list(
        dict.fromkeys(s for s in clr_samples_list if s in raw_samples and s in meta_samples)
    )
    if not common_samples:
        raise ValueError(
            "Cannot export to R/phyloseq: zero overlapping samples across raw table, CLR table, and metadata."
        )

    # Align intersecting features preserving CLR table order
    raw_features = set(c for c in df_raw_N_D.columns if c != sample_id_col)
    common_features = [c for c in df_clr_N_D.columns if c != sample_id_col and c in raw_features]
    if not common_features:
        raise ValueError(
            "Cannot export to R/phyloseq: zero overlapping features between raw and CLR tables."
        )

    df_raw_cast = df_raw_N_D.with_columns(pl.col(sample_id_col).cast(pl.Utf8))
    df_clr_cast = df_clr_N_D.with_columns(pl.col(sample_id_col).cast(pl.Utf8))
    df_meta_cast = df_meta.with_columns(pl.col(sample_id_col).cast(pl.Utf8))

    # Guard against duplicate Sample IDs in metadata so sample_data.tsv stays 1:1 with otu_table.tsv
    dup_meta = (
        df_meta_cast.filter(pl.col(sample_id_col).is_in(common_samples))
        .group_by(sample_id_col)
        .len()
        .filter(pl.col("len") > 1)
    )
    if dup_meta.height > 0:
        dup_ids = sorted(dup_meta[sample_id_col].to_list())
        preview = ", ".join(dup_ids[:10])
        suffix = f" (+{len(dup_ids) - 10} more)" if len(dup_ids) > 10 else ""
        logger.warning(
            "Duplicate Sample ID(s) detected in metadata (%s%s); keeping first occurrence "
            "so sample_data.tsv stays 1:1 with otu_table.tsv columns.",
            preview,
            suffix,
        )
        df_meta_cast = df_meta_cast.unique(
            subset=[sample_id_col], keep="first", maintain_order=True
        )

    otu_df = _wide_N_D_to_feature_by_sample(df_raw_cast, sample_id_col, common_samples, common_features)
    clr_df = _wide_N_D_to_feature_by_sample(df_clr_cast, sample_id_col, common_samples, common_features)
    tax_df = _build_tax_table(common_features)

    # Align sample_data to exact sample order with sample_id_col first
    other_meta_cols = [c for c in df_meta_cast.columns if c != sample_id_col]
    sample_order_df = pl.DataFrame({sample_id_col: common_samples})
    meta_aligned = sample_order_df.join(
        df_meta_cast.select([sample_id_col] + other_meta_cols),
        on=sample_id_col,
        how="inner",
        maintain_order="left",
    )

    otu_path = export_dir / "otu_table.tsv"
    clr_path = export_dir / "clr_table.tsv"
    tax_path = export_dir / "tax_table.tsv"
    meta_path = export_dir / "sample_data.tsv"
    r_script_path = export_dir / "load_pgptracker_phyloseq.R"

    otu_df.write_csv(otu_path, separator="\t")
    clr_df.write_csv(clr_path, separator="\t")
    tax_df.write_csv(tax_path, separator="\t")
    meta_aligned.write_csv(meta_path, separator="\t")
    r_script_path.write_text(_R_LOADER_SCRIPT, encoding="utf-8")

    logger.info(
        f"Exported R/phyloseq bundle ({len(common_features)} features x {len(common_samples)} samples) "
        f"to: {export_dir}"
    )

    return {
        "export_dir": export_dir,
        "otu_table": otu_path,
        "clr_table": clr_path,
        "tax_table": tax_path,
        "sample_data": meta_path,
        "r_script": r_script_path,
    }
