#!/usr/bin/env python3
"""
Debug wrapper for taxonomically-stratified functional analysis in PGPTracker.

Mirrors the ASV-level stratified logic from
`pgptracker.stage1_processing.strat_pgpt` with step-by-step DataFrame previews.

Author: Vivian Mello
"""

import gc
import sys
from pathlib import Path
from typing import List, Optional

import polars as pl

from pgptracker.stage1_processing.strat_pgpt import (
    TAXONOMY_COLS,
    collapse_ko_to_pgpt_by_asv,
    identify_sample_columns,
    join_and_calculate_batched,
    prepare_asv_abundances,
)
from pgptracker.stage1_processing.unstrat_pgpt import load_pathways_db
from pgptracker.utils.profiling_tools.profiler import profile_memory


def print_df_head(df: Optional[pl.DataFrame], name: str) -> None:
    """Helper function to print the head (4 rows) and first 7 columns, plus shape."""
    if df is None:
        print(f"\n--- [DEBUG] DataFrame: {name} is None ---")
        return

    print(f"\n--- [DEBUG] DataFrame: {name} (Original Shape: {df.shape}) ---")
    df_head = df.head(4)
    num_cols_to_show = min(7, len(df.columns))
    df_subset = df_head.select(df.columns[:num_cols_to_show])

    with pl.Config(tbl_width_chars=200, tbl_cols=-1, tbl_rows=4):
        print(df_subset)

    if len(df.columns) > 7:
        print(f"    ... (showing 7 of {len(df.columns)} total columns)")

    print(f"--- [DEBUG] End of DataFrame: {name} ---")
    sys.stdout.flush()


@profile_memory
def generate_stratified_analysis_debug(
    merged_table_path: Path,
    ko_predicted_path: Path,
    output_dir: Path,
    taxonomic_level: str,
    pgpt_level: str,
    sample_prefix: Optional[str] = None,
    exclude_cols: Optional[List[str]] = None,
    keep_unclassified: bool = False,
) -> Path:
    """Debug version of `generate_stratified_analysis` that prints intermediate shapes/heads."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{taxonomic_level.lower()}_stratified_pgpt.tsv"

    print(f"\n  Starting DEBUG stratified analysis for selected level: '{taxonomic_level}'")

    ftable = pl.read_csv(
        merged_table_path,
        separator='\t',
        has_header=True,
        comment_prefix='#',
    )
    print_df_head(ftable, "ftable (loaded)")

    sample_cols = identify_sample_columns(ftable, sample_prefix, exclude_cols)
    print(f"[DEBUG] Identified {len(sample_cols)} sample columns")

    asv_abun, tax_map, asv_col = prepare_asv_abundances(
        ftable,
        tax_level=taxonomic_level,
        sample_cols=sample_cols,
        keep_unclassified=keep_unclassified,
    )
    print_df_head(tax_map, "tax_map (valid ASV -> Taxon)")
    print_df_head(asv_abun, "asv_abun (non-zero ASV x Sample)")
    del ftable
    gc.collect()

    pathways = load_pathways_db(pgpt_level=pgpt_level)
    print_df_head(pathways, "pathways (KO -> PGPT)")

    asv_pgpt = collapse_ko_to_pgpt_by_asv(
        ko_predicted=ko_predicted_path,
        tax_map=tax_map,
        pathways=pathways,
        tax_level=taxonomic_level,
        pgpt_level=pgpt_level,
    )
    print_df_head(asv_pgpt, "asv_pgpt (compact ASV x PGPT)")
    del tax_map, pathways
    gc.collect()

    join_and_calculate_batched(
        asv_abun=asv_abun,
        asv_pgpt=asv_pgpt,
        output_path=output_path,
        tax_level=taxonomic_level,
        pgpt_level=pgpt_level,
        asv_col=asv_col,
    )
    del asv_abun, asv_pgpt
    gc.collect()

    snippet_df = pl.read_csv(output_path, separator='\t', n_rows=4)
    print_df_head(snippet_df, "final stratified output (first 4 rows)")
    return output_path