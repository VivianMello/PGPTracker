#!/usr/bin/env python3
"""
Generates taxonomically-stratified functional analysis for PGPTracker.

This module implements the ASV-level stratified logic:
1. Prepares ASV-level normalized abundances and ASV -> Taxon mappings,
   handling unclassified taxa and respecting upstream NSTI filtering.
2. Collapses KO copy numbers to PGPT copy numbers at the individual ASV level
   (summing KO copy numbers per ASV and PGPT, without taxon-level averaging).
3. Joins ASV abundances with ASV PGPT copy numbers using ASV_ID as the key,
   processing in batches by taxonomic group to keep memory usage low.
4. Multiplies Abundance * PGPT_Copies at the ASV level and aggregates by
   (Taxon, PGPT, Sample) only at the final step, preserving exact conservation
   with unstratified PGPT totals.

Author: Vivian Mello
"""

import gc
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import polars as pl

from pgptracker.stage1_processing.unstrat_pgpt import load_pathways_db
from pgptracker.utils.profiling_tools.profiler import profile_memory
from pgptracker.utils.validator import ASV_ID_CANDIDATES, count_leading_comment_rows, find_asv_column

TAXONOMY_COLS = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']


def identify_sample_columns(
    ftable: pl.DataFrame,
    sample_prefix: Optional[str] = None,
    exclude_cols: Optional[List[str]] = None
) -> List[str]:
    """
    Identifies sample abundance columns in a feature table.

    IMPORTANT: Feature table should contain ONLY:
      - ASV identifier column (e.g., 'OTU/ASV_ID', 'ASV_ID')
      - Taxonomy columns (Kingdom, Phylum, ..., Species)
      - Sample abundance columns

    Args:
        ftable: Feature table DataFrame
        sample_prefix: If provided, only columns starting with this are samples
        exclude_cols: If provided, these columns are NOT samples and NOT taxonomy or asv_col

    Returns:
        List of sample column names
        Default: assume everything is a sample, except TAXONOMY_COLS and asv_col

    Raises:
        ValueError: If no sample columns found

    Example:
        Input columns: ['ASV_ID', 'Genus', 'Sample_A', 'Sample_B', 'depth']

        With sample_prefix='Sample_' -> ['Sample_A', 'Sample_B']
        With exclude_cols=['depth']  -> ['Sample_A', 'Sample_B']
        With neither -> ['Sample_A', 'Sample_B', 'depth'] (warns user)
    """

    asv_col = find_asv_column(ftable)

    # Define known taxonomy and asv_id columns
    asv_and_tax_cols = [c for c in TAXONOMY_COLS if c in ftable.columns] + [asv_col]

    # Identify sample columns based on user input
    if sample_prefix:
        sample_cols = [c for c in ftable.columns if c.startswith(sample_prefix)]

    elif exclude_cols:
        sample_cols = [c for c in ftable.columns if c not in asv_and_tax_cols and c not in exclude_cols]

    else:
        # Default: assume everything else is a sample
        sample_cols = [c for c in ftable.columns if c not in asv_and_tax_cols]
        if sample_cols:
            print(
                f"\n  -> [Warning] Assuming all non-taxonomy columns are samples "
                f"({len(sample_cols)} found). If incorrect, use --sample-prefix or --exclude-cols"
            )
        else:
            raise ValueError("No sample columns identified. Check your feature table.")

    return sample_cols


@profile_memory
def prepare_asv_abundances(
    ftable: pl.DataFrame,
    tax_level: str,
    sample_cols: List[str],
    keep_unclassified: bool = False
) -> Tuple[pl.DataFrame, pl.DataFrame, str]:
    """
    Prepares long-format ASV abundances and the valid (ASV -> Taxon) mapping.

    Handles unclassified taxa before extracting valid ASVs so that downstream
    KO-to-PGPT collapsing only processes ASVs retained in the feature table
    (which also preserves upstream max_nsti filtering from gen_ko_abun.py).

    Args:
        ftable: Normalized feature table with taxonomy columns.
        tax_level: Taxonomic column to stratify by (e.g., 'Family', 'Genus').
        sample_cols: List of sample column names.
        keep_unclassified: If True, fills null taxonomy with 'Unclassified_<tax_level>'.
            If False (default), filters out rows with null taxonomy.

    Returns:
        Tuple of:
            - asv_abun: DataFrame [asv_col, tax_level, 'Sample', 'Abundance'] with Abundance > 0
            - tax_map: Unique DataFrame [asv_col, tax_level] of valid ASVs
            - asv_col: Detected ASV identifier column name
    """
    if tax_level not in ftable.columns:
        raise ValueError(
            f"Taxonomic level '{tax_level}' not found in feature table columns: {ftable.columns}"
        )

    asv_col = find_asv_column(ftable)

    # Apply unclassified policy at the ASV level before any joins or unpivots
    if keep_unclassified:
        ftable_filtered = ftable.select([asv_col, tax_level] + sample_cols).with_columns(
            pl.col(tax_level).fill_null(f"Unclassified_{tax_level}")
        )
    else:
        ftable_filtered = ftable.select([asv_col, tax_level] + sample_cols).filter(
            pl.col(tax_level).is_not_null()
        )

    # Extract valid ASV -> Taxon map (preserves upstream NSTI filtering)
    tax_map = ftable_filtered.select([asv_col, tax_level]).unique()

    # Unpivot wide (ASV x Sample) -> long (ASV, Taxon, Sample, Abundance) and drop zeros
    asv_abun = (
        ftable_filtered.unpivot(
            index=[asv_col, tax_level],
            on=sample_cols,
            variable_name='Sample',
            value_name='Abundance'
        )
        .filter(pl.col('Abundance') > 0)
    )

    print(
        f"  -> Step 1 Result: {len(tax_map):,} valid ASVs across "
        f"{len(asv_abun):,} non-zero ASV-Sample pairs"
    )
    return asv_abun, tax_map, asv_col


@profile_memory
def collapse_ko_to_pgpt_by_asv(
    ko_predicted: Union[pl.DataFrame, pl.LazyFrame, Path, str],
    tax_map: pl.DataFrame,
    pathways: pl.DataFrame,
    tax_level: str,
    pgpt_level: str,
    asv_chunk_size: int = 2000
) -> pl.DataFrame:
    """
    Collapses KO copy numbers to PGPT copy numbers at the individual ASV level.

    By summing KO copy numbers per (ASV, PGPT) BEFORE multiplying by sample
    abundances, this avoids both taxon-level averaging bias (ecological fallacy)
    and memory explosion from a large (ASV x KO x Sample) intermediate join.

    Filtering Copy_Number > 0 before summation is mathematically exact because
    adding zero does not change a sum.

    Args:
        ko_predicted: Path to KO_predicted.tsv(.gz), LazyFrame, or DataFrame.
        tax_map: Valid ASV -> Taxon mapping DataFrame [asv_col, tax_level].
        pathways: KO -> PGPT lookup DataFrame ['KO', pgpt_level].
        tax_level: Taxonomic level column name.
        pgpt_level: PGPT hierarchical level column name (e.g., 'Lv3').
        asv_chunk_size: Number of ASVs to unpivot per chunk to bound peak RAM.

    Returns:
        Compact DataFrame with columns [asv_col, tax_level, pgpt_level, 'PGPT_Copies'].
    """
    asv_col_tax = find_asv_column(tax_map)
    empty_schema = {
        asv_col_tax: pl.String,
        tax_level: pl.String,
        pgpt_level: pl.String,
        'PGPT_Copies': pl.Float64,
    }

    if tax_map.is_empty() or pathways.is_empty():
        return pl.DataFrame(schema=empty_schema)

    # Open KO predictions lazily when given a file path
    if isinstance(ko_predicted, (str, Path)):
        ko_path = Path(ko_predicted)
        ko_skip_rows = count_leading_comment_rows(ko_path)
        ko_header = pl.read_csv(
            ko_path,
            separator='\t',
            has_header=True,
            skip_rows=ko_skip_rows,
            comment_prefix=None,
            n_rows=0,
        ).columns
        ko_id_col = next((c for c in ASV_ID_CANDIDATES if c in ko_header), None)
        ko_overrides = {}
        if ko_id_col is not None:
            ko_overrides[ko_id_col] = pl.String
        if "closest_reference_genome" in ko_header:
            ko_overrides["closest_reference_genome"] = pl.String
        for c in ko_header:
            if c.startswith("ko:") or c == "metadata_NSTI":
                ko_overrides[c] = pl.Float64
        lf_ko = pl.scan_csv(
            ko_path,
            separator='\t',
            has_header=True,
            skip_rows=ko_skip_rows,
            comment_prefix=None,
            null_values=["NA", "nan", "NaN"],
            try_parse_dates=False,
            schema_overrides=ko_overrides or None,
        )
    elif isinstance(ko_predicted, pl.DataFrame):
        lf_ko = ko_predicted.lazy()
    else:
        lf_ko = ko_predicted

    schema_names = lf_ko.collect_schema().names()
    asv_col_ko = find_asv_column(lf_ko)

    # Drop metadata columns and project only KOs present in pathways DB
    relevant_kos = set(pathways['KO'].unique().to_list())
    ko_cols = [
        c for c in schema_names
        if c.startswith('ko:')
        and not c.startswith('metadata_')
        and c != 'closest_reference_genome'
        and c in relevant_kos
    ]

    if not ko_cols:
        print("  -> Step 2 Result: 0 matching KO columns found in pathways database")
        return pl.DataFrame(schema=empty_schema)

    # Align ASV column name and filter to valid ASVs BEFORE unpivoting
    tax_map_cast = tax_map.with_columns(pl.col(asv_col_tax).cast(pl.String))
    valid_asvs_lf = tax_map_cast.select(asv_col_tax).unique().lazy()

    select_exprs = [pl.col(asv_col_ko).cast(pl.String).alias(asv_col_tax)] + [
        pl.col(c) for c in ko_cols
    ]

    ko_filtered = (
        lf_ko.select(select_exprs)
        .join(valid_asvs_lf, on=asv_col_tax, how='semi')
        .collect(engine='streaming')
    )

    if ko_filtered.is_empty():
        print("  -> Step 2 Result: 0 overlapping ASVs between feature table and KO predictions")
        return pl.DataFrame(schema=empty_schema)

    # Ensure pathways has unique (KO, pgpt_level) pairs
    pathways_clean = pathways.select(['KO', pgpt_level]).unique()

    # Unpivot and collapse KO -> PGPT in ASV chunks to keep peak memory low
    pgpt_chunks: List[pl.DataFrame] = []
    n_asvs = ko_filtered.height

    for offset in range(0, n_asvs, asv_chunk_size):
        chunk = ko_filtered.slice(offset, asv_chunk_size)
        chunk_pgpt = (
            chunk.unpivot(
                index=asv_col_tax,
                on=ko_cols,
                variable_name='KO',
                value_name='Copy_Number',
            )
            .filter(pl.col('Copy_Number') > 0)
            .join(pathways_clean, on='KO', how='inner')
            .group_by([asv_col_tax, pgpt_level])
            .agg(pl.col('Copy_Number').cast(pl.Float64).sum().alias('PGPT_Copies'))
        )
        if not chunk_pgpt.is_empty():
            pgpt_chunks.append(chunk_pgpt)
        del chunk, chunk_pgpt

    del ko_filtered
    gc.collect()

    if not pgpt_chunks:
        print("  -> Step 2 Result: 0 non-zero ASV-PGPT pairs")
        return pl.DataFrame(schema=empty_schema)

    asv_pgpt = pl.concat(pgpt_chunks, how='vertical')
    del pgpt_chunks
    gc.collect()

    # In case an ASV appeared more than once across chunks, consolidate sums
    asv_pgpt = asv_pgpt.group_by([asv_col_tax, pgpt_level]).agg(
        pl.col('PGPT_Copies').sum().alias('PGPT_Copies')
    )

    # Attach taxonomy label (ASV_ID -> tax_level)
    asv_pgpt = asv_pgpt.join(tax_map_cast, on=asv_col_tax, how='inner').select(
        [asv_col_tax, tax_level, pgpt_level, 'PGPT_Copies']
    )

    print(f"  -> Step 2 Result: {len(asv_pgpt):,} compact ASV-{pgpt_level} pairs")
    return asv_pgpt


@profile_memory
def join_and_calculate_batched(
    asv_abun: pl.DataFrame,
    asv_pgpt: pl.DataFrame,
    output_path: Path,
    tax_level: str,
    pgpt_level: str,
    asv_col: Optional[str] = None,
) -> None:
    """
    Multiplies ASV abundances by ASV PGPT copy numbers in taxonomic batches,
    aggregating by (Taxon, PGPT, Sample) only after ASV-level multiplication.

    Joining on ASV_ID within each taxon batch ensures exact mathematical
    consistency (conservation law) with the unstratified pipeline while
    bounding peak memory usage.

    Args:
        asv_abun: Long ASV abundance DataFrame [asv_col, tax_level, 'Sample', 'Abundance'].
        asv_pgpt: Compact ASV PGPT DataFrame [asv_col, tax_level, pgpt_level, 'PGPT_Copies'].
        output_path: Destination TSV file path.
        tax_level: Taxonomic level column name.
        pgpt_level: PGPT hierarchical level column name.
        asv_col: Optional ASV identifier column name (auto-detected if omitted).

    Writes:
        Sorted TSV with columns [tax_level, pgpt_level, 'Sample', 'Total_PGPT_Abundance'].
    """
    start_time = time.time()

    if asv_abun.is_empty() or asv_pgpt.is_empty():
        raise RuntimeError(
            "No matching data found between taxonomic groups and PGPT mappings.\n"
            "Check that your KO predictions and pathway database are compatible."
        )

    if asv_col is None:
        asv_col = find_asv_column(asv_abun)

    asv_col_pgpt = find_asv_column(asv_pgpt)
    if asv_col_pgpt != asv_col:
        asv_pgpt = asv_pgpt.rename({asv_col_pgpt: asv_col})

    # Ensure consistent string dtype on join key
    asv_abun = asv_abun.with_columns(pl.col(asv_col).cast(pl.String))
    asv_pgpt = asv_pgpt.with_columns(pl.col(asv_col).cast(pl.String))

    # Pre-partition both tables by taxon in O(N) for fast batch lookup
    abun_by_taxon = asv_abun.partition_by(tax_level, as_dict=True)
    pgpt_by_taxon = asv_pgpt.partition_by(tax_level, as_dict=True)

    # Iterate taxa in Polars sort order so output is written already sorted
    sorted_taxa = (
        asv_pgpt.select(tax_level)
        .unique()
        .sort(tax_level)
        .to_series()
        .to_list()
    )

    first_batch = True
    total_rows = 0
    total_columns = 0

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f_text:
        for i, current_taxon in enumerate(sorted_taxa):
            taxon_key = (current_taxon,)
            abun_batch = abun_by_taxon.get(taxon_key)
            pgpt_batch = pgpt_by_taxon.get(taxon_key)

            if abun_batch is None or pgpt_batch is None or abun_batch.is_empty() or pgpt_batch.is_empty():
                continue

            # Join strictly at the ASV level (NOT taxon level)
            joined = abun_batch.join(
                pgpt_batch.select([asv_col, pgpt_level, 'PGPT_Copies']),
                on=asv_col,
                how='inner',
            )

            if joined.is_empty():
                del joined
                continue

            # Multiply at the ASV level, then sum by (Taxon, PGPT, Sample)
            result = (
                joined.with_columns(
                    (
                        pl.col('Abundance').cast(pl.Float64)
                        * pl.col('PGPT_Copies').cast(pl.Float64)
                    ).alias('Functional_Abundance')
                )
                .group_by([tax_level, pgpt_level, 'Sample'])
                .agg(pl.col('Functional_Abundance').sum().alias('Total_PGPT_Abundance'))
                .sort([tax_level, pgpt_level, 'Sample'])
            )

            if not result.is_empty():
                result.write_csv(f_text, separator='\t', include_header=first_batch)

                if first_batch:
                    first_batch = False

                total_rows += len(result)
                if total_columns == 0:
                    total_columns = len(result.columns)

            # Release per-taxon references as we go
            del abun_by_taxon[taxon_key], pgpt_by_taxon[taxon_key]
            del abun_batch, pgpt_batch, joined, result
            if (i + 1) % 50 == 0:
                gc.collect()

    del abun_by_taxon, pgpt_by_taxon
    gc.collect()

    if total_rows == 0:
        raise RuntimeError(
            "No matching data found between taxonomic groups and PGPT mappings.\n"
            "Check that your KO predictions and pathway database are compatible."
        )

    elapsed = time.time() - start_time
    print(f"  -> Export complete: {total_rows:,} rows × {total_columns} columns processed in: ({elapsed:.1f}s)")


@profile_memory
def generate_stratified_analysis(
    merged_table_path: Path,
    ko_predicted_path: Path,
    output_dir: Path,
    taxonomic_level: str,
    pgpt_level: str,
    sample_prefix: Optional[str] = None,
    exclude_cols: Optional[List[str]] = None,
    keep_unclassified: bool = False
) -> Path:
    """
    Generates taxonomically-stratified PGPT abundance profiles.

    Workflow (ASV-level multiplication with final taxonomic aggregation):
    1. Load normalized feature table with taxonomy and identify sample columns.
    2. Prepare ASV-level abundances and valid ASV -> Taxon map (applying keep_unclassified).
    3. Load PLaBAse pathways DB and collapse KO -> PGPT copy numbers per ASV.
    4. Join abundances and PGPT copies by ASV_ID in taxonomic batches, multiply
       at the ASV level, and aggregate by (Taxon, PGPT, Sample) to export.

    Args:
        merged_table_path: Path to normalized feature table with taxonomy
        ko_predicted_path: Path to KO predictions per ASV
        output_dir: Directory for output files
        taxonomic_level: Taxonomic level to stratify by (e.g., 'Genus', 'Family')
        pgpt_level: PGPT aggregation level (e.g., 'Lv3', 'Lv4')
        sample_prefix: Optional prefix to identify sample columns
        exclude_cols: Optional list of columns to exclude from samples
        keep_unclassified: If True, keeps ASVs with null taxonomy as 'Unclassified_<taxonomic_level>'

    Returns:
        Path to stratified PGPT abundance table (.tsv)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{taxonomic_level.lower()}_stratified_pgpt.tsv"

    print(f"\n  Starting stratified analysis for selected level: '{taxonomic_level}'")

    # 1. Load normalized feature table with taxonomy (norm_wt_feature_table.tsv)
    merged_table_path = Path(merged_table_path)
    ftable_skip_rows = count_leading_comment_rows(merged_table_path)
    ftable_header = pl.read_csv(
        merged_table_path,
        separator='\t',
        has_header=True,
        skip_rows=ftable_skip_rows,
        comment_prefix=None,
        n_rows=0,
    ).columns
    ftable_str_cols = set(ASV_ID_CANDIDATES) | {"taxonomy", "Taxon"} | set(TAXONOMY_COLS)
    ftable_overrides = {c: pl.String for c in ftable_header if c in ftable_str_cols}
    ftable = pl.read_csv(
        merged_table_path,
        separator='\t',
        has_header=True,
        skip_rows=ftable_skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=["NA", "nan", "NaN", ""],
        try_parse_dates=False,
        schema_overrides=ftable_overrides or None,
    )

    # 2. Identify sample columns
    sample_cols = identify_sample_columns(ftable, sample_prefix, exclude_cols)

    # 3. Prepare ASV abundances and valid ASV -> Taxon mapping
    asv_abun, tax_map, asv_col = prepare_asv_abundances(
        ftable,
        tax_level=taxonomic_level,
        sample_cols=sample_cols,
        keep_unclassified=keep_unclassified,
    )
    del ftable
    gc.collect()

    # 4. Load PLaBAse pathways mapping (KO -> PGPT)
    pathways = load_pathways_db(pgpt_level=pgpt_level)

    # 5. Collapse KO -> PGPT at the ASV level (filtered to valid ASVs before unpivot)
    asv_pgpt = collapse_ko_to_pgpt_by_asv(
        ko_predicted=ko_predicted_path,
        tax_map=tax_map,
        pathways=pathways,
        tax_level=taxonomic_level,
        pgpt_level=pgpt_level,
    )
    del tax_map, pathways
    gc.collect()

    # 6. Multiply at ASV level and aggregate by (Taxon, PGPT, Sample) in taxonomic batches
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

    # Display output preview (first 3 rows, all columns)
    snippet_df = pl.read_csv(output_path, separator='\t', n_rows=3)

    print("\n--- Output Preview: First 3 rows, All columns ---")
    with pl.Config(
        set_fmt_str_lengths=25,
        tbl_width_chars=160,
        tbl_cols=4,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        print(snippet_df)

    print(f"Output saved to: {output_dir / output_path.name}")
    print(f"\nStratified analysis complete for '{taxonomic_level}'.")
    return output_path