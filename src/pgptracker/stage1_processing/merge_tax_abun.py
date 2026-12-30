"""
Table merging module for PGPTracker.

Handles the complex chain of unzipping, BIOM conversion, and metadata merging.
Uses Polars for memory-efficient, streaming processing of large tables.
"""
import polars as pl
from pathlib import Path
from typing import List
from pgptracker.stage1_processing.organelle_filter import (
    filter_organelles_df,
    load_organelle_map,
    write_organelle_summary as _write_organelle_summary,
)
from pgptracker.utils.validator import (
    ASV_ID_CANDIDATES,
    count_leading_comment_rows,
    find_asv_column,
    validate_output_file as _validate_output,
)
from pgptracker.utils.profiling_tools.profiler import profile_memory

TAXONOMY_COLS: List[str] = ['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']

@profile_memory
def _process_taxonomy_polars(df_lazy: pl.LazyFrame) -> pl.LazyFrame:
    """
    Lazily splits the QIIME2 taxonomy string into hierarchical levels, cleans prefixes,
    and applies a taxonomic fallback (GTDB code prefixing) using Polars expressions.
    
    Tasks:
        1. Identify ASV_ID and 'taxonomy' column.
        2. Split 'taxonomy' into Kingdom, Phylum, etc.
        3. Clean prefixes (e.g., 'k__').
        4. Apply fallback: prefix numeric/code identifiers with the last known Latin taxon.
        5. Reorder columns to: OTU/ASV_ID | Tax | Samples...
    """
    # Identify ASV column name early, before complex column manipulations
    asv_col = find_asv_column(df_lazy)

    # 1. Split taxonomy string (handles both '; ' and ';' and trailing semicolons)
    df_lazy = df_lazy.with_columns(
        pl.col('taxonomy').str.strip_chars(" ;").str.split(';').alias('tax_split'))
    
    # Start with base column creation, cleaning prefixes
    temp_cols = []
    for i, level_name in enumerate(TAXONOMY_COLS):
        # Extract, trim whitespace, and clean prefix
        col_expr = (
            pl.col('tax_split')
            .list.slice(i, 1)
            .list.first()
            .str.strip_chars()
            .str.replace(r"^[dkpcofgs]__", "") # Clean prefix (e.g., k__, p__)
            .str.strip_chars()
            .alias(level_name)
        )
        temp_cols.append(col_expr)

    df_lazy = df_lazy.with_columns(temp_cols)

    # Convert empty strings to None after initial creation to handle missing data clearly
    df_lazy = df_lazy.with_columns([
        pl.when(pl.col(level) == "").then(None).otherwise(pl.col(level)).alias(level)
        for level in TAXONOMY_COLS
    ])

    # 2. Apply Fallback Logic: Prepend the last non-null, non-code taxon to the current code
    
    last_valid_taxon_expr = pl.lit(None, dtype=pl.Utf8)
    final_taxonomy_cols = []

    for level in TAXONOMY_COLS:
        # Check if the current level is an ID code (contains digits or hyphens)
        is_code = (pl.col(level).str.contains(r"\d|-")) & pl.col(level).is_not_null()
        
        # Calculate the new value for the current column (level)
        new_value = (pl.when(is_code & last_valid_taxon_expr.is_not_null())
            .then(last_valid_taxon_expr + "-" + pl.col(level))
            .otherwise(pl.col(level))
            .alias(level))

        # Update accumulator for the next iteration: If current level is not a code, it becomes the new accumulator
        last_valid_taxon_expr = (pl.when(~is_code & pl.col(level).is_not_null())
            .then(pl.col(level))
            .otherwise(last_valid_taxon_expr)) # Keep the previous valid taxon
        
        final_taxonomy_cols.append(new_value)

    # 3. Final Selection and Reordering
    
    # Define columns to keep/exclude based on the known ASV column
    # Exclude all taxonomy helper columns from the final selection
    exclude_cols = TAXONOMY_COLS + ['tax_split', 'taxonomy', 'confidence']
    
    # Select ASV column, sample columns (via exclude), and the new final taxonomy columns
    df_lazy = df_lazy.select([pl.exclude(exclude_cols), *final_taxonomy_cols])

    # Reorder columns: ASV ID, Final Taxonomy, Sample Columns
    
    # Get all columns remaining in the dataframe (these are ASV ID + Sample Columns + Final Taxonomy Columns)
    all_cols = df_lazy.collect_schema().names()
    
    # Identify sample columns by excluding ASV ID and final taxonomy columns
    tax_and_id_cols = set(TAXONOMY_COLS) | {asv_col}
    sample_cols = [col for col in all_cols if col not in tax_and_id_cols]
    
    # New order: OTU/ASV_ID, then taxonomy, then all sample columns
    new_order = [asv_col] + TAXONOMY_COLS + sample_cols
    
    # Select the final columns in the correct order
    df_lazy = df_lazy.select(new_order)
    
    return df_lazy


@profile_memory
def merge_taxonomy_to_table(
    seqtab_norm_gz: Path,
    taxonomy_tsv: Path,
    output_dir: Path,
    *,
    keep_organelles: bool = False,
    write_organelle_summary: bool = True,
) -> Path:
    """
    Merges PICRUSt2 abundances with QIIME2 taxonomy using Polars.

    It joins the two tables on their respective ID columns and then uses the 
    `_process_taxonomy_polars` helper to parse the semi-colon-delimited taxonomy 
    string into distinct columns (e.g., 'Kingdom', 'Phylum', 'Genus', etc.). 
    Organellar and non-prokaryotic ASVs (Mitochondria, Chloroplast, Eukaryota)
    are removed by default unless ``keep_organelles=True``.
    """
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_processed_tsv = output_dir / "norm_wt_feature_table.tsv"

    # Step 1: Scan the normalized feature table (from PICRUSt2)
    seqtab_skip_rows = count_leading_comment_rows(seqtab_norm_gz)
    seqtab_header = pl.read_csv(
        seqtab_norm_gz,
        separator='\t',
        skip_rows=seqtab_skip_rows,
        comment_prefix=None,
        n_rows=0,
    ).columns
    seqtab_id_col = (
        "normalized"
        if "normalized" in seqtab_header
        else next((c for c in ASV_ID_CANDIDATES if c in seqtab_header), None)
    )
    seqtab_overrides = (
        {
            c: (pl.String if c == seqtab_id_col else pl.Float64)
            for c in seqtab_header
        }
        if seqtab_id_col is not None
        else None
    )
    df_norm = (
        pl.scan_csv(
            seqtab_norm_gz,
            separator='\t',
            skip_rows=seqtab_skip_rows,
            comment_prefix=None,
            null_values=["NA", "nan", "NaN"],
            try_parse_dates=False,
            schema_overrides=seqtab_overrides,
        )
        .rename({"normalized": "OTU/ASV_ID"})
        .with_columns(pl.col("OTU/ASV_ID").cast(pl.String))
    )
    
    # Step 2: Scan the taxonomy table (from QIIME2)
    # FIX: Removed comment_prefix="#". The header starts with #, so we must read it as a header, not a comment.
    tax_skip_rows = count_leading_comment_rows(taxonomy_tsv)
    tax_header = pl.read_csv(
        taxonomy_tsv,
        separator='\t',
        has_header=True,
        skip_rows=tax_skip_rows,
        comment_prefix=None,
        n_rows=0,
    ).columns
    tax_id_override = next((c for c in ASV_ID_CANDIDATES if c in tax_header), None)
    tax_overrides = {}
    if tax_id_override is not None:
        tax_overrides[tax_id_override] = pl.String
    for c in ("Taxon", "taxonomy"):
        if c in tax_header:
            tax_overrides[c] = pl.String
    for c in ("Confidence", "confidence"):
        if c in tax_header:
            tax_overrides[c] = pl.Float64
    df_tax = pl.scan_csv(
        taxonomy_tsv,
        separator='\t',
        has_header=True,
        skip_rows=tax_skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=["NA", "nan", "NaN", ""],
        try_parse_dates=False,
        schema_overrides=tax_overrides or None,
    )
    tax_cols = df_tax.collect_schema().names()
    tax_id_col = next((c for c in ASV_ID_CANDIDATES if c in tax_cols), None)
    if tax_id_col is None:
        raise ValueError(
            f"Could not find a valid ID column in taxonomy file '{taxonomy_tsv}'. "
            f"Expected one of: {ASV_ID_CANDIDATES}, found: {tax_cols}"
        )
    rename_map = {}
    if tax_id_col != "OTU/ASV_ID":
        rename_map[tax_id_col] = "OTU/ASV_ID"
    if "Taxon" in tax_cols and "taxonomy" not in tax_cols:
        rename_map["Taxon"] = "taxonomy"
    if "Confidence" in tax_cols and "confidence" not in tax_cols:
        rename_map["Confidence"] = "confidence"
    if rename_map:
        df_tax = df_tax.rename(rename_map)
    df_tax = df_tax.with_columns(pl.col("OTU/ASV_ID").cast(pl.String))
    
    # Step 3: Join the two lazyframes
    print(" \n -> Merging taxonomy and normalized table using Polars...")
    df_joined = df_norm.join(df_tax, on="OTU/ASV_ID", how="left")
    
    # Step 4: Process taxonomy strings into columns (includes fallback logic)
    processed_lazy = _process_taxonomy_polars(df_joined)

    # Step 5: Collect (stream), apply organelle filtering (idempotent if already filtered upstream), and write final TSV
    df_merged = processed_lazy.sort(TAXONOMY_COLS, nulls_last=True).collect(engine="streaming")
    tax_and_id_cols = set(TAXONOMY_COLS) | {"OTU/ASV_ID"}
    sample_cols = [c for c in df_merged.columns if c not in tax_and_id_cols]
    organelle_map = load_organelle_map(taxonomy_tsv)
    df_merged, organelle_summary = filter_organelles_df(
        df_merged,
        id_col="OTU/ASV_ID",
        sample_cols=sample_cols,
        organelle_map=organelle_map,
        keep_organelles=keep_organelles,
        context="merge_taxonomy_to_table",
    )
    if write_organelle_summary:
        _write_organelle_summary(organelle_summary, output_dir)

    df_merged.write_csv(final_processed_tsv, separator='\t')
    
    _validate_output(final_processed_tsv, "Polars Merge", "final processed table")

    # Step 6: Print Snippets
    cols = df_merged.columns[:9]
    snippet_df = df_merged.select(cols).head(3)
    print("\n--- Data head, first 9 columns and first 3 rows---")
    with pl.Config(set_fmt_str_lengths=20, tbl_width_chars=160,tbl_rows=3,
                    tbl_cols=9,tbl_hide_dataframe_shape=True,
                    tbl_hide_column_data_types=True):
        print(snippet_df)

    return final_processed_tsv