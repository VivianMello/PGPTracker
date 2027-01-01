"""
Utility functions for data loading and processing.
"""

import io
import logging
import streamlit as st
import polars as pl
from pathlib import Path
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)

_ID_STRING_COLS = (
    "Sample", "SampleID", "sample", "sampleID", "sample_id", "SAMPLE",
    "#SampleID", "sample_name", "OTU/ASV_ID", "#OTU ID", "Feature", "FeatureID", "Lv3",
)
_GUI_NULL_VALUES = ["NA", "nan", "NaN", "null", ""]


@st.cache_data
def load_tsv_file(file_path: Path) -> pl.DataFrame:
    """
    Load a TSV file with caching to prevent memory issues.
    Handles .gz compressed files automatically.

    Args:
        file_path: Path to TSV file (.tsv or .tsv.gz)

    Returns:
        Polars DataFrame
    """
    header_cols = pl.read_csv(
        file_path,
        separator="\t",
        n_rows=0,
    ).columns
    overrides = {c: pl.String for c in _ID_STRING_COLS if c in header_cols}
    return pl.read_csv(
        file_path,
        separator="\t",
        infer_schema_length=None,  # Scan entire file for correct types
        null_values=_GUI_NULL_VALUES,
        try_parse_dates=False,
        schema_overrides=overrides or None,
    )


@st.cache_data
def load_tsv_bytes(raw_bytes: bytes, filename: str = "data.tsv") -> pl.DataFrame:
    """
    Load a TSV/CSV payload from raw bytes with caching.
    Preserves leading-zero string IDs and Stage 2 null tokens.

    Args:
        raw_bytes: File contents as bytes
        filename: Original filename used to detect delimiter

    Returns:
        Polars DataFrame
    """
    lower = filename.lower()
    separator = "," if (lower.endswith(".csv") or lower.endswith(".csv.gz")) else "\t"
    header_cols = pl.read_csv(
        io.BytesIO(raw_bytes),
        separator=separator,
        n_rows=0,
    ).columns
    overrides = {c: pl.String for c in _ID_STRING_COLS if c in header_cols}
    return pl.read_csv(
        io.BytesIO(raw_bytes),
        separator=separator,
        infer_schema_length=None,
        null_values=_GUI_NULL_VALUES,
        try_parse_dates=False,
        schema_overrides=overrides or None,
    )


@st.cache_data
def load_uploaded_file(uploaded_file) -> pl.DataFrame:
    """
    Load an uploaded file with caching.
    Handles .tsv, .csv, .txt, and .gz compressed files.

    Args:
        uploaded_file: Streamlit UploadedFile object

    Returns:
        Polars DataFrame
    """
    # Determine separator based on file extension
    filename = uploaded_file.name.lower()
    separator = "," if (filename.endswith(".csv") or filename.endswith(".csv.gz")) else "\t"

    header_cols = pl.read_csv(
        uploaded_file,
        separator=separator,
        n_rows=0,
    ).columns
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    overrides = {c: pl.String for c in _ID_STRING_COLS if c in header_cols}
    return pl.read_csv(
        uploaded_file,
        separator=separator,
        infer_schema_length=None,
        null_values=_GUI_NULL_VALUES,
        try_parse_dates=False,
        schema_overrides=overrides or None,
    )


def detect_table_format(df: pl.DataFrame, filename: Optional[str] = None) -> str:
    """
    Detect if table is Wide (N×D), Wide-Stratified (N×D with Taxon|PGPT), or Long/Stratified format.

    Detection strategy (in order of priority):
    1. Filename patterns (if provided) - following clr_normalize.py conventions
    2. Column structure analysis (fallback)
    3. Composite Key detection (| in column names)

    Args:
        df: Polars DataFrame
        filename: Optional filename to use for pattern matching

    Returns:
        "wide", "wide-stratified", or "long"
    """
    # Priority 1: Filename-based detection (most reliable)
    if filename:
        filename_lower = filename.lower()

        # Patterns from clr_normalize.py:
        # raw_long_*, *_stratified_*, *stratified* = long format
        # raw_wide_*, clr_wide_*, *unstratified* = wide format
        if any(pattern in filename_lower for pattern in ['raw_long', 'stratified']):
            # Check if it's wide-stratified (filename has 'stratified' but format is wide)
            cols = df.columns
            cols_lower = [c.lower() for c in cols]
            has_sample = any('sample' in c for c in cols_lower)
            has_abundance = any(c in cols_lower for c in ['abundance', 'count', 'value', 'total_pgpt_abundance'])

            if not (has_sample and has_abundance):
                # It's stratified in wide format (pivoted)
                # Check for composite keys
                has_pipe = any('|' in str(col) for col in df.columns if col != 'Sample')
                return "wide-stratified" if has_pipe else "wide"
            else:
                return "long"
        elif any(pattern in filename_lower for pattern in ['raw_wide', 'clr_wide', 'unstratified']):
            # Check for composite keys even in "unstratified" files
            has_pipe = any('|' in str(col) for col in df.columns if col != 'Sample')
            return "wide-stratified" if has_pipe else "wide"

    # Priority 2: Column-based detection (fallback)
    # Long format indicators: has Sample + Abundance + (Taxonomy/PGPT/Feature)
    cols = df.columns
    cols_lower = [c.lower() for c in cols]

    has_sample = any('sample' in c for c in cols_lower)
    has_abundance = any(c in cols_lower for c in ['abundance', 'count', 'value', 'total_pgpt_abundance'])
    has_taxonomy = any(c in cols_lower for c in ['taxonomy', 'taxon', 'feature', 'pgpt', 'function', 'family', 'lv3'])

    # Long format: has explicit Sample, Abundance/Value, and Feature identifier columns
    if has_sample and has_abundance and has_taxonomy:
        return "long"
    else:
        # Wide format: check for composite keys (Taxon|PGPT)
        has_pipe = any('|' in str(col) for col in df.columns if col.lower() != 'sample')
        return "wide-stratified" if has_pipe else "wide"


def auto_detect_sample_column(columns: List[str]) -> Optional[str]:
    """
    Auto-detect sample ID column from common patterns.

    Args:
        columns: List of column names

    Returns:
        Detected column name or None
    """
    common_patterns = [
        "Sample", "SampleID", "sample", "sampleID",
        "sample_id", "SAMPLE", "#SampleID", "sample_name"
    ]

    for candidate in common_patterns:
        if candidate in columns:
            return candidate

    return None


def is_clr_transformed(df: pl.DataFrame, format_type: str, filename: Optional[str] = None) -> bool:
    """
    Detect if data is CLR-transformed or raw counts.

    Detection strategy:
    1. Filename contains 'clr' -> CLR; filename contains 'raw' -> Raw.
    2. Numeric values contain any negative entry -> CLR (raw counts are never negative).
    3. Per-sample row mean is close to zero (``|mean(row)| < 1e-3``) -> CLR.
    4. Otherwise -> Raw.

    Args:
        df: DataFrame to check
        format_type: One of 'wide', 'wide-stratified', or 'long'
        filename: Optional filename for pattern matching

    Returns:
        True if CLR-transformed, False if raw counts
    """
    import numpy as np

    # Check filename first (most reliable)
    if filename and 'clr' in filename.lower():
        return True
    if filename and 'raw' in filename.lower():
        return False

    if format_type == "long":
        abundance_cols = [
            col for col in df.columns
            if col.lower() in ['abundance', 'count', 'value', 'total_pgpt_abundance']
        ]
        if not abundance_cols:
            return False
        check_col = abundance_cols[0]
        values = df[check_col].cast(pl.Float64, strict=False).drop_nulls()
        if len(values) == 0:
            return False
        if (values < 0).any():
            return True

        sample_col = auto_detect_sample_column(df.columns)
        if sample_col and sample_col in df.columns:
            sample_means = (
                df.group_by(sample_col)
                .agg(pl.col(check_col).cast(pl.Float64, strict=False).mean().alias("_mean"))["_mean"]
                .drop_nulls()
                .to_numpy()
            )
            if sample_means.size > 0 and np.all(np.abs(sample_means) < 1e-3):
                return True
        return False

    # Wide / wide-stratified format: inspect all numeric feature columns
    sample_col = auto_detect_sample_column(df.columns)
    feature_cols = [
        col for col in df.columns
        if col != sample_col and col.lower() != 'sample' and df[col].dtype.is_numeric()
    ]
    if not feature_cols:
        return False

    mat = df.select(feature_cols).to_numpy().astype(float, copy=False)
    finite = mat[np.isfinite(mat)]
    if finite.size == 0:
        return False

    # 1. Negative values are impossible in raw counts
    if bool(np.any(finite < 0)):
        return True

    # 2. CLR rows sum/average to 0 (|mean(row)| < 1e-3)
    valid_rows = np.any(np.isfinite(mat), axis=1)
    if np.any(valid_rows):
        row_means = np.nanmean(mat[valid_rows], axis=1)
        if np.all(np.abs(row_means) < 1e-3):
            return True

    return False


def merge_data(
    df_clr: pl.DataFrame,
    df_metadata: pl.DataFrame,
    metadata_sample_col: str,
    clr_filename: Optional[str] = None
) -> Tuple[pl.DataFrame, List[str], List[str], str, bool]:
    """
    Merge CLR data with metadata, handling both wide and long formats.

    Args:
        df_clr: CLR-transformed or raw data (wide or long format)
        df_metadata: Metadata DataFrame
        metadata_sample_col: Name of sample ID column in metadata
        clr_filename: Optional filename for better format detection

    Returns:
        Tuple of (merged_df, metadata_columns, feature_columns, format_type, is_clr)
    """
    # Detect format
    format_type = detect_table_format(df_clr, filename=clr_filename)

    # Detect if data is CLR-transformed
    is_clr = is_clr_transformed(df_clr, format_type, filename=clr_filename)

    # Auto-detect sample column in CLR data
    clr_sample_col = auto_detect_sample_column(df_clr.columns)
    if not clr_sample_col:
        # Fallback: use first column
        clr_sample_col = df_clr.columns[0]

    # Harmonize column names to "Sample" without colliding with existing columns (UX-10)
    if metadata_sample_col != "Sample":
        if "Sample" in df_metadata.columns:
            alt_name = "Sample_meta"
            idx = 1
            while alt_name in df_metadata.columns:
                idx += 1
                alt_name = f"Sample_meta_{idx}"
            df_metadata = df_metadata.rename({"Sample": alt_name})
        df_metadata = df_metadata.rename({metadata_sample_col: "Sample"})

    if clr_sample_col != "Sample":
        if "Sample" in df_clr.columns:
            alt_name = "Sample_orig"
            idx = 1
            while alt_name in df_clr.columns:
                idx += 1
                alt_name = f"Sample_orig_{idx}"
            df_clr = df_clr.rename({"Sample": alt_name})
        df_clr = df_clr.rename({clr_sample_col: "Sample"})

    # Normalize join key dtype to String on both sides and deduplicate metadata
    df_clr = df_clr.with_columns(pl.col("Sample").cast(pl.String))
    df_metadata = df_metadata.with_columns(pl.col("Sample").cast(pl.String))
    dup_meta = (
        df_metadata.drop_nulls(subset=["Sample"])
        .group_by("Sample")
        .len()
        .filter(pl.col("len") > 1)
    )
    if dup_meta.height > 0:
        examples = dup_meta.sort("Sample").get_column("Sample").head(5).to_list()
        logger.warning(
            "Duplicate Sample ID(s) detected in GUI metadata (%d duplicated ID(s), examples: %s); "
            "keeping first occurrence so merged table stays 1:1.",
            dup_meta.height,
            examples,
        )
        df_metadata = df_metadata.unique(
            subset=["Sample"], keep="first", maintain_order=True
        )

    # Merge on "Sample"
    df_merged = df_clr.join(df_metadata, on="Sample", how="inner")

    # Extract column lists based on format
    metadata_cols = [col for col in df_metadata.columns if col != "Sample"]

    if format_type == "long":
        # For long format, feature_cols are categorical columns (Taxonomy, PGPT, etc.)
        feature_cols = [col for col in df_clr.columns
                       if col not in ["Sample", "Abundance", "abundance", "Count", "count", "Value", "value",
                                     "Total_PGPT_Abundance", "total_pgpt_abundance"]]
    else:
        # For wide format, feature_cols are all numeric columns except Sample
        feature_cols = [col for col in df_clr.columns if col != "Sample"]

    return df_merged, metadata_cols, feature_cols, format_type, is_clr

