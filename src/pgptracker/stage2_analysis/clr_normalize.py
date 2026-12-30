# clr_normalize.py

from skbio.stats.composition import clr, multi_replace
from scipy import sparse
import polars as pl
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
import shutil
import gc
from pgptracker.utils.profiling_tools.profiler import profile_memory
from pgptracker.utils.validator import count_leading_comment_rows

logger = logging.getLogger(__name__)

VALID_CLR_METHODS = ("multiplicative", "rclr")
_DEFAULT_NULL_VALUES = ["NA", "nan", "NaN", "null", ""]


def _read_csv_with_string_cols(
    path: Path,
    string_cols: List[str],
    float_cols: Optional[List[str]] = None,
) -> pl.DataFrame:
    """Read a TSV while forcing ``pl.String`` dtype on matching ID columns (and optional ``pl.Float64`` cols)."""
    skip_rows = count_leading_comment_rows(path)
    header_cols = pl.read_csv(
        path,
        separator="\t",
        skip_rows=skip_rows,
        comment_prefix=None,
        n_rows=0,
    ).columns
    overrides: Dict[str, pl.DataType] = {c: pl.String for c in string_cols if c in header_cols}
    if float_cols:
        for c in float_cols:
            if c in header_cols and c not in overrides:
                overrides[c] = pl.Float64
    return pl.read_csv(
        path,
        separator="\t",
        skip_rows=skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=_DEFAULT_NULL_VALUES,
        try_parse_dates=False,
        schema_overrides=overrides or None,
    )


def read_wide_numeric_tsv(path: Path, id_col: str = "Sample") -> pl.DataFrame:
    """Read a wide numeric TSV with ``id_col`` as ``pl.String`` and all other columns as ``pl.Float64``."""
    skip_rows = count_leading_comment_rows(path)
    header_cols = pl.read_csv(
        path,
        separator="\t",
        skip_rows=skip_rows,
        comment_prefix=None,
        n_rows=0,
    ).columns
    overrides: Dict[str, pl.DataType] = {
        c: (pl.String if c == id_col else pl.Float64) for c in header_cols
    }
    return pl.read_csv(
        path,
        separator="\t",
        skip_rows=skip_rows,
        comment_prefix=None,
        null_values=_DEFAULT_NULL_VALUES,
        try_parse_dates=False,
        schema_overrides=overrides or None,
    )


def _validate_clr_method(clr_method: str) -> str:
    """Validate and return the normalized CLR method name."""
    if clr_method not in VALID_CLR_METHODS:
        raise ValueError(
            f"Invalid 'clr_method': '{clr_method}'. Must be one of {list(VALID_CLR_METHODS)}."
        )
    return clr_method


def _rclr_dense_matrix(abundance_matrix: np.ndarray) -> np.ndarray:
    """
    Compute robust Centered Log-Ratio (rCLR) row-wise over strictly positive
    entries per sample, leaving zero/non-positive entries at 0.0.
    """
    mat = np.asarray(abundance_matrix, dtype=np.float64)
    n_samples, n_features = mat.shape
    out = np.zeros((n_samples, n_features), dtype=np.float64)
    if n_samples == 0 or n_features <= 1:
        return out

    for i in range(n_samples):
        row = mat[i]
        pos_mask = row > 0.0
        if np.any(pos_mask):
            log_pos = np.log(row[pos_mask])
            out[i, pos_mask] = log_pos - float(np.mean(log_pos))
    return out


@profile_memory
def apply_clr(
    input_path: Path,
    input_format: str,
    output_dir: Path,
    base_name: str,
    export_sparcc_format: bool = False,
    keep_feature_cols_separate: bool = False,
    
    # --- Explicit params for 'long' format ---
    long_sample_col: str = "Sample",
    long_value_col: str = "Total_PGPT_Abundance",
    
    # --- Explicit params for 'wide' format  ---
    wide_orientation: str = "D_N",
    wide_id_col: str = "Lv3",

    # --- CLR method selection ---
    clr_method: str = "multiplicative",

) -> Dict[str, Path]:
    """
    Reads an input file, applies Centered Log-Ratio (CLR) transformation,
    and exports standardized multi-format outputs for downstream analyses.

    This script relies on explicit parameters, not heuristics, to determine
    data orientation and column roles.

    Args:
        input_path: Path to the raw input abundance table
        input_format: Must be one of ['long', 'stratified', 'wide', 'unstratified']
        output_dir: Directory to save output files
        base_name: Original filename for output naming
        export_sparcc_format: If True, exports raw_wide_D_N for SparCC
        keep_feature_cols_separate: If True, exports clr_wide_D_N_split for Tensor
        
        long_sample_col: For 'long' format, the name of the sample column.
        long_value_col: For 'long' format, the name of the abundance column.
        
        wide_orientation: For 'wide' format, the orientation ('D_N' or 'N_D').
        wide_id_col: For 'wide' format, the name of the ID column
                     (e.g., 'Lv3' for D_N, 'Sample' for N_D).

    Returns:
        Dictionary mapping format names to Path objects
    """
    clr_method = _validate_clr_method(clr_method)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths: Dict[str, Path] = {}
    
    if input_format in ('long', 'stratified'):
        # --- Case 1: Long Input (Sparse COO -> CSR + streaming export) ---
        raw_long_path = output_dir / f"raw_long_{base_name}.tsv"
        shutil.copyfile(input_path, raw_long_path)
        output_paths['raw_long'] = raw_long_path
        
        skip_rows_long = count_leading_comment_rows(input_path)
        long_header = pl.read_csv(
            input_path,
            separator="\t",
            skip_rows=skip_rows_long,
            comment_prefix=None,
            n_rows=0,
        ).columns
        long_str_cols = [c for c in long_header if c != long_value_col]
        long_float_cols = [long_value_col] if long_value_col in long_header else None
        df_long = _read_csv_with_string_cols(
            input_path,
            long_str_cols,
            float_cols=long_float_cols,
        )
        
        # Combine feature columns (e.g., Family, Lv3) into 'FeatureID'
        df_long_combined = _combine_feature_columns(
            df_long, 
            sample_col=long_sample_col, 
            value_col=long_value_col)
        del df_long  # Free memory
        
        # Build sparse N×D CSR matrix (sums duplicates and drops explicit zeros)
        csr_matrix, sample_ids, feature_names = _long_to_sparse_csr(
            df_long_combined,
            sample_col=long_sample_col,
            value_col=long_value_col,
        )
        del df_long_combined  # Free memory
        gc.collect()

        output_paths.update(
            _process_and_export_sparse_N_D(
                csr_matrix=csr_matrix,
                sample_ids=sample_ids,
                feature_names=feature_names,
                output_dir=output_dir,
                base_name=base_name,
                export_sparcc_format=export_sparcc_format,
                keep_feature_cols_separate=keep_feature_cols_separate,
                clr_method=clr_method,
            )
        )
        del csr_matrix
        gc.collect()
        return output_paths

    elif input_format in ('wide', 'unstratified'):
        # --- Case 2: Wide Input (Deterministico) ---
        df_wide = _read_csv_with_string_cols(input_path, [wide_id_col, "Sample", "#SampleID"])

        # Identify ID col for sanitization
        target_id_col = wide_id_col
        
        # If the ID columns exists, we remove '|' to avoid errors in Tensor split
        if target_id_col in df_wide.columns and wide_orientation == "D_N":
            df_wide = df_wide.with_columns(
                pl.col(target_id_col)
                .cast(pl.String)
                .str.replace_all("|", "_", literal=True)
            )
        
        if wide_orientation == "D_N":
            # Input is D×N (e.g., 'Lv3' | S1 | S2)
            # Transpose to N×D (e.g., 'Sample' | Feat1 | Feat2)
            df_wide_N_D = _transpose_D_N_to_N_D(df_wide, id_col_name=wide_id_col)
            
        elif wide_orientation == "N_D":
            # Input is already N×D (e.g., 'Sample' | Feat1 | Feat2)
            # Rename ID col to 'Sample' for consistency
            if wide_id_col != "Sample":
                df_wide_N_D = df_wide.rename({wide_id_col: "Sample"})
            else:
                df_wide_N_D = df_wide
            if "Sample" in df_wide_N_D.columns:
                df_wide_N_D = df_wide_N_D.with_columns(pl.col("Sample").cast(pl.String))
            if keep_feature_cols_separate:
                existing_cols = set(df_wide_N_D.columns)
                used_names = set(existing_cols)
                rename_feats: Dict[str, str] = {}
                for c in df_wide_N_D.columns:
                    if c != "Sample" and "|" in c:
                        base_new = c.replace("|", "_")
                        candidate = base_new
                        suffix_idx = 1
                        while candidate in used_names:
                            candidate = f"{base_new}_dup{suffix_idx}"
                            suffix_idx += 1
                        if candidate != base_new:
                            logger.warning(
                                "Sanitized header collision '%s' -> '%s' (target '%s' already exists).",
                                c,
                                candidate,
                                base_new,
                            )
                        rename_feats[c] = candidate
                        used_names.add(candidate)
                if rename_feats:
                    logger.warning(
                        "Replaced literal '|' in %d wide N_D feature header(s) before split export.",
                        len(rename_feats),
                    )
                    df_wide_N_D = df_wide_N_D.rename(rename_feats)
            
        else:
            raise ValueError(
                f"Invalid 'wide_orientation': {wide_orientation}. "
                f"Must be 'D_N' or 'N_D'." )
        
        del df_wide # Free memory
        gc.collect()
        
    else:
        raise ValueError(
            f"Invalid format: '{input_format}'. "
            f"Must be one of ['long', 'stratified', 'wide', 'unstratified']")
    
    # --- Process and Export N×D Data ---
    output_paths.update(
        _process_and_export_N_D(
            df_wide_N_D=df_wide_N_D,
            output_dir=output_dir,
            base_name=base_name,
            export_sparcc_format=export_sparcc_format,
            keep_feature_cols_separate=keep_feature_cols_separate,
            clr_method=clr_method,
        )
    )
    
    del df_wide_N_D  # Free memory
    gc.collect()
        
    return output_paths

@profile_memory
def _process_and_export_N_D(
    df_wide_N_D: pl.DataFrame,
    output_dir: Path,
    base_name: str,
    export_sparcc_format: bool,
    keep_feature_cols_separate: bool,
    clr_method: str = "multiplicative",
) -> Dict[str, Path]:
    """
    Handles all processing (CLR) and exporting from the N×D table.
    This function is extracted to avoid duplicating logic.
    """
    output_paths: Dict[str, Path] = {}
    
    # 1. Save raw_wide_N_D
    raw_wide_N_D_path = output_dir / f"raw_wide_N_D_{base_name}.tsv"
    df_wide_N_D.write_csv(raw_wide_N_D_path, separator="\t")
    output_paths['raw_wide_N_D'] = raw_wide_N_D_path
    
    # 2. Apply CLR to N×D
    df_clr_wide_N_D = _clr_wide_N_D(df_wide_N_D, clr_method=clr_method)
    
    # 3. Save clr_wide_N_D
    clr_wide_N_D_path = output_dir / f"clr_wide_N_D_{base_name}.tsv"
    df_clr_wide_N_D.write_csv(clr_wide_N_D_path, separator="\t")
    output_paths['clr_wide_N_D'] = clr_wide_N_D_path
    
    # 4. Optional: Split CLR table for Tensor Decomposition
    if keep_feature_cols_separate:
        df_clr_split_D_N = _create_D_N_split_table(df_clr_wide_N_D)
        
        clr_split_path = output_dir / f"clr_wide_D_N_split_{base_name}.tsv"
        df_clr_split_D_N.write_csv(clr_split_path, separator="\t")
        output_paths['clr_wide_D_N_split'] = clr_split_path
        
        del df_clr_split_D_N  # Free memory
    
    # 5. Optional: Transpose raw table to D×N for SparCC
    if export_sparcc_format:
        df_wide_D_N = _transpose_N_D_to_D_N(df_wide_N_D)
        
        raw_wide_D_N_path = output_dir / f"raw_wide_D_N_{base_name}.tsv"
        df_wide_D_N.write_csv(raw_wide_D_N_path, separator="\t")
        output_paths['raw_wide_D_N'] = raw_wide_D_N_path
        
        del df_wide_D_N  # Free memory

    del df_clr_wide_N_D  # Free memory
    gc.collect()
    
    return output_paths

@profile_memory
def _combine_feature_columns(
    df: pl.DataFrame,
    sample_col: str,
    value_col: str
) -> pl.DataFrame:
    """
    Combines all columns that are NOT sample_col or value_col into 'FeatureID'.

    Args:
        df: Input long-format DataFrame
        sample_col: Name of the sample column
        value_col: Name of the value/abundance column

    Returns:
        DataFrame with 'FeatureID', sample_col, and value_col.

    Example:
        Input: (sample_col='Sample', value_col='Abundance')
            Family | Lv3      | Sample | Abundance
            -------|----------|--------|-----------
            Fam1   | NITROGEN | S1     | 10
            Fam1   | NITROGEN | S2     | 5
        
        Output:
            FeatureID     | Sample | Abundance
            --------------|--------|-----------
            Fam1|NITROGEN | S1     | 10
            Fam1|NITROGEN | S2     | 5
    """
    feature_cols = [c for c in df.columns if c not in [sample_col, value_col]]
    
    if len(feature_cols) == 0:
        raise ValueError(
            f"No feature columns found. Input columns: {df.columns}. "
            f"Expected columns other than '{sample_col}' and '{value_col}'.")
    
    if len(feature_cols) == 1:
        # Already single column, just rename
        return df.rename({feature_cols[0]: 'FeatureID'})
    
    # Remove any '|' characters in feature columns to avoid confusion and replace with '_'
    df = df.with_columns([
        pl.col(c).cast(pl.String).fill_null("Unclassified").str.replace_all("|", "_", literal=True)
        for c in feature_cols
    ])
    
    # Multiple feature columns - combine with '|' separator
    df = df.with_columns(
        pl.concat_str(feature_cols, separator='|').alias('FeatureID'))
    
    # Keep only FeatureID, Sample, Value
    return df.select(['FeatureID', sample_col, value_col])

@profile_memory
def _long_to_sparse_csr(
    df: pl.DataFrame,
    sample_col: str,
    value_col: str,
) -> Tuple[sparse.csr_matrix, List[str], List[str]]:
    """
    Converts long-format DataFrame ('FeatureID', sample_col, value_col) into a
    scipy.sparse.csr_matrix of shape (N_samples, D_features).

    Always calls `csr.sum_duplicates()` and `csr.eliminate_zeros()` before
    returning so duplicate (Sample, FeatureID) entries are summed and explicit
    zeros do not inflate `csr.nnz` / prevalence counts.
    """
    if df.height == 0:
        return sparse.csr_matrix((0, 0), dtype=np.float64), [], []

    samples = df.get_column(sample_col).cast(pl.String).unique(maintain_order=True).to_list()
    features = df.get_column("FeatureID").cast(pl.String).unique(maintain_order=True).to_list()

    sample_map = pl.DataFrame({
        sample_col: samples,
        "_row_idx": np.arange(len(samples), dtype=np.int64),
    })
    feature_map = pl.DataFrame({
        "FeatureID": features,
        "_col_idx": np.arange(len(features), dtype=np.int64),
    })

    indexed = (
        df.select([
            pl.col(sample_col).cast(pl.String),
            pl.col("FeatureID").cast(pl.String),
            pl.col(value_col).cast(pl.Float64),
        ])
        .join(sample_map, on=sample_col, how="left")
        .join(feature_map, on="FeatureID", how="left")
    )

    rows = indexed.get_column("_row_idx").to_numpy()
    cols = indexed.get_column("_col_idx").to_numpy()
    vals = indexed.get_column(value_col).fill_null(0.0).fill_nan(0.0).to_numpy()

    coo = sparse.coo_matrix(
        (vals, (rows, cols)),
        shape=(len(samples), len(features)),
        dtype=np.float64,
    )
    csr = coo.tocsr()
    csr.sum_duplicates()
    csr.eliminate_zeros()

    return csr, samples, features


def _sparse_feature_prevalence(csr_matrix: sparse.csr_matrix) -> np.ndarray:
    """
    Computes per-feature prevalence (fraction of non-zero samples) from a CSR matrix.
    Assumes `csr_matrix.sum_duplicates()` and `csr_matrix.eliminate_zeros()` were called.
    """
    n_samples = csr_matrix.shape[0]
    if n_samples == 0:
        return np.array([], dtype=np.float64)
    return csr_matrix.getnnz(axis=0).astype(np.float64) / float(n_samples)


def _format_tsv_line(label: str, values: np.ndarray) -> str:
    """Format a row identifier and 1D numeric array as a single TSV line."""
    if values.size == 0:
        return f"{label}\n"
    return label + "\t" + "\t".join(f"{v:.15g}" for v in values) + "\n"


def _write_tsv_header(fh, lead_cols: List[str], trailing_cols: List[str]) -> None:
    """Write a tab-separated header line from leading and trailing column names."""
    fh.write("\t".join(lead_cols + trailing_cols) + "\n")


def _stream_csr_N_D_tsv(
    csr_matrix: sparse.csr_matrix,
    sample_ids: List[str],
    feature_names: List[str],
    output_path: Path,
) -> None:
    """Streams an N×D CSR matrix row-by-row to a TSV file using a 1D row buffer."""
    n_samples, n_features = csr_matrix.shape
    row_buf = np.zeros(n_features, dtype=np.float64)

    with open(output_path, "w", encoding="utf-8") as fh:
        _write_tsv_header(fh, ["Sample"], feature_names)
        for i in range(n_samples):
            row_buf.fill(0.0)
            start, end = csr_matrix.indptr[i], csr_matrix.indptr[i + 1]
            if start < end:
                row_buf[csr_matrix.indices[start:end]] = csr_matrix.data[start:end]
            fh.write(_format_tsv_line(sample_ids[i], row_buf))


def _stream_csc_D_N_tsv(
    csr_matrix: sparse.csr_matrix,
    sample_ids: List[str],
    feature_names: List[str],
    output_path: Path,
) -> None:
    """Streams a transposed D×N raw abundance TSV directly from CSC format."""
    csc = csr_matrix.tocsc()
    n_samples, n_features = csc.shape
    col_buf = np.zeros(n_samples, dtype=np.float64)

    with open(output_path, "w", encoding="utf-8") as fh:
        _write_tsv_header(fh, ["FeatureID"], sample_ids)
        for j in range(n_features):
            col_buf.fill(0.0)
            start, end = csc.indptr[j], csc.indptr[j + 1]
            if start < end:
                col_buf[csc.indices[start:end]] = csc.data[start:end]
            fh.write(_format_tsv_line(feature_names[j], col_buf))


def _validate_split_features(feature_names: List[str]) -> Tuple[bool, List[List[str]]]:
    """Validate and normalize pipe-delimited FeatureIDs to a uniform level count."""
    has_pipe = any("|" in f for f in feature_names)
    if not has_pipe or not feature_names:
        return False, []
    split_parts = [f.split("|") for f in feature_names]
    split_lengths = sorted({len(p) for p in split_parts})
    if len(split_lengths) > 1:
        min_levels = split_lengths[0]
        if min_levels == 1:
            logger.warning(
                "Detected mixed single-level and pipe-containing FeatureIDs (part counts=%s); "
                "keeping FeatureID unsplit in D_N split output.",
                split_lengths,
            )
            return False, []
        logger.warning(
            "Detected inconsistent '|' counts in FeatureIDs (part counts=%s); "
            "normalizing to %d levels by replacing extra internal '|' in the leftmost field with '_'.",
            split_lengths,
            min_levels,
        )
        normalized_parts: List[List[str]] = []
        for feat in feature_names:
            parts = feat.rsplit("|", min_levels - 1)
            parts[0] = parts[0].replace("|", "_")
            normalized_parts.append(parts)
        return True, normalized_parts
    return True, split_parts


def _stream_clr_N_D_tsv(
    csr_matrix: sparse.csr_matrix,
    sample_ids: List[str],
    feature_names: List[str],
    output_path: Path,
    keep_clr_matrix: bool = False,
    clr_method: str = "multiplicative",
) -> Optional[np.ndarray]:
    """
    Compute CLR (multiplicative replacement or rCLR) row-by-row from a canonical
    CSR matrix and stream to ``clr_wide_N_D``.

    Returns the dense N×D CLR array only when ``keep_clr_matrix=True`` (for
    subsequent D×N split export); otherwise returns None to keep peak RAM minimal.
    """
    clr_method = _validate_clr_method(clr_method)
    n_samples, n_features = csr_matrix.shape
    row_buf = np.zeros(n_features, dtype=np.float64)
    clr_buf = (
        np.zeros((n_samples, n_features), dtype=np.float64)
        if keep_clr_matrix and n_samples > 0 and n_features > 0
        else None
    )

    with open(output_path, "w", encoding="utf-8") as fh:
        _write_tsv_header(fh, ["Sample"], feature_names)
        for i in range(n_samples):
            start, end = csr_matrix.indptr[i], csr_matrix.indptr[i + 1]
            if n_features > 1 and start < end:
                row_buf.fill(0.0)
                if clr_method == "rclr":
                    row_vals = csr_matrix.data[start:end]
                    row_cols = csr_matrix.indices[start:end]
                    pos_mask = row_vals > 0.0
                    if np.any(pos_mask):
                        log_pos = np.log(row_vals[pos_mask])
                        row_buf[row_cols[pos_mask]] = log_pos - float(np.mean(log_pos))
                    clr_row = row_buf
                else:
                    row_buf[csr_matrix.indices[start:end]] = csr_matrix.data[start:end]
                    clr_row = clr(multi_replace(row_buf))
            else:
                row_buf.fill(0.0)
                clr_row = row_buf

            if clr_buf is not None:
                clr_buf[i, :] = clr_row
            fh.write(_format_tsv_line(sample_ids[i], clr_row))

    return clr_buf


def _stream_clr_split_D_N_tsv(
    clr_buf: Optional[np.ndarray],
    sample_ids: List[str],
    feature_names: List[str],
    has_pipe: bool,
    split_parts: List[List[str]],
    output_path: Path,
) -> None:
    """Stream the transposed D×N CLR table with split feature level columns."""
    with open(output_path, "w", encoding="utf-8") as fh:
        if clr_buf is None or not feature_names or not sample_ids:
            return
        if has_pipe:
            level_cols = [f"Feature_Level_{k + 1}" for k in range(len(split_parts[0]))]
            _write_tsv_header(fh, level_cols, sample_ids)
            for j in range(len(feature_names)):
                fh.write(_format_tsv_line("\t".join(split_parts[j]), clr_buf[:, j]))
        else:
            _write_tsv_header(fh, ["FeatureID"], sample_ids)
            for j, feat in enumerate(feature_names):
                fh.write(_format_tsv_line(feat, clr_buf[:, j]))


@profile_memory
def _process_and_export_sparse_N_D(
    csr_matrix: sparse.csr_matrix,
    sample_ids: List[str],
    feature_names: List[str],
    output_dir: Path,
    base_name: str,
    export_sparcc_format: bool,
    keep_feature_cols_separate: bool,
    clr_method: str = "multiplicative",
) -> Dict[str, Path]:
    """
    Processes a canonical N×D CSR matrix (produced by ``_long_to_sparse_csr``),
    computes CLR row-by-row, and streams all requested TSV outputs to disk.
    """
    clr_method = _validate_clr_method(clr_method)
    output_paths: Dict[str, Path] = {}

    # Validate split consistency early if keep_feature_cols_separate is requested
    has_pipe, split_parts = (
        _validate_split_features(feature_names)
        if keep_feature_cols_separate
        else (False, [])
    )

    # 1. Stream raw_wide_N_D directly from CSR
    raw_wide_N_D_path = output_dir / f"raw_wide_N_D_{base_name}.tsv"
    _stream_csr_N_D_tsv(csr_matrix, sample_ids, feature_names, raw_wide_N_D_path)
    output_paths['raw_wide_N_D'] = raw_wide_N_D_path

    # 2. Stream clr_wide_N_D (retaining dense CLR buffer only if split D×N is requested)
    clr_wide_N_D_path = output_dir / f"clr_wide_N_D_{base_name}.tsv"
    clr_buf = _stream_clr_N_D_tsv(
        csr_matrix,
        sample_ids,
        feature_names,
        clr_wide_N_D_path,
        keep_clr_matrix=keep_feature_cols_separate,
        clr_method=clr_method,
    )
    output_paths['clr_wide_N_D'] = clr_wide_N_D_path

    # 3. Optional: Stream clr_wide_D_N_split for Tensor Decomposition
    if keep_feature_cols_separate:
        clr_split_path = output_dir / f"clr_wide_D_N_split_{base_name}.tsv"
        _stream_clr_split_D_N_tsv(
            clr_buf, sample_ids, feature_names, has_pipe, split_parts, clr_split_path
        )
        output_paths['clr_wide_D_N_split'] = clr_split_path

    if clr_buf is not None:
        del clr_buf
        gc.collect()

    # 4. Optional: Stream raw_wide_D_N directly from CSC for SparCC
    if export_sparcc_format:
        raw_wide_D_N_path = output_dir / f"raw_wide_D_N_{base_name}.tsv"
        _stream_csc_D_N_tsv(csr_matrix, sample_ids, feature_names, raw_wide_D_N_path)
        output_paths['raw_wide_D_N'] = raw_wide_D_N_path

    gc.collect()
    return output_paths


@profile_memory
def _pivot_long_to_wide_N_D(
    df: pl.DataFrame,
    sample_col: str,
    value_col: str
) -> pl.DataFrame:
    """
    Pivots long format to wide N×D (samples × features) via sparse CSR.

    Args:
        df: Long-format DataFrame with 'FeatureID', sample_col, value_col
        sample_col: Name of the sample column
        value_col: Name of the value/abundance column

    Returns:
        Pivoted N×D DataFrame.
    """
    csr_matrix, sample_ids, feature_names = _long_to_sparse_csr(
        df, sample_col=sample_col, value_col=value_col
    )
    if not sample_ids:
        return pl.DataFrame({"Sample": pl.Series([], dtype=pl.String)})

    dense_data = csr_matrix.toarray()
    df_wide = pl.DataFrame(data=dense_data, schema=feature_names, orient="row")
    df_wide = df_wide.insert_column(0, pl.Series("Sample", sample_ids))
    return df_wide

@profile_memory
def _transpose_D_N_to_N_D(df: pl.DataFrame, id_col_name: str) -> pl.DataFrame:
    """
    Transposes D×N (features × samples) to N×D (samples × features).
    VALIDATION: Ensures all non-ID columns are numeric.

    Args:
        df: DataFrame in D×N format
        id_col_name: The name of the column holding feature IDs (e.g., "Lv3")

    Returns:
        Transposed N×D DataFrame with "Sample" as the first column.

    Example:
        Input (D×N): (id_col_name='FeatureID')
            FeatureID | S1 | S2
            ----------|----|----
            Feat1     | 10 | 5
            Feat2     | 15 | 20
        
        Output (N×D):
            Sample | Feat1 | Feat2
            -------|-------|-------
            S1     | 10    | 15
            S2     | 5     | 20
    """
    if id_col_name not in df.columns:
        raise ValueError(
            f"ID column '{id_col_name}' not found in wide (D_N) table. "
            f"Available columns: {df.columns}"
        )
        
    # Sample names are the column headers
    sample_names = [c for c in df.columns if c != id_col_name]
    
    # --- VALIDATION (Fix 1) ---
    # Ensure all detected sample columns are actually numeric
    non_numeric_samples = [c for c in sample_names if not df[c].dtype.is_numeric()]
    if non_numeric_samples:
        raise ValueError(
            f"Non-numeric metadata columns found in D×N table: {non_numeric_samples}. "
            f"Only the ID column ('{id_col_name}') and numeric sample columns are allowed.")
    # --- End Validation ---
    
    # Feature names are the values in the ID column
    feature_names = df.select(id_col_name).to_series().to_list()
    
    # Extract numeric data
    numeric_data = df.select(sample_names).to_numpy()
    
    # Transpose: (D, N) → (N, D)
    transposed_data = numeric_data.T
    
    # Create N×D DataFrame
    df_N_D = pl.DataFrame(
        data=transposed_data,
        schema=feature_names,
        orient="row"
    )
    
    # Add Sample column
    df_N_D = df_N_D.insert_column(0, pl.Series("Sample", sample_names))
    
    return df_N_D

@profile_memory
def _clr_wide_N_D(df: pl.DataFrame, clr_method: str = "multiplicative") -> pl.DataFrame:
    """
    Applies CLR transformation (multiplicative zero-replacement or rCLR) to
    wide N×D format (samples × features).
    Assumes first non-numeric column is the ID column (e.g., 'Sample').

    Args:
        df: DataFrame in N×D format (samples × features)
        clr_method: ``"multiplicative"`` (default, skbio ``multi_replace`` + ``clr``)
            or ``"rclr"`` (robust CLR over strictly positive entries per sample,
            keeping zeros at ``0.0``).

    Returns:
        CLR-transformed N×D DataFrame
    """
    clr_method = _validate_clr_method(clr_method)
    numeric_cols = [c for c in df.columns if df[c].dtype.is_numeric()]
    numeric_set = set(numeric_cols)
    id_cols = [c for c in df.columns if c not in numeric_set]
    
    if not id_cols:
        raise ValueError("No ID column (e.g., 'Sample') found in N×D table.")
    
    if not numeric_cols:
        return df # No data to transform
    
    # Extract numeric data: (N_samples, D_features)
    abundance_matrix = df.select(numeric_cols).to_numpy()
    N, D = abundance_matrix.shape
    
    if N == 0:
        return df
    
    # Apply CLR row-wise (axis=1)
    if clr_method == "rclr":
        clr_matrix = _rclr_dense_matrix(abundance_matrix)
    else:
        clr_matrix = np.zeros_like(abundance_matrix, dtype=float)
        # Guard rail: skbio.clr fails if D=1
        if D > 1:
            # Guard rail: skbio.multi_replace fails on all-zero rows
            valid_rows_mask = np.any(abundance_matrix != 0, axis=1)
            
            if np.any(valid_rows_mask):
                valid_abundance_matrix = abundance_matrix[valid_rows_mask]
                
                # multi_replace handles 0s by replacing them with a small delta
                filled_matrix = multi_replace(valid_abundance_matrix)
                
                # clr applies transformation
                valid_clr_matrix = clr(filled_matrix)
                clr_matrix[valid_rows_mask] = valid_clr_matrix
    
    # Reconstruct DataFrame
    clr_df = pl.DataFrame(
        data=clr_matrix,
        schema=numeric_cols,
        orient="row")
    
    return pl.concat([df.select(id_cols), clr_df], how='horizontal')

@profile_memory
def _transpose_N_D_to_D_N(df: pl.DataFrame) -> pl.DataFrame:
    """
    Transposes N×D (samples × features) to D×N (features × samples).
    Assumes the first non-numeric column is 'Sample'.
    NOTE: This function assumes 'Sample' column values are unique,
    which is guaranteed if the N×D table was created by _pivot_long_to_wide_N_D.

    Args:
        df: DataFrame in N×D format

    Returns:
        Transposed D×N DataFrame

    Example:
        Input (N×D):
            Sample | Feat1 | Feat2
            -------|-------|-------
            S1     | 10    | 15
            S2     | 5     | 20
        
        Output (D×N):
            FeatureID | S1 | S2
            ----------|----|----
            Feat1     | 10 | 5
            Feat2     | 15 | 20
    """
    numeric_cols = [c for c in df.columns if df[c].dtype.is_numeric()]
    numeric_set = set(numeric_cols)
    id_cols = [c for c in df.columns if c not in numeric_set]

    if not id_cols:
        raise ValueError("No ID column (e.g., 'Sample') found in N×D table.")
        
    id_col = id_cols[0] # Use the first ID column
    
    # Extract sample IDs (from 'Sample' column values) and feature names (column headers)
    sample_ids = df.select(id_col).to_series().to_list()
    feature_names = numeric_cols
    
    # Extract numeric data
    numeric_data = df.select(numeric_cols).to_numpy()
    
    # Transpose: (N, D) → (D, N)
    transposed_data = numeric_data.T
    
    # Create D×N DataFrame
    df_D_N = pl.DataFrame(
        data=transposed_data,
        schema=sample_ids,
        orient="row" )
    
    # Add FeatureID column
    df_D_N = df_D_N.insert_column(0, pl.Series("FeatureID", feature_names))
    
    return df_D_N

@profile_memory
def _create_D_N_split_table(df_N_D: pl.DataFrame) -> pl.DataFrame:
    """
    Creates D×N table with split feature columns for Tensor Decomposition.
    VALIDATION: Ensures all FeatureIDs have a consistent number of split levels.

    Args:
        df_N_D: An N×D DataFrame (e.g., the CLR-transformed table)

    Returns:
        A D×N DataFrame with 'FeatureID' split into 'Feature_Level_...'

    Example:
        Input (N×D):
            Sample | Fam1|NITROGEN | Fam2|PHOSPHATE
            -------|---------------|---------------
            S1     | -0.22         | 0.22
            S2     | -0.69         | 0.69
        
        Output (D×N Split):
            Feature_Level_1 | Feature_Level_2 | S1    | S2
            ----------------|-----------------|-------|-------
            Fam1            | NITROGEN        | -0.22 | -0.69
            Fam2            | PHOSPHATE       | 0.22  | 0.69
    """
    # 1. Transpose N×D -> D×N
    df_D_N = _transpose_N_D_to_D_N(df_N_D)
    
    if df_D_N.height == 0:
        return pl.DataFrame() # Return empty if no data
    
    feature_ids = df_D_N.get_column("FeatureID")
        
    # 2. Check if splitting is needed
    if not feature_ids.str.contains(r"\|").any():
        # No separator found, return the D_N table as-is
        return df_D_N

    # 3. --- VALIDATION (Fix 2) ---
    # Check that all features have the same number of levels
    split_lengths = feature_ids.str.split("|").list.len().unique()
    
    if split_lengths.len() > 1:
        raise ValueError(
            f"Inconsistent FeatureID levels detected. "
            f"Found features with {split_lengths.to_list()} parts. "
            f"All features must have the same number of '|' separators."
        )
    # --- End Validation ---
    n_levels = split_lengths[0]
    level_cols = [f"Feature_Level_{i+1}" for i in range(n_levels)]

    # 4. Split the 'FeatureID' column
    df_split = df_D_N.with_columns(
        pl.col("FeatureID").str.split("|").alias("_split_features"))

    # 5. Create new feature level columns
    for i in range(n_levels):
        df_split = df_split.with_columns(
            pl.col("_split_features").list.get(i).alias(level_cols[i]) )
    
    # 6. Select final columns in order
    sample_cols = [c for c in df_D_N.columns if c != "FeatureID"]
    df_final = df_split.select(level_cols + sample_cols)
    
    return df_final