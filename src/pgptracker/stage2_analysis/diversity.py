# src/pgptracker/stage2_analysis/diversity.py
import logging
import polars as pl
import numpy as np
import skbio
from skbio.stats.distance import DistanceMatrix
import skbio.diversity
import skbio.stats.distance
from scipy.spatial.distance import pdist, squareform
from typing import List, Literal, Dict, Any, Optional
from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)

# Define the literal type for Pylance/MyPy
AlphaMetric = Literal['observed_features', 'shannon', 'simpson', 'pielou_e']

def _prepare_skbio_counts(
    df_wide_N_D: pl.DataFrame, 
    id_col: str
) -> tuple[np.ndarray, List[str]]:
    """
    Converts N×D Polars DataFrame to (N, D) numpy array and sample IDs
    for skbio alpha diversity.
    """
    sample_ids = df_wide_N_D.get_column(id_col).to_list()
    counts_matrix = df_wide_N_D.drop(id_col).to_numpy()
    return counts_matrix, sample_ids

def _prepare_skbio_beta(
    df_wide: pl.DataFrame,
    id_col: str,
    orientation: Literal['N_D', 'D_N'] = 'N_D',
) -> tuple[np.ndarray, List[str]]:
    """
    Converts N×D (samples x features) or D×N (features x samples) DataFrame
    to the (N, D) numpy array and sample IDs required by skbio.
    """
    if id_col not in df_wide.columns:
        raise KeyError(f"ID column '{id_col}' not in DataFrame.")
    if orientation not in ('N_D', 'D_N'):
        raise ValueError(f"Invalid orientation '{orientation}'. Expected 'N_D' or 'D_N'.")

    if orientation == 'N_D':
        sample_ids = df_wide.get_column(id_col).to_list()
        matrix = df_wide.drop(id_col).to_numpy()
        return matrix, sample_ids

    # Explicit D×N (features x samples): transpose to N×D
    sample_ids = [c for c in df_wide.columns if c != id_col]
    matrix = df_wide.select(sample_ids).to_numpy().T
    return matrix, sample_ids

@profile_memory
def calculate_alpha_diversity(
    df_wide_N_D_raw: pl.DataFrame,
    sample_id_col: str,
    metrics: List[AlphaMetric]
) -> pl.DataFrame:
    """
    Calculates alpha diversity metrics from a raw N×D (samples × features) table.

    Args:
        df_wide_N_D_raw: N×D Polars DataFrame (samples × features) of RAW COUNTS.
        sample_id_col: Name of the sample ID column (e.g., "Sample").
        metrics: List of metrics to calculate (e.g., ['shannon', 'observed_features']).

    Returns:
        A long-format Polars DataFrame with [Sample, Metric, Value].
    """
    if df_wide_N_D_raw.height == 0:
        return pl.DataFrame(
            schema={"Sample": pl.String, "Metric": pl.String, "Value": pl.Float64}
        )

    counts_matrix, sample_ids = _prepare_skbio_counts(
        df_wide_N_D_raw, sample_id_col
    )
    finite_row_mask = (
        np.all(np.isfinite(counts_matrix), axis=1)
        if counts_matrix.size
        else np.array([], dtype=bool)
    )
    row_totals = np.sum(counts_matrix, axis=1) if counts_matrix.size else np.array([], dtype=np.float64)
    zero_mask = finite_row_mask & (row_totals <= 0)
    if np.any(~finite_row_mask):
        nf_samples = [str(sid) for sid, is_fin in zip(sample_ids, finite_row_mask) if not is_fin]
        logger.warning(
            "Detected %d sample(s) with non-finite (NaN/inf) counts in alpha diversity (examples: %s); "
            "shannon, simpson, and pielou_e will be recorded as None.",
            len(nf_samples),
            nf_samples[:5],
        )
    if np.any(zero_mask):
        zero_samples = [str(sid) for sid, is_zero in zip(sample_ids, zero_mask) if is_zero]
        preview = zero_samples[:5]
        logger.warning(
            "Detected %d all-zero sample(s) in alpha diversity (examples: %s); "
            "simpson and pielou_e will be recorded as None.",
            len(zero_samples),
            preview,
        )
    
    results_list = []
    for metric in metrics:
        # **BUG FIX**: Use np.log2 for Shannon, not np.log (base e)
        if metric == 'shannon':
            # skbio 'shannon' metric uses base e. np.log2(S) is H_max.
            # We must calculate it manually for log base 2.
            def shannon_log2(counts):
                freqs = counts / np.sum(counts)
                non_zero_freqs = freqs[freqs > 0]
                return float(-np.sum(non_zero_freqs * np.log2(non_zero_freqs)))
            
            values = [
                None if not is_fin else (shannon_log2(row) if np.sum(row) > 0 else 0.0)
                for row, is_fin in zip(counts_matrix, finite_row_mask)
            ]
        
        elif metric == 'pielou_e':
            # Pielou's Evenness J = H' / H_max = H_shannon / log2(S)
            def pielou(counts):
                S = (counts > 0).sum()
                if S < 2:
                    return None # Evenness is undefined for 1 feature
                
                freqs = counts / np.sum(counts)
                non_zero_freqs = freqs[freqs > 0]
                H = -np.sum(non_zero_freqs * np.log2(non_zero_freqs))
                H_max = np.log2(S)
                return float(H / H_max)
                
            values = [
                None if (not is_fin or is_zero or (val := pielou(row)) is None or not np.isfinite(val)) else float(val)
                for row, is_fin, is_zero in zip(counts_matrix, finite_row_mask, zero_mask)
            ]
        
        else:
            # Use skbio's built-in functions for 'observed_features' and 'simpson'
            # Note: skbio.shannon uses base e, so we implemented it manually.
            raw_values = skbio.diversity.alpha_diversity(
                metric, counts_matrix, ids=sample_ids
            ).to_list()
            if metric == 'simpson':
                values = [
                    None if (not is_fin or is_zero or v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
                    for v, is_fin, is_zero in zip(raw_values, finite_row_mask, zero_mask)
                ]
            else:
                values = raw_values
        
        for sample, value in zip(sample_ids, values):
            results_list.append({
                "Sample": str(sample),
                "Metric": str(metric),
                "Value": None if value is None else float(value),
            })

    return pl.DataFrame(
        results_list,
        schema={"Sample": pl.String, "Metric": pl.String, "Value": pl.Float64},
    )

@profile_memory
def calculate_beta_diversity(
    df_wide: pl.DataFrame,
    id_col: str,
    metric: Literal['braycurtis', 'jaccard', 'aitchison'],
    orientation: Literal['N_D', 'D_N'] = 'N_D',
) -> DistanceMatrix:
    """
    Calculates beta diversity from a wide DataFrame.
    
    Handles N×D (default) or explicit D×N inputs.
    - 'braycurtis', 'jaccard': Use N×D raw counts table.
    - 'aitchison': Use N×D CLR-transformed table.

    Args:
        df_wide: Polars DataFrame (N×D or D×N).
        id_col: Name of the ID column ('Sample' for N×D, 'Feature' for D×N).
        metric: Distance metric to use.
        orientation: Matrix orientation ('N_D' for samples x features, 'D_N' for features x samples).

    Returns:
        A skbio DistanceMatrix object.
    """
    matrix, sample_ids = _prepare_skbio_beta(df_wide, id_col, orientation=orientation)
    
    # --- BUG FIX START ---
    # `skbio.diversity.beta_diversity` CANNOT handle negative values (CLR data)
    # It assumes "counts", even for euclidean.
    if metric == 'aitchison':
        # Aitchison = Euclidean distance on CLR data (vectorized via pdist/squareform)
        if matrix.shape[0] <= 1:
            dist_mat = np.zeros((matrix.shape[0], matrix.shape[0]), dtype=np.float64)
        else:
            dist_mat = squareform(pdist(matrix, metric='euclidean'))
        dm = DistanceMatrix(dist_mat, ids=sample_ids)
    else:
        # Bray-Curtis and Jaccard work as they expect non-negative counts
        dm = skbio.diversity.beta_diversity(
            metric, matrix, ids=sample_ids
        )
    # --- BUG FIX END ---
    
    return dm

@profile_memory
def permanova_test(
    distance_matrix: DistanceMatrix,
    metadata: pl.DataFrame,
    sample_id_col: str,
    formula: str,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Performs a PERMANOVA test on a distance matrix and metadata.

    Args:
        distance_matrix: An skbio DistanceMatrix.
        metadata: A Polars DataFrame containing metadata.
        sample_id_col: The name of the sample ID column in the metadata.
        formula: The R-style formula (e.g., "~Group").
        seed: Optional random seed for deterministic permutations (default: 42).

    Returns:
        A dictionary of PERMANOVA results.
    """
    # Ensure metadata IDs match the distance matrix IDs and contain no duplicates
    metadata_cast = metadata.with_columns(pl.col(sample_id_col).cast(pl.String))
    dm_ids = set(distance_matrix.ids)
    md_ids = set(metadata_cast.get_column(sample_id_col).to_list())
    
    if not dm_ids.issubset(md_ids):
        missing_ids = dm_ids - md_ids
        raise ValueError(
            f"Metadata is missing SampleIDs that are in the "
            f"distance matrix: {missing_ids}"
        )

    md_matched = metadata_cast.filter(pl.col(sample_id_col).is_in(dm_ids))
    dup_meta = (
        md_matched.drop_nulls(subset=[sample_id_col])
        .group_by(sample_id_col)
        .len()
        .filter(pl.col("len") > 1)
    )
    if dup_meta.height > 0:
        examples = dup_meta.sort(sample_id_col).get_column(sample_id_col).head(5).to_list()
        raise ValueError(
            f"Duplicate sample IDs detected in metadata column '{sample_id_col}' "
            f"({dup_meta.height} duplicated ID(s), examples: {examples})."
        )
    
    # Filter and reorder metadata to match the distance matrix
    metadata_pd = (
        md_matched
        .to_pandas()
        .set_index(sample_id_col)
        # --- BUG FIX START ---
        # Must be list(ids), not tuple(ids), to avoid Pandas IndexingError
        .loc[list(distance_matrix.ids)]
        # --- BUG FIX END ---
    )

    group_col = formula.replace("~", "").strip()
    if group_col not in metadata_pd.columns:
        raise ValueError(f"Failed to run PERMANOVA: Column '{group_col}' not in DataFrame.")

    group_series = metadata_pd[group_col]
    if group_series.isna().any():
        raise ValueError(f"Failed to run PERMANOVA: Column '{group_col}' contains missing values.")

    # Compute exact deterministic Anderson (2001) PERMANOVA in single-threaded NumPy
    # (avoids OpenMP prange floating-point reduction jitter in skbio 0.7.4 Cython engine).
    d_sq = np.square(np.asarray(distance_matrix.data, dtype=np.float64))
    n_samples = d_sq.shape[0]
    unique_groups, codes = np.unique(group_series.to_numpy(), return_inverse=True)
    n_groups = int(unique_groups.size)
    if n_groups < 2 or n_groups == n_samples:
        raise ValueError(
            "Failed to run PERMANOVA: All values in the grouping vector are the same "
            "or all values are unique."
        )

    ss_total = float(np.sum(d_sq) / (2.0 * n_samples)) if n_samples > 0 else 0.0
    group_sizes = np.bincount(codes, minlength=n_groups).astype(np.float64)
    inv_group_sizes = 1.0 / group_sizes
    df_between = float(n_groups - 1)
    df_within = float(n_samples - n_groups)

    def _compute_ss_within(labels: np.ndarray) -> float:
        ss_w = 0.0
        for g_idx in range(n_groups):
            idx = np.flatnonzero(labels == g_idx)
            if idx.size > 0:
                ss_w += float(np.sum(d_sq[np.ix_(idx, idx)]) * (0.5 * inv_group_sizes[g_idx]))
        return ss_w

    def _pseudo_f(ss_w: float) -> float:
        ss_b = ss_total - ss_w
        if ss_w <= 0.0:
            return float("inf") if ss_b > 0.0 else 0.0
        return float((ss_b / df_between) / (ss_w / df_within))

    ss_within = _compute_ss_within(codes)
    ss_between = ss_total - ss_within
    test_stat = _pseudo_f(ss_within)
    if ss_total > 0.0:
        r_squared = float(np.clip(ss_between / ss_total, 0.0, 1.0))
    else:
        r_squared = 0.0

    permutations = 999
    rng = np.random.default_rng(seed)
    exceed_count = 0
    for _ in range(permutations):
        perm_codes = rng.permutation(codes)
        perm_stat = _pseudo_f(_compute_ss_within(perm_codes))
        if perm_stat >= test_stat:
            exceed_count += 1
    p_value = float((exceed_count + 1) / (permutations + 1))

    # Cast numpy scalars to native Python types for clean serialization
    return {
        'method': 'PERMANOVA',
        'formula': str(formula),
        'p_value': p_value,
        'test_statistic': test_stat,
        'r_squared': r_squared,
        'permutations': permutations,
        'seed': int(seed) if seed is not None else None,
    }