# src/pgptracker/stage2_analysis/statistics.py
import polars as pl
import numpy as np
import scipy.stats as ss
from typing import List, Tuple
from statsmodels.stats.multitest import multipletests
from pgptracker.utils.profiling_tools.profiler import profile_memory


def _prepare_stats_matrix(
    df_wide_N_D: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    group_col: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Aligns wide N×D feature matrix with metadata without melting to long format.

    Returns:
        Tuple of (X float64 array of shape (N, D), group labels array of shape (N,), feature_cols).
    """
    if sample_id_col not in df_wide_N_D.columns:
        raise KeyError(f"Sample ID column '{sample_id_col}' not in wide data.")
    if sample_id_col not in metadata.columns:
        raise KeyError(f"Sample ID column '{sample_id_col}' not in metadata.")
    if group_col not in metadata.columns:
        raise KeyError(f"Group column '{group_col}' not in metadata.")

    df_wide_cast = df_wide_N_D.with_columns(pl.col(sample_id_col).cast(pl.String))
    md_subset = metadata.select([pl.col(sample_id_col).cast(pl.String), pl.col(group_col)])

    dup_meta = (
        md_subset.drop_nulls(subset=[sample_id_col])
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

    df_joined = df_wide_cast.join(md_subset, on=sample_id_col, how="inner")

    if df_joined.height == 0:
        raise ValueError(
            f"No samples matched between data and metadata on column '{sample_id_col}'."
        )

    df_joined = df_joined.filter(pl.col(group_col).is_not_null())
    feature_cols = [c for c in df_wide_N_D.columns if c != sample_id_col]

    if df_joined.height == 0 or not feature_cols:
        return (
            np.empty((df_joined.height, len(feature_cols)), dtype=np.float64),
            df_joined.get_column(group_col).cast(pl.String).to_numpy()
            if df_joined.height > 0
            else np.array([], dtype=str),
            feature_cols,
        )

    X = df_joined.select(feature_cols).to_numpy().astype(np.float64, copy=False)
    groups = df_joined.get_column(group_col).cast(pl.String).to_numpy()
    return X, groups, feature_cols


@profile_memory
def kruskal_wallis_test(
    df_wide_N_D: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    feature_col: str,
    group_col: str,
    value_col: str
) -> pl.DataFrame:
    """
    Performs vectorized Kruskal-Wallis H-test on each feature, grouped by group_col.

    Uses rank-based vectorization with exact tie correction across all clean columns,
    computes Kruskal-Wallis effect size ``epsilon_sq = clip((H - k + 1) / (n - k), 0, 1)``
    (Tomczak & Tomczak, 2014; NaN when ``n <= k`` or ``H`` is NaN), returns NaN for
    constant columns, and falls back to ``scipy.stats.kruskal`` for columns containing NaN.
    
    Args:
        df_wide_N_D: The N×D (samples x features) CLR-transformed data.
        metadata: The metadata table.
        sample_id_col: Name of the sample ID column (e.g., "Sample").
        feature_col: Name to give the 'feature' column in the output (e.g., "Feature").
        group_col: Name of the metadata grouping column (e.g., "Group").
        value_col: Name to give the 'value' column in the output (e.g., "Value").

    Returns:
        A Polars DataFrame: [Feature, test_statistic, p_value, epsilon_sq]
    """
    print(f"Running Kruskal-Wallis on '{feature_col}' grouped by '{group_col}'...")
    empty_schema = {
        "Feature": pl.String,
        "test_statistic": pl.Float64,
        "p_value": pl.Float64,
        "epsilon_sq": pl.Float64,
    }

    try:
        X, groups, feature_cols = _prepare_stats_matrix(
            df_wide_N_D, metadata, sample_id_col, group_col
        )
    except (KeyError, ValueError) as e:
        print(f"  -> Error preparing data: {e}")
        return pl.DataFrame(schema=empty_schema)

    n_samples, n_features = X.shape
    if n_features == 0:
        return pl.DataFrame(schema=empty_schema)

    stats = np.full(n_features, np.nan, dtype=np.float64)
    pvals = np.full(n_features, np.nan, dtype=np.float64)
    eps_sq = np.full(n_features, np.nan, dtype=np.float64)

    unique_groups = np.unique(groups)
    group_indices = [np.flatnonzero(groups == g) for g in unique_groups]
    group_indices = [idx for idx in group_indices if len(idx) > 0]
    n_groups = len(group_indices)

    if n_groups < 2:
        return pl.DataFrame(
            {
                "Feature": feature_cols,
                "test_statistic": stats,
                "p_value": pvals,
                "epsilon_sq": eps_sq,
            },
            schema=empty_schema,
        ).sort("Feature")

    nan_mask = np.isnan(X).any(axis=0)
    clean_cols = np.flatnonzero(~nan_mask)

    if len(clean_cols) > 0:
        X_clean = X[:, clean_cols]
        sorted_X = np.sort(X_clean, axis=0)
        is_const = sorted_X[0, :] == sorted_X[-1, :]
        active_rel = np.flatnonzero(~is_const)

        if len(active_rel) > 0:
            X_act = X_clean[:, active_rel]
            sorted_act = sorted_X[:, active_rel]
            m_cols = X_act.shape[1]

            ranks = ss.rankdata(X_act, axis=0)
            sum_r2_over_n = np.zeros(m_cols, dtype=np.float64)
            for idx in group_indices:
                r_g = ranks[idx, :].sum(axis=0)
                sum_r2_over_n += (r_g * r_g) / float(len(idx))

            h0 = (12.0 / (n_samples * (n_samples + 1.0))) * sum_r2_over_n - 3.0 * (n_samples + 1.0)

            # Vectorized tie correction across all active columns
            is_new = np.empty((n_samples, m_cols), dtype=bool)
            is_new[0, :] = True
            is_new[1:, :] = sorted_act[1:, :] != sorted_act[:-1, :]
            starts = np.flatnonzero(is_new.ravel(order="F"))
            run_lens = np.diff(np.append(starts, n_samples * m_cols))
            tie_mask = run_lens > 1

            if np.any(tie_mask):
                tie_cols = starts[tie_mask] // n_samples
                tie_lens = run_lens[tie_mask].astype(np.float64)
                tie_sum = np.bincount(
                    tie_cols, weights=tie_lens**3 - tie_lens, minlength=m_cols
                )
                tie_corr = 1.0 - tie_sum / float(n_samples**3 - n_samples)
            else:
                tie_corr = np.ones(m_cols, dtype=np.float64)

            valid_corr = tie_corr > 0.0
            h_vals = np.full(m_cols, np.nan, dtype=np.float64)
            p_vals = np.full(m_cols, np.nan, dtype=np.float64)
            e_vals = np.full(m_cols, np.nan, dtype=np.float64)
            h_vals[valid_corr] = h0[valid_corr] / tie_corr[valid_corr]
            p_vals[valid_corr] = ss.chi2.sf(h_vals[valid_corr], df=n_groups - 1)
            if n_samples > n_groups:
                denom = float(n_samples - n_groups)
                e_vals[valid_corr] = np.clip(
                    (h_vals[valid_corr] - float(n_groups) + 1.0) / denom,
                    0.0,
                    1.0,
                )

            target_cols = clean_cols[active_rel]
            stats[target_cols] = h_vals
            pvals[target_cols] = p_vals
            eps_sq[target_cols] = e_vals

    # Fallback for columns containing NaN values
    nan_cols = np.flatnonzero(nan_mask)
    for j in nan_cols:
        g_arrays = [X[idx, j][~np.isnan(X[idx, j])] for idx in group_indices]
        g_arrays = [arr for arr in g_arrays if len(arr) > 0]
        if len(g_arrays) < 2:
            continue
        try:
            st, pv = ss.kruskal(*g_arrays)
            stats[j] = st
            pvals[j] = pv
            k_j = len(g_arrays)
            n_j = sum(len(arr) for arr in g_arrays)
            if n_j > k_j and np.isfinite(st):
                eps_sq[j] = float(np.clip((st - float(k_j) + 1.0) / float(n_j - k_j), 0.0, 1.0))
        except ValueError:
            pass

    return pl.DataFrame(
        {
            "Feature": feature_cols,
            "test_statistic": stats,
            "p_value": pvals,
            "epsilon_sq": eps_sq,
        },
        schema=empty_schema,
    ).sort("Feature")


@profile_memory
def mann_whitney_u_test(
    df_wide_N_D: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    feature_col: str,
    group_col: str,
    value_col: str,
    group_1: str,
    group_2: str
) -> pl.DataFrame:
    """
    Performs vectorized pairwise Mann-Whitney U-test (``axis=0``) on each feature
    between two groups, along with Cliff's Delta effect size via
    ``cliffs_delta_matrix``.

    Returns:
        A Polars DataFrame: [Feature, test_statistic, p_value, cliffs_delta]
    """
    print(f"Running Mann-Whitney U between '{group_1}' and '{group_2}'...")
    empty_schema = {
        "Feature": pl.String,
        "test_statistic": pl.Float64,
        "p_value": pl.Float64,
        "cliffs_delta": pl.Float64,
    }

    try:
        X, groups, feature_cols = _prepare_stats_matrix(
            df_wide_N_D, metadata, sample_id_col, group_col
        )
    except (KeyError, ValueError) as e:
        print(f"  -> Error preparing data: {e}")
        return pl.DataFrame(schema=empty_schema)

    n_features = len(feature_cols)
    if n_features == 0:
        return pl.DataFrame(schema=empty_schema)

    stats = np.full(n_features, np.nan, dtype=np.float64)
    pvals = np.full(n_features, np.nan, dtype=np.float64)
    deltas = np.full(n_features, np.nan, dtype=np.float64)

    g1_mask = groups == str(group_1)
    g2_mask = groups == str(group_2)
    X_g1 = X[g1_mask]
    X_g2 = X[g2_mask]

    n1, n2 = X_g1.shape[0], X_g2.shape[0]
    if n1 == 0 or n2 == 0:
        return pl.DataFrame(
            {
                "Feature": feature_cols,
                "test_statistic": stats,
                "p_value": pvals,
                "cliffs_delta": deltas,
            },
            schema=empty_schema,
        ).sort("Feature")

    nan_mask = np.isnan(X_g1).any(axis=0) | np.isnan(X_g2).any(axis=0)
    clean_cols = np.flatnonzero(~nan_mask)

    if len(clean_cols) > 0:
        if n1 <= 8 and n2 <= 8:
            # Preserve exact vs asymptotic parity with per-column scipy.stats.mannwhitneyu
            combined_sorted = np.sort(
                np.vstack([X_g1[:, clean_cols], X_g2[:, clean_cols]]), axis=0
            )
            has_ties = np.any(combined_sorted[1:, :] == combined_sorted[:-1, :], axis=0)
            for mask in (~has_ties, has_ties):
                sub_cols = clean_cols[mask]
                if len(sub_cols) == 0:
                    continue
                res = ss.mannwhitneyu(
                    X_g1[:, sub_cols], X_g2[:, sub_cols], alternative="two-sided", axis=0
                )
                stats[sub_cols] = res.statistic
                pvals[sub_cols] = res.pvalue
        else:
            res = ss.mannwhitneyu(
                X_g1[:, clean_cols], X_g2[:, clean_cols], alternative="two-sided", axis=0
            )
            stats[clean_cols] = res.statistic
            pvals[clean_cols] = res.pvalue

        deltas[clean_cols] = cliffs_delta_matrix(X_g1[:, clean_cols], X_g2[:, clean_cols])

    # Fallback for columns containing NaN values
    for j in np.flatnonzero(nan_mask):
        a1 = X_g1[:, j][~np.isnan(X_g1[:, j])]
        a2 = X_g2[:, j][~np.isnan(X_g2[:, j])]
        if len(a1) == 0 or len(a2) == 0:
            continue
        try:
            st, pv = ss.mannwhitneyu(a1, a2, alternative="two-sided")
            stats[j] = st
            pvals[j] = pv
            deltas[j] = cliffs_delta(a1, a2)
        except ValueError:
            pass

    return pl.DataFrame(
        {
            "Feature": feature_cols,
            "test_statistic": stats,
            "p_value": pvals,
            "cliffs_delta": deltas,
        },
        schema=empty_schema,
    ).sort("Feature")


def cliffs_delta(g1: np.ndarray, g2: np.ndarray) -> float:
    """Calculates scalar Cliff's Delta effect size between two 1D arrays via rank-sum identity."""
    g1_arr = np.asarray(g1, dtype=np.float64).ravel()
    g2_arr = np.asarray(g2, dtype=np.float64).ravel()
    if g1_arr.size == 0 or g2_arr.size == 0:
        return float(np.nan)
    return float(cliffs_delta_matrix(g1_arr, g2_arr)[0])


def cliffs_delta_matrix(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """
    Vectorized Cliff's Delta across D features simultaneously via rank-sum identity:
        delta = (2 * U1) / (n1 * n2) - 1, where U1 = sum(rank(g1)) - n1*(n1+1)/2.

    Args:
        g1: Array of shape (N1, D) (or 1D of shape (N1,)).
        g2: Array of shape (N2, D) (or 1D of shape (N2,)).

    Returns:
        1D float64 numpy array of shape (D,) with Cliff's Delta per feature.
    """
    g1_arr = np.asarray(g1, dtype=np.float64)
    g2_arr = np.asarray(g2, dtype=np.float64)

    if g1_arr.ndim == 1:
        g1_arr = g1_arr[:, None]
    if g2_arr.ndim == 1:
        g2_arr = g2_arr[:, None]

    if g1_arr.shape[1] != g2_arr.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: g1 has {g1_arr.shape[1]} columns, "
            f"g2 has {g2_arr.shape[1]} columns."
        )

    n1, n_features = g1_arr.shape
    n2 = g2_arr.shape[0]

    if n_features == 0:
        return np.array([], dtype=np.float64)
    if n1 == 0 or n2 == 0:
        return np.full(n_features, np.nan, dtype=np.float64)

    combined = np.vstack([g1_arr, g2_arr])
    ranks = ss.rankdata(combined, axis=0)
    r1 = ranks[:n1, :].sum(axis=0)
    u1 = r1 - (n1 * (n1 + 1.0)) / 2.0
    deltas = (2.0 * u1) / float(n1 * n2) - 1.0

    nan_cols = np.isnan(g1_arr).any(axis=0) | np.isnan(g2_arr).any(axis=0)
    if np.any(nan_cols):
        deltas[nan_cols] = np.nan

    return deltas

def fdr_correction(
    p_values: pl.Series, 
    method: str = 'fdr_bh',
    alpha: float = 0.05
) -> pl.Series:
    """Applies FDR correction to a Polars Series of p-values."""
    if p_values.is_empty():
        return pl.Series("q_value", [], dtype=pl.Float64)
        
    mask_not_null = p_values.is_not_null() & p_values.is_not_nan()
    
    # Get non-null, non-NaN p-values for correction
    pvals_to_correct = p_values.filter(mask_not_null).to_numpy()
    
    if len(pvals_to_correct) == 0:
        return pl.Series("q_value", np.full(len(p_values), np.nan), dtype=pl.Float64)

    reject, qvals, _, _ = multipletests(
        pvals_to_correct, alpha=alpha, method=method
    )
    
    # Create a new series with NaNs in the right places
    qvals_full = pl.Series(
        "q_value", 
        np.full(len(p_values), np.nan), 
        dtype=pl.Float64
    )
    
    qvals_full = qvals_full.scatter(
        mask_not_null.arg_true(), 
        qvals
    )
    
    return qvals_full