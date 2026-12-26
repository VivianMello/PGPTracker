# src/pgptracker/stage2_analysis/clustering_ML.py
import logging
import warnings
import polars as pl
import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from boruta import BorutaPy
from typing import Literal, Tuple, Dict, Any, List, Optional
from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)


def unsupervised_feature_prefilter(
    df_wide_N_D_clr: pl.DataFrame,
    sample_id_col: str = "Sample",
    df_wide_N_D_raw: Optional[pl.DataFrame] = None,
    min_prevalence: float = 0.1,
    min_variance: float = 0.0,
    max_features: Optional[int] = 2000,
) -> Tuple[pl.DataFrame, List[str]]:
    """
    Unsupervised feature pre-filtering using only feature abundance / variance
    (never touches metadata, group_col, or target_col — zero data leakage).

    1. Filters features with prevalence < min_prevalence (computed on raw counts
       if provided, otherwise on non-zero CLR entries).
    2. Filters features with CLR variance < min_variance (when min_variance > 0).
    3. Retains at most `max_features` features ranked by descending CLR variance.

    Returns:
        Tuple of (filtered N×D CLR DataFrame, list of retained feature names).
    """
    if sample_id_col not in df_wide_N_D_clr.columns:
        raise KeyError(f"Sample ID column '{sample_id_col}' not in wide data.")

    feature_cols = [c for c in df_wide_N_D_clr.columns if c != sample_id_col]
    if not feature_cols or df_wide_N_D_clr.height == 0:
        return df_wide_N_D_clr, feature_cols

    kept_cols = list(feature_cols)

    # 1. Prevalence filter
    if min_prevalence > 0.0:
        if df_wide_N_D_raw is not None and sample_id_col in df_wide_N_D_raw.columns:
            shared_cols = [c for c in kept_cols if c in df_wide_N_D_raw.columns]
            if shared_cols:
                raw_aligned = df_wide_N_D_clr.select([sample_id_col]).join(
                    df_wide_N_D_raw.select([sample_id_col] + shared_cols),
                    on=sample_id_col,
                    how="inner",
                )
                if raw_aligned.height > 0:
                    raw_mat = raw_aligned.select(shared_cols).to_numpy().astype(np.float64, copy=False)
                    prevalence = np.mean(raw_mat > 0.0, axis=0)
                    kept_cols = [
                        c for c, prev in zip(shared_cols, prevalence)
                        if prev >= min_prevalence
                    ]
        else:
            clr_mat = df_wide_N_D_clr.select(kept_cols).to_numpy().astype(np.float64, copy=False)
            prevalence = np.mean(clr_mat != 0.0, axis=0)
            kept_cols = [
                c for c, prev in zip(kept_cols, prevalence)
                if prev >= min_prevalence
            ]

    # 2. Variance filter & optional top-K cap
    if kept_cols:
        X_kept = df_wide_N_D_clr.select(kept_cols).to_numpy().astype(np.float64, copy=False)
        variances = np.var(X_kept, axis=0)

        if min_variance > 0.0:
            var_mask = variances >= min_variance
            kept_cols = [c for c, keep in zip(kept_cols, var_mask) if keep]
            variances = variances[var_mask]

        if max_features is not None and max_features > 0 and len(kept_cols) > max_features:
            top_idx = np.argsort(-variances, kind="mergesort")[:max_features]
            kept_cols = [kept_cols[i] for i in top_idx]

    # Guard rail: if all features were filtered out, fall back safely
    if not kept_cols:
        logger.warning(
            "Unsupervised pre-filter removed all features (min_prevalence=%s, "
            "min_variance=%s). Falling back to full feature set.",
            min_prevalence,
            min_variance,
        )
        kept_cols = list(feature_cols)
        if max_features is not None and max_features > 0 and len(kept_cols) > max_features:
            X_all = df_wide_N_D_clr.select(kept_cols).to_numpy().astype(np.float64, copy=False)
            variances = np.var(X_all, axis=0)
            top_idx = np.argsort(-variances, kind="mergesort")[:max_features]
            kept_cols = [kept_cols[i] for i in top_idx]

    return df_wide_N_D_clr.select([sample_id_col] + kept_cols), kept_cols


def _prepare_ml_data(
    df_wide_N_D_clr: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    target_col: str,
    analysis_type: Literal['classification', 'regression']
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[int, Any]]:
    """
    Prepares data for scikit-learn from N×D table and metadata.

    1. Joins N×D CLR data with metadata on sample_id_col.
    2. Aligns and filters samples present in both.
    3. Encodes target_col 'y' (if classification).
    4. Returns aligned X (N, D) and y (N,) arrays.
    
    Args:
        df_wide_N_D_clr: N×D (samples × features) CLR-transformed data.
        metadata: Metadata table.
        sample_id_col: Name of the sample ID column (e.g., "Sample").
        target_col: Name of the target variable column in metadata.
        analysis_type: 'classification' or 'regression'.

    Returns:
        Tuple: (X, y, feature_names, target_map)
    """
    if sample_id_col not in df_wide_N_D_clr.columns:
        raise KeyError(f"Sample ID column '{sample_id_col}' not in wide data.")
    if sample_id_col not in metadata.columns:
        raise KeyError(f"Sample ID column '{sample_id_col}' not in metadata.")
    if target_col not in metadata.columns:
        raise KeyError(f"Target column '{target_col}' not in metadata.")

    # Select only the necessary columns from metadata
    md_subset = metadata.select([sample_id_col, target_col])
    
    # Join wide data with metadata
    df_joined = df_wide_N_D_clr.join(md_subset, on=sample_id_col, how="inner")
    
    if df_joined.height == 0:
        raise ValueError(
            f"No matching samples found between data and metadata on column '{sample_id_col}'."
        )

    # Drop samples with missing target values before model fitting
    df_joined = df_joined.filter(pl.col(target_col).is_not_null())
    if df_joined.get_column(target_col).dtype.is_float():
        df_joined = df_joined.filter(pl.col(target_col).is_not_nan())

    if df_joined.height == 0:
        raise ValueError(
            f"No samples with valid (non-null) values in target column '{target_col}'."
        )

    # Prepare X
    feature_names = [
        c for c in df_wide_N_D_clr.columns if c != sample_id_col
    ]
    X = df_joined.select(feature_names).to_numpy()
    
    # Prepare y
    y_series = df_joined.get_column(target_col)
    target_map = {}

    if analysis_type == 'classification':
        if y_series.dtype not in [pl.Categorical, pl.String]:
            y_series = y_series.cast(pl.String)
            
        # Create integer-encoded 'y' and the map
        categories = y_series.unique().sort().to_list()
        target_map = {i: cat for i, cat in enumerate(categories)}
        cat_map = {cat: i for i, cat in enumerate(categories)}
        
        y = y_series.replace(cat_map).cast(pl.Int64).to_numpy()
        
    elif analysis_type == 'regression':
        if not y_series.dtype.is_numeric():
            raise ValueError(
                f"For 'regression', target '{target_col}' must be numeric, "
                f"but found {y_series.dtype}."
            )
        y = y_series.to_numpy()
        
    return X, y, feature_names, target_map


@profile_memory
def run_supervised_cv_pipeline(
    df_wide_N_D_clr: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    target_col: str,
    analysis_type: Literal['classification', 'regression'],
    max_features: Optional[int] = 2000,
    n_splits: int = 5,
    inner_splits: int = 3,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """
    Leak-free supervised feature screening inside a scikit-learn Pipeline
    evaluated with nested cross-validation.

    SelectKBest is strictly fit within each training fold so out-of-fold CV
    scores remain unbiased even under high dimensionality.
    """
    X, y, feats, _ = _prepare_ml_data(
        df_wide_N_D_clr, metadata, sample_id_col, target_col, analysis_type
    )
    n_samples, n_features = X.shape
    max_k = min(max_features, n_features) if (max_features is not None and max_features > 0) else n_features
    max_k = max(1, max_k)

    if analysis_type == 'classification':
        score_func = f_classif
        scoring = 'accuracy'
        estimator = RandomForestClassifier(
            random_state=random_state, n_estimators=500, n_jobs=n_jobs
        )
        _, class_counts = np.unique(y, return_counts=True)
        min_class = int(np.min(class_counts))
        outer_k = min(n_splits, min_class)
        inner_k = min(inner_splits, max(1, min_class - 1))
        outer_cv = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=random_state) if outer_k >= 2 else None
        inner_cv = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=random_state) if inner_k >= 2 else None
    else:
        score_func = f_regression
        scoring = 'r2'
        estimator = RandomForestRegressor(
            random_state=random_state, n_estimators=500, n_jobs=n_jobs
        )
        outer_k = min(n_splits, n_samples)
        inner_k = min(inner_splits, max(1, n_samples - max(1, n_samples // max(2, outer_k))))
        outer_cv = KFold(n_splits=outer_k, shuffle=True, random_state=random_state) if outer_k >= 2 else None
        inner_cv = KFold(n_splits=inner_k, shuffle=True, random_state=random_state) if inner_k >= 2 else None

    k_candidates = sorted({
        min(k_val, max_k)
        for k_val in (max(1, max_k // 4), max(1, max_k // 2), max_k)
        if min(k_val, max_k) >= 1
    })

    base_pipe = Pipeline([
        ("screen", SelectKBest(score_func=score_func, k=max_k)),
        ("model", estimator),
    ])

    cv_scores = np.array([], dtype=np.float64)
    best_k = max_k

    with warnings.catch_warnings():
        # Suppress only known constant-feature warnings from f_classif / f_regression
        warnings.filterwarnings(
            "ignore",
            message=r"Features \[.*\] are constant\.",
            category=UserWarning,
            module=r"sklearn\.feature_selection\._univariate_selection",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"(invalid value|divide by zero) encountered in (true_)?divide",
            category=RuntimeWarning,
            module=r"sklearn\.feature_selection\._univariate_selection",
        )

        if outer_cv is not None:
            if len(k_candidates) > 1 and inner_cv is not None:
                nested_estimator = GridSearchCV(
                    estimator=base_pipe,
                    param_grid={"screen__k": k_candidates},
                    cv=inner_cv,
                    scoring=scoring,
                    n_jobs=1,
                )
                cv_scores = cross_val_score(
                    nested_estimator, X, y, cv=outer_cv, scoring=scoring, n_jobs=1
                )
                nested_estimator.fit(X, y)
                best_k = int(nested_estimator.best_params_["screen__k"])
                fitted_pipe = nested_estimator.best_estimator_
            else:
                cv_scores = cross_val_score(
                    base_pipe, X, y, cv=outer_cv, scoring=scoring, n_jobs=1
                )
                fitted_pipe = base_pipe.fit(X, y)
        else:
            fitted_pipe = base_pipe.fit(X, y)

    support_mask = fitted_pipe.named_steps["screen"].get_support()
    importances = np.zeros(n_features, dtype=np.float64)
    importances[support_mask] = fitted_pipe.named_steps["model"].feature_importances_

    importance_df = pl.DataFrame({
        "Feature": feats,
        "Importance": importances,
    }).sort("Importance", descending=True)

    cv_summary = {
        "mode": "supervised_nested_cv",
        "analysis_type": analysis_type,
        "scoring": scoring,
        "outer_splits": int(outer_k) if outer_cv is not None else 0,
        "cv_scores": [float(s) for s in cv_scores],
        "cv_mean": float(np.mean(cv_scores)) if cv_scores.size > 0 else float("nan"),
        "cv_std": float(np.std(cv_scores)) if cv_scores.size > 0 else float("nan"),
        "selected_k": int(best_k),
    }

    return importance_df, cv_summary


@profile_memory
def run_lasso_cv(
    df_wide_N_D_clr: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    target_col: str,
    n_cv: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pl.DataFrame:
    """
    Runs LassoCV regression to find important features.
    """
    X, y, feats, _ = _prepare_ml_data(
        df_wide_N_D_clr, metadata, sample_id_col, 
        target_col, 'regression'
    )
    
    # Ensure n_cv is not greater than n_samples
    n_samples = X.shape[0]
    if n_cv > n_samples:
        print(f"  -> Warning: n_cv ({n_cv}) > n_samples ({n_samples}). Setting n_cv=n_samples.")
        n_cv = n_samples
        
    lasso = LassoCV(cv=n_cv, random_state=random_state, n_jobs=n_jobs, max_iter=10000).fit(X, y)
    
    results = pl.DataFrame({
        "Feature": feats,
        "Coefficient": lasso.coef_
    })
    
    # Filter out zero coefficients and sort
    return results.filter(pl.col("Coefficient") != 0).sort(
        "Coefficient", descending=True
    )

@profile_memory
def run_random_forest(
    df_wide_N_D_clr: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    target_col: str,
    analysis_type: Literal['classification', 'regression'],
    random_state: int = 42,
    n_jobs: int = -1,
) -> pl.DataFrame:
    """
    Runs Random Forest to find important features.
    """
    X, y, feats, _ = _prepare_ml_data(
        df_wide_N_D_clr, metadata, sample_id_col, 
        target_col, analysis_type
    )

    if analysis_type == 'classification':
        rf = RandomForestClassifier(random_state=random_state, n_estimators=500, n_jobs=n_jobs)
    else:
        rf = RandomForestRegressor(random_state=random_state, n_estimators=500, n_jobs=n_jobs)
        
    rf.fit(X, y)
    
    results = pl.DataFrame({
        "Feature": feats,
        "Importance": rf.feature_importances_
    })
    
    return results.sort("Importance", descending=True)

@profile_memory
def run_boruta(
    df_wide_N_D_clr: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    target_col: str,
    random_state: int = 42,
    max_depth: int = 5,
    max_iter: int = 100,
    n_jobs: int = -1,
) -> pl.DataFrame:
    """
    Runs Boruta feature selection (Classification only).

    Uses max_depth=5 by default (recommended by BorutaPy to prevent overfitting
    to shadow features and reduce runtime) and exposes max_iter and n_jobs.
    """
    X, y, feats, _ = _prepare_ml_data(
        df_wide_N_D_clr, metadata, sample_id_col, 
        target_col, 'classification'
    )
    
    rf = RandomForestClassifier(
        random_state=random_state,
        n_estimators=500,
        max_depth=max_depth,
        n_jobs=n_jobs,
    )
    boruta = BorutaPy(
        estimator=rf, 
        n_estimators='auto', # type: ignore
        random_state=random_state,
        max_iter=max_iter,
    )
    
    boruta.fit(X, y)
    
    results = pl.DataFrame({
        "Feature": feats,
        "Decision_Bool": boruta.support_,
        "Decision_Weak": boruta.support_weak_,
        "Rank": boruta.ranking_
    }).with_columns(
        pl.when(pl.col("Decision_Bool") == True)
        .then(pl.lit("Confirmed"))
        .otherwise(
            pl.when(pl.col("Decision_Weak") == True)
            .then(pl.lit("Tentative"))
            .otherwise(pl.lit("Rejected"))
        )
        .alias("Decision")
    ).select(["Feature", "Decision", "Rank"]).sort("Rank")
    
    return results