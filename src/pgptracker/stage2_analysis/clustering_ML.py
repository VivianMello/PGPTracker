# src/pgptracker/stage2_analysis/clustering_ML.py
import logging
import warnings
import polars as pl
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
from boruta import BorutaPy
from typing import Literal, Tuple, Dict, Any, List, Optional
from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)


_PREFILTER_COL_BLOCK_SIZE = 4096


def _compute_block_prevalence(
    df: pl.DataFrame,
    cols: List[str],
    *,
    strict_positive: bool,
    row_indices: Optional[pl.Series] = None,
    block_size: int = _PREFILTER_COL_BLOCK_SIZE,
) -> np.ndarray:
    """
    Compute per-column prevalence in column blocks to avoid wide 2D copies.
    When strict_positive is True, evaluates (x > 0.0); otherwise (x != 0.0).
    """
    n_cols = len(cols)
    prevalence = np.empty(n_cols, dtype=np.float64)
    for start in range(0, n_cols, block_size):
        chunk_cols = cols[start : start + block_size]
        sub = df.select(chunk_cols)
        if row_indices is not None:
            sub = sub.gather(row_indices)
        mat = sub.to_numpy(order="fortran").astype(np.float64, copy=False)
        mask = (mat > 0.0) if strict_positive else (mat != 0.0)
        prevalence[start : start + len(chunk_cols)] = np.mean(mask, axis=0)
    return prevalence


def _compute_block_variances(
    df: pl.DataFrame,
    cols: List[str],
    *,
    block_size: int = _PREFILTER_COL_BLOCK_SIZE,
) -> np.ndarray:
    """Compute per-column population variance (ddof=0) in column blocks."""
    n_cols = len(cols)
    variances = np.empty(n_cols, dtype=np.float64)
    for start in range(0, n_cols, block_size):
        chunk_cols = cols[start : start + block_size]
        mat = df.select(chunk_cols).to_numpy(order="fortran").astype(np.float64, copy=False)
        variances[start : start + len(chunk_cols)] = np.var(mat, axis=0)
    return variances


@profile_memory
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
    (never touches metadata, group_col, or target_col; zero data leakage).

    1. Filters features with prevalence < min_prevalence (computed on raw counts
       if provided, otherwise on non-zero CLR entries).
    2. Filters features with CLR variance < min_variance (when min_variance > 0).
    3. Retains at most `max_features` features ranked by descending CLR variance.

    Uses index-only sample alignment, column-block Fortran-order conversion,
    and single-pass prevalence+variance computation to avoid redundant wide
    Polars -> NumPy copies while preserving exact numerical equivalence.

    Returns:
        Tuple of (filtered N x D CLR DataFrame, list of retained feature names).
    """
    if sample_id_col not in df_wide_N_D_clr.columns:
        raise KeyError(f"Sample ID column '{sample_id_col}' not in wide data.")

    feature_cols = [c for c in df_wide_N_D_clr.columns if c != sample_id_col]
    if not feature_cols or df_wide_N_D_clr.height == 0:
        return df_wide_N_D_clr, feature_cols

    kept_cols = list(feature_cols)
    cached_all_variances: Optional[np.ndarray] = None
    kept_variances: Optional[np.ndarray] = None

    need_cap_initially = (
        max_features is not None and max_features > 0 and len(kept_cols) > max_features
    )
    need_var_initially = (min_variance > 0.0) or need_cap_initially

    # 1. Prevalence filter
    if min_prevalence > 0.0:
        if df_wide_N_D_raw is not None and sample_id_col in df_wide_N_D_raw.columns:
            raw_col_set = set(df_wide_N_D_raw.columns)
            shared_cols = [c for c in kept_cols if c in raw_col_set]
            if shared_cols:
                # Index-only join avoids duplicating all wide raw columns
                raw_idx_df = df_wide_N_D_clr.select([sample_id_col]).join(
                    df_wide_N_D_raw.select([sample_id_col]).with_row_index("_raw_row_idx"),
                    on=sample_id_col,
                    how="inner",
                )
                if raw_idx_df.height > 0:
                    raw_idx = raw_idx_df.get_column("_raw_row_idx")
                    is_identity = (
                        raw_idx.len() == df_wide_N_D_raw.height
                        and bool((raw_idx == pl.arange(0, df_wide_N_D_raw.height, eager=True)).all())
                    )
                    prevalence = _compute_block_prevalence(
                        df_wide_N_D_raw,
                        shared_cols,
                        strict_positive=True,
                        row_indices=None if is_identity else raw_idx,
                    )
                    kept_cols = [
                        c for c, prev in zip(shared_cols, prevalence)
                        if prev >= min_prevalence
                    ]
        else:
            # Single-pass on CLR blocks: compute prevalence (and variance if needed) once
            n_cols = len(kept_cols)
            prevalence = np.empty(n_cols, dtype=np.float64)
            all_vars = np.empty(n_cols, dtype=np.float64) if need_var_initially else None
            for start in range(0, n_cols, _PREFILTER_COL_BLOCK_SIZE):
                chunk_cols = kept_cols[start : start + _PREFILTER_COL_BLOCK_SIZE]
                mat = (
                    df_wide_N_D_clr.select(chunk_cols)
                    .to_numpy(order="fortran")
                    .astype(np.float64, copy=False)
                )
                end = start + len(chunk_cols)
                prevalence[start:end] = np.mean(mat != 0.0, axis=0)
                if all_vars is not None:
                    all_vars[start:end] = np.var(mat, axis=0)

            prev_mask = prevalence >= min_prevalence
            kept_cols = [c for c, keep in zip(kept_cols, prev_mask) if keep]
            if all_vars is not None:
                cached_all_variances = all_vars
                kept_variances = all_vars[prev_mask]

    # 2. Variance filter & optional top-K cap (skipped completely when unnecessary)
    if kept_cols:
        need_cap = (
            max_features is not None and max_features > 0 and len(kept_cols) > max_features
        )
        need_var = (min_variance > 0.0) or need_cap

        if need_var:
            if kept_variances is None:
                variances = _compute_block_variances(df_wide_N_D_clr, kept_cols)
                if len(kept_cols) == len(feature_cols):
                    cached_all_variances = variances
            else:
                variances = kept_variances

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
            variances = (
                cached_all_variances
                if cached_all_variances is not None
                else _compute_block_variances(df_wide_N_D_clr, kept_cols)
            )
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

    # Select only the necessary columns from metadata and normalize ID dtype
    df_wide_cast = df_wide_N_D_clr.with_columns(pl.col(sample_id_col).cast(pl.String))
    md_subset = metadata.select([pl.col(sample_id_col).cast(pl.String), pl.col(target_col)])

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

    # Join wide data with metadata
    df_joined = df_wide_cast.join(md_subset, on=sample_id_col, how="inner")
    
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

    # Deterministic sample ordering guarantees permutation-invariant CV splits
    df_joined = df_joined.sort(sample_id_col)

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


def inspect_classification_classes(
    y: np.ndarray,
    target_map: Dict[int, Any],
    min_samples_per_class: int = 2,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Summarize per-class sample counts and identify singleton/insufficient classes
    with fewer than ``min_samples_per_class`` samples.

    Returns:
        Tuple of ``(all_class_counts, rare_class_counts)`` keyed by string label.
    """
    classes, counts = np.unique(y, return_counts=True)
    all_counts: Dict[str, int] = {}
    rare_counts: Dict[str, int] = {}
    for cls_id, cnt in zip(classes, counts):
        label = str(target_map.get(int(cls_id), cls_id))
        cnt_int = int(cnt)
        all_counts[label] = cnt_int
        if cnt_int < min_samples_per_class:
            rare_counts[label] = cnt_int
    return all_counts, rare_counts


def _filter_rare_classes_for_cv(
    X: np.ndarray,
    y: np.ndarray,
    target_map: Dict[int, Any],
    *,
    min_samples_per_class: int = 2,
    context: str = "StratifiedKFold CV",
) -> Tuple[np.ndarray, np.ndarray, Dict[int, str], Dict[str, int], List[str]]:
    """
    Filter out singleton/rare classes (< ``min_samples_per_class`` samples) before
    ``StratifiedKFold`` so CV never crashes or silently disables itself when a
    singleton class (e.g. ``'not applicable'`` or ``'inoculum'``) is present.

    Returns:
        ``(X_cv, y_cv_reindexed, cv_target_map, dropped_rare_counts, warning_messages)``
    """
    classes, counts = np.unique(y, return_counts=True)
    valid_ids = [int(c) for c, cnt in zip(classes, counts) if int(cnt) >= min_samples_per_class]
    dropped: Dict[str, int] = {
        str(target_map.get(int(c), c)): int(cnt)
        for c, cnt in zip(classes, counts)
        if int(cnt) < min_samples_per_class
    }
    warn_msgs: List[str] = []

    if dropped:
        msg = (
            f"[{context}] Dropping {len(dropped)} singleton/insufficient class(es) with "
            f"< {min_samples_per_class} samples before stratified CV: {dropped}."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
        warn_msgs.append(msg)

    if len(valid_ids) < 2:
        msg = (
            f"[{context}] Fewer than 2 classes have >= {min_samples_per_class} samples "
            f"after filtering rare classes (remaining={len(valid_ids)}); skipping stratified CV."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
        warn_msgs.append(msg)
        return (
            np.empty((0, X.shape[1]), dtype=X.dtype),
            np.empty((0,), dtype=np.int64),
            {},
            dropped,
            warn_msgs,
        )

    keep_mask = np.isin(y, valid_ids)
    X_cv = X[keep_mask]
    y_raw = y[keep_mask]
    sorted_valid = sorted(valid_ids)
    remap = {old_id: new_id for new_id, old_id in enumerate(sorted_valid)}
    y_cv = np.array([remap[int(v)] for v in y_raw], dtype=np.int64)
    cv_target_map = {new_id: str(target_map.get(old_id, old_id)) for old_id, new_id in remap.items()}
    return X_cv, y_cv, cv_target_map, dropped, warn_msgs


@profile_memory
def evaluate_cv_metrics(
    df_wide_N_D_clr: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_id_col: str,
    target_col: str,
    analysis_type: Literal['classification', 'regression'],
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
    n_estimators: int = 500,
    ml_screen: Literal['unsupervised', 'supervised'] = 'unsupervised',
    max_features: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute leak-free out-of-fold repeated cross-validation generalization metrics.

    - Classification: ``RepeatedStratifiedKFold`` (default 5x5) reporting mean and
      std across repeats for ``balanced_accuracy``, ``f1_macro``, ``roc_auc``
      (when computable), and ``auprc`` (when computable). Drops singleton classes
      (``n < 2``) from CV with explicit warnings and adjusts ``n_splits`` to the
      minority class count.
    - Regression: ``RepeatedKFold`` (default 5x5) reporting mean and std across
      repeats for ``r2``, ``rmse``, and ``mae``.
    - When ``ml_screen == "supervised"`` and ``max_features`` is specified, fits
      ``SelectKBest`` strictly inside each training fold via a scikit-learn Pipeline.
    """
    if int(n_repeats) < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")
    actual_repeats = int(n_repeats)
    actual_estimators = max(1, int(n_estimators))

    def _summarize_metric(values: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
        valid = [float(v) for v in values if v is not None and np.isfinite(v)]
        if not valid:
            return None, None
        mean_val = float(np.mean(valid))
        std_val = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
        return mean_val, std_val

    X, y, _, target_map = _prepare_ml_data(
        df_wide_N_D_clr, metadata, sample_id_col, target_col, analysis_type
    )
    n_samples_total, n_features = X.shape
    warn_msgs: List[str] = []

    def _build_estimator():
        if analysis_type == 'classification':
            base_model = RandomForestClassifier(
                random_state=random_state, n_estimators=actual_estimators, n_jobs=n_jobs
            )
            score_fn = f_classif
        else:
            base_model = RandomForestRegressor(
                random_state=random_state, n_estimators=actual_estimators, n_jobs=n_jobs
            )
            score_fn = f_regression

        if ml_screen == 'supervised' and max_features is not None and max_features > 0:
            k_val = max(1, min(int(max_features), n_features))
            return Pipeline([
                ("screen", SelectKBest(score_func=score_fn, k=k_val)),
                ("model", base_model),
            ])
        return base_model

    if analysis_type == 'classification':
        all_counts, _ = inspect_classification_classes(y, target_map, min_samples_per_class=2)
        X_cv, y_cv, cv_target_map, dropped_singletons, filter_warns = _filter_rare_classes_for_cv(
            X, y, target_map, min_samples_per_class=2, context="evaluate_cv_metrics"
        )
        warn_msgs.extend(filter_warns)

        if y_cv.size == 0 or len(cv_target_map) < 2:
            return {
                "status": "skipped",
                "reason": "fewer than 2 classes with >= 2 samples",
                "analysis_type": analysis_type,
                "cv_strategy": "RepeatedStratifiedKFold",
                "ml_screen": ml_screen,
                "n_samples_total": int(n_samples_total),
                "n_samples_evaluated": int(y_cv.size),
                "n_classes_total": int(len(all_counts)),
                "n_classes_evaluated": int(len(cv_target_map)),
                "class_counts_total": all_counts,
                "dropped_singleton_classes": dropped_singletons,
                "n_splits_requested": int(n_splits),
                "n_splits_used": 0,
                "n_repeats": actual_repeats,
                "metrics": {
                    "balanced_accuracy": None,
                    "f1_macro": None,
                    "roc_auc": None,
                    "auprc": None,
                },
                "metrics_std": {
                    "balanced_accuracy": None,
                    "f1_macro": None,
                    "roc_auc": None,
                    "auprc": None,
                },
                "repeat_metrics": {
                    "balanced_accuracy": [],
                    "f1_macro": [],
                    "roc_auc": [],
                    "auprc": [],
                },
                "warnings": warn_msgs,
            }

        _, cv_counts = np.unique(y_cv, return_counts=True)
        min_class = int(np.min(cv_counts))
        actual_splits = min(int(n_splits), min_class)
        if actual_splits < int(n_splits):
            msg = (
                f"[evaluate_cv_metrics] Adjusted CV n_splits from {n_splits} to {actual_splits} "
                f"to match minority class size ({min_class})."
            )
            logger.warning(msg)
            warn_msgs.append(msg)

        cv = RepeatedStratifiedKFold(
            n_splits=actual_splits,
            n_repeats=actual_repeats,
            random_state=random_state,
        )
        n_classes = len(cv_target_map)
        rep_bacc: List[float] = []
        rep_f1: List[float] = []
        rep_roc: List[Optional[float]] = []
        rep_auprc: List[Optional[float]] = []
        fold_bacc: List[float] = []
        fold_f1: List[float] = []

        est_proto = _build_estimator()
        y_pred_oof = np.empty(y_cv.shape[0], dtype=np.int64)
        y_proba_oof = np.zeros((y_cv.shape[0], n_classes), dtype=np.float64)

        with warnings.catch_warnings():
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
            for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_cv, y_cv)):
                if fold_idx % actual_splits == 0:
                    y_pred_oof.fill(0)
                    y_proba_oof.fill(0.0)

                model = clone(est_proto)
                model.fit(X_cv[tr_idx], y_cv[tr_idx])
                preds = model.predict(X_cv[va_idx])
                y_pred_oof[va_idx] = preds
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_cv[va_idx])
                    model_classes = (
                        model.named_steps["model"].classes_
                        if isinstance(model, Pipeline)
                        else model.classes_
                    )
                    for col_i, cls_val in enumerate(model_classes):
                        y_proba_oof[va_idx, int(cls_val)] = proba[:, col_i]
                fold_bacc.append(float(balanced_accuracy_score(y_cv[va_idx], preds)))
                fold_f1.append(float(f1_score(y_cv[va_idx], preds, average="macro", zero_division=0)))

                if (fold_idx + 1) % actual_splits == 0:
                    rep_bacc.append(float(balanced_accuracy_score(y_cv, y_pred_oof)))
                    rep_f1.append(float(f1_score(y_cv, y_pred_oof, average="macro", zero_division=0)))
                    roc_r: Optional[float] = None
                    auprc_r: Optional[float] = None
                    try:
                        if n_classes == 2:
                            roc_r = float(roc_auc_score(y_cv, y_proba_oof[:, 1]))
                            auprc_r = float(average_precision_score(y_cv, y_proba_oof[:, 1]))
                        else:
                            roc_r = float(
                                roc_auc_score(y_cv, y_proba_oof, multi_class="ovr", average="macro")
                            )
                            y_bin = label_binarize(y_cv, classes=list(range(n_classes)))
                            ap_scores = [
                                float(average_precision_score(y_bin[:, c], y_proba_oof[:, c]))
                                for c in range(n_classes)
                            ]
                            auprc_r = float(np.mean(ap_scores))
                    except Exception as exc:
                        logger.debug("Could not compute ROC-AUC/AUPRC for %s: %s", target_col, exc)
                    rep_roc.append(roc_r)
                    rep_auprc.append(auprc_r)

        bacc_mean, bacc_std = _summarize_metric(rep_bacc)
        f1_mean, f1_std = _summarize_metric(rep_f1)
        roc_mean, roc_std = _summarize_metric(rep_roc)
        auprc_mean, auprc_std = _summarize_metric(rep_auprc)

        eval_counts = {
            cv_target_map[int(c)]: int(cnt)
            for c, cnt in zip(*np.unique(y_cv, return_counts=True))
        }
        return {
            "status": "ok",
            "analysis_type": analysis_type,
            "cv_strategy": "RepeatedStratifiedKFold",
            "ml_screen": ml_screen,
            "n_samples_total": int(n_samples_total),
            "n_samples_evaluated": int(y_cv.size),
            "n_classes_total": int(len(all_counts)),
            "n_classes_evaluated": int(n_classes),
            "class_counts_total": all_counts,
            "class_counts_evaluated": eval_counts,
            "dropped_singleton_classes": dropped_singletons,
            "n_splits_requested": int(n_splits),
            "n_splits_used": int(actual_splits),
            "n_repeats": actual_repeats,
            "metrics": {
                "balanced_accuracy": bacc_mean,
                "f1_macro": f1_mean,
                "roc_auc": roc_mean,
                "auprc": auprc_mean,
            },
            "metrics_std": {
                "balanced_accuracy": bacc_std,
                "f1_macro": f1_std,
                "roc_auc": roc_std,
                "auprc": auprc_std,
            },
            "repeat_metrics": {
                "balanced_accuracy": rep_bacc,
                "f1_macro": rep_f1,
                "roc_auc": rep_roc,
                "auprc": rep_auprc,
            },
            "fold_metrics": {
                "balanced_accuracy": fold_bacc,
                "f1_macro": fold_f1,
            },
            "warnings": warn_msgs,
        }

    # Regression CV metrics
    if n_samples_total < 2:
        msg = f"[evaluate_cv_metrics] Fewer than 2 samples ({n_samples_total}); skipping regression CV."
        logger.warning(msg)
        warn_msgs.append(msg)
        return {
            "status": "skipped",
            "reason": "fewer than 2 samples",
            "analysis_type": analysis_type,
            "cv_strategy": "RepeatedKFold",
            "ml_screen": ml_screen,
            "n_samples_total": int(n_samples_total),
            "n_samples_evaluated": int(n_samples_total),
            "n_splits_requested": int(n_splits),
            "n_splits_used": 0,
            "n_repeats": actual_repeats,
            "metrics": {"r2": None, "rmse": None, "mae": None},
            "metrics_std": {"r2": None, "rmse": None, "mae": None},
            "repeat_metrics": {"r2": [], "rmse": [], "mae": []},
            "warnings": warn_msgs,
        }

    actual_splits = min(int(n_splits), n_samples_total)
    if actual_splits < int(n_splits):
        msg = (
            f"[evaluate_cv_metrics] Adjusted regression CV n_splits from {n_splits} "
            f"to {actual_splits} to match sample count ({n_samples_total})."
        )
        logger.warning(msg)
        warn_msgs.append(msg)

    cv = RepeatedKFold(
        n_splits=actual_splits,
        n_repeats=actual_repeats,
        random_state=random_state,
    )
    y_pred_oof = np.empty(n_samples_total, dtype=np.float64)
    rep_r2: List[float] = []
    rep_rmse: List[float] = []
    rep_mae: List[float] = []
    est_proto = _build_estimator()

    with warnings.catch_warnings():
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
        for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X, y)):
            if fold_idx % actual_splits == 0:
                y_pred_oof.fill(0.0)
            model = clone(est_proto)
            model.fit(X[tr_idx], y[tr_idx])
            y_pred_oof[va_idx] = model.predict(X[va_idx])
            if (fold_idx + 1) % actual_splits == 0:
                rep_r2.append(float(r2_score(y, y_pred_oof)))
                rep_rmse.append(float(np.sqrt(mean_squared_error(y, y_pred_oof))))
                rep_mae.append(float(mean_absolute_error(y, y_pred_oof)))

    r2_mean, r2_std = _summarize_metric(rep_r2)
    rmse_mean, rmse_std = _summarize_metric(rep_rmse)
    mae_mean, mae_std = _summarize_metric(rep_mae)

    return {
        "status": "ok",
        "analysis_type": analysis_type,
        "cv_strategy": "RepeatedKFold",
        "ml_screen": ml_screen,
        "n_samples_total": int(n_samples_total),
        "n_samples_evaluated": int(n_samples_total),
        "n_splits_requested": int(n_splits),
        "n_splits_used": int(actual_splits),
        "n_repeats": actual_repeats,
        "metrics": {
            "r2": r2_mean,
            "rmse": rmse_mean,
            "mae": mae_mean,
        },
        "metrics_std": {
            "r2": r2_std,
            "rmse": rmse_std,
            "mae": mae_std,
        },
        "repeat_metrics": {
            "r2": rep_r2,
            "rmse": rep_rmse,
            "mae": rep_mae,
        },
        "warnings": warn_msgs,
    }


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
    scores remain unbiased even under high dimensionality. Singleton classes
    (``n < 2``) are dropped with explicit warnings before ``StratifiedKFold``
    so CV does not silently disable itself or crash.
    """
    X, y, feats, target_map = _prepare_ml_data(
        df_wide_N_D_clr, metadata, sample_id_col, target_col, analysis_type
    )
    n_samples, n_features = X.shape
    max_k = min(max_features, n_features) if (max_features is not None and max_features > 0) else n_features
    max_k = max(1, max_k)

    dropped_singletons: Dict[str, int] = {}
    X_cv, y_cv = X, y

    if analysis_type == 'classification':
        score_func = f_classif
        scoring = 'accuracy'
        estimator = RandomForestClassifier(
            random_state=random_state, n_estimators=500, n_jobs=n_jobs
        )
        X_cv, y_cv, cv_tmap, dropped_singletons, _ = _filter_rare_classes_for_cv(
            X, y, target_map, min_samples_per_class=2, context="run_supervised_cv_pipeline"
        )
        if y_cv.size > 0 and len(cv_tmap) >= 2:
            _, class_counts = np.unique(y_cv, return_counts=True)
            min_class = int(np.min(class_counts))
            outer_k = min(n_splits, min_class)
            inner_k = min(inner_splits, max(1, min_class - 1))
            outer_cv = StratifiedKFold(n_splits=outer_k, shuffle=True, random_state=random_state) if outer_k >= 2 else None
            inner_cv = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=random_state) if inner_k >= 2 else None
        else:
            outer_k = 0
            inner_k = 0
            outer_cv = None
            inner_cv = None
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
                    nested_estimator, X_cv, y_cv, cv=outer_cv, scoring=scoring, n_jobs=1
                )
                nested_estimator.fit(X_cv, y_cv)
                best_k = int(nested_estimator.best_params_["screen__k"])
                fitted_pipe = nested_estimator.best_estimator_
            else:
                cv_scores = cross_val_score(
                    base_pipe, X_cv, y_cv, cv=outer_cv, scoring=scoring, n_jobs=1
                )
                fitted_pipe = base_pipe.fit(X_cv, y_cv)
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
        "dropped_singleton_classes": dropped_singletons,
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
    if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1:
        raise ValueError(f"max_depth must be a positive integer (>= 1), got {max_depth!r}.")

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