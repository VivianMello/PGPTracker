import pytest
import polars as pl
import numpy as np
from pgptracker.stage2_analysis.clustering_ML import (
    run_lasso_cv,
    run_random_forest,
    run_boruta,
    _prepare_ml_data)

# Run with: pytest tests/unit/test_machine_leaning.py -v

# --- Test Data (NEW: N×D Format) ---

@pytest.fixture
def df_ml_N_D_clr():
    """
    CLR table N×D (samples x features) with clear signal.
    """
    return pl.DataFrame({
        'Sample': ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'],
        # Feat_A (Signal 1): High in A, Low in B
        'Feat_A': [5.0, 5.1, 5.0, -5.0, -5.1, -5.0],
        # Feat_B (Noise): Stays near 0
        'Feat_B': [0.01, -0.02, 0.0, -0.01, 0.02, 0.01],
        # Feat_C (Signal 2): High in A, Low in B
        'Feat_C': [4.9, 5.0, 5.1, -4.9, -5.0, -5.1],
    })

@pytest.fixture
def metadata_class():
    # Metadata for Classification
    return pl.DataFrame({
        'Sample': ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'], 
        'Group': ['A', 'A', 'A', 'B', 'B', 'B']})

@pytest.fixture
def metadata_reg():
    # Metadata for Regression (correlated with Feat_A/C)
    return pl.DataFrame({
        'Sample': ['S1', 'S2', 'S3', 'S4', 'S5', 'S6'], 
        'Value': [20.1, 20.3, 19.9, -19.8, -20.2, -20.0]})

# --- Tests ---

class TestMachineLearning:

    def test_prepare_ml_data(self, df_ml_N_D_clr, metadata_class, metadata_reg):
        """Validates alignment and 'y' encoding from N×D input."""
        
        # 1. Test Regression
        X, y, feats, tmap = _prepare_ml_data(
            df_ml_N_D_clr, metadata_reg, 'Sample', 'Value', 'regression'
        )
        assert X.shape == (6, 3) # (6 samples, 3 features)
        assert y.shape == (6,)
        assert feats == ['Feat_A', 'Feat_B', 'Feat_C']
        assert np.array_equal(y, np.array([20.1, 20.3, 19.9, -19.8, -20.2, -20.0]))

        # 2. Test Classification
        X_c, y_c, _, tmap_c = _prepare_ml_data(
            df_ml_N_D_clr, metadata_class, 'Sample', 'Group', 'classification'
        )
        assert X_c.shape == (6, 3)
        assert np.array_equal(y_c, np.array([0, 0, 0, 1, 1, 1]))
        assert tmap_c == {0: 'A', 1: 'B'}

    def test_run_lasso_cv(self, df_ml_N_D_clr, metadata_reg):
        """Validates that LASSO zeros out the noise feature (Feat_B)."""
        results = run_lasso_cv(
            df_ml_N_D_clr, metadata_reg, 'Sample', 'Value', 
            n_cv=3, random_state=42
        )
        
        # Signal features A should have high coefficients
        assert results.filter(pl.col('Feature') == 'Feat_A')['Coefficient'][0] > 1.0
        
        # Noise feature B and C should be zeroed out
        assert results.filter(pl.col('Feature') == 'Feat_B').is_empty()

        coef_c = results.filter(pl.col('Feature') == 'Feat_C')['Coefficient']
        if not coef_c.is_empty():
            assert abs(coef_c[0]) < 0.01
        
    def test_run_random_forest(self, df_ml_N_D_clr, metadata_class):
        """Validates that RF assigns low importance to the noise feature."""
        results = run_random_forest(
            df_ml_N_D_clr, metadata_class, 'Sample', 'Group',
            'classification', random_state=42
        )
        
        res_a = results.filter(pl.col('Feature') == 'Feat_A')['Importance'][0]
        res_b = results.filter(pl.col('Feature') == 'Feat_B')['Importance'][0]
        res_c = results.filter(pl.col('Feature') == 'Feat_C')['Importance'][0]

        # Signal (A, C) > Noise (B)
        assert res_a > res_b
        assert res_c > res_b
        assert (res_a + res_c) > 0.75 # A and C should explain almost everything
        
        # **BUG FIX**: Use pytest.approx for float comparison
        assert res_b < 0.25

    def test_run_boruta(self, df_ml_N_D_clr, metadata_class):
        """Validates that Boruta Confirms the signal and Rejects the noise."""
        results = run_boruta(
            df_ml_N_D_clr, metadata_class, 'Sample', 'Group',
            random_state=42
        )
        
        # Signal (A, C) should be 'Confirmed'
        assert results.filter(pl.col('Feature') == 'Feat_A')['Decision'][0] in ['Confirmed', 'Tentative']
        assert results.filter(pl.col('Feature') == 'Feat_C')['Decision'][0] in ['Confirmed', 'Tentative']
        
        # Noise (B) should be 'Rejected'
        assert results.filter(pl.col('Feature') == 'Feat_B')['Decision'][0] == 'Rejected'

    def test_prepare_ml_data_no_sample_overlap(self, df_ml_N_D_clr):
        """
        Tests that _prepare_ml_data raises ValueError if no samples
        overlap between the CLR table and metadata.
        """
        mismatched_metadata = pl.DataFrame({
        'Sample': ['S10', 'S11', 'S12', 'S13'], 
        'Group': ['A', 'A', 'B', 'B']
    })
        
        with pytest.raises(ValueError, match="No matching samples found"):
            _prepare_ml_data(
                df_ml_N_D_clr, mismatched_metadata, 'Sample', 
                'Group', 'classification'
            )

    def test_prepare_ml_data_missing_columns(self, df_ml_N_D_clr, metadata_class):
        """
        Tests that _prepare_ml_data raises KeyError if critical
        columns are missing from the inputs.
        """
        # 1. 'sample_id_col' faltando no DataFrame de dados
        with pytest.raises(KeyError, match="Sample ID column 'BadSampleCol' not in wide data"):
            _prepare_ml_data(
                df_ml_N_D_clr, metadata_class, 'BadSampleCol', 
                'Group', 'classification'
            )
            
        # 2. 'sample_id_col' faltando nos Metadados
        with pytest.raises(KeyError, match="Sample ID column 'Sample' not in metadata"):
            _prepare_ml_data(
                df_ml_N_D_clr, 
                metadata_class.rename({"Sample": "WrongName"}), # Renomeia col
                'Sample', 'Group', 'classification'
            )
            
        # 3. 'target_col' faltando nos Metadados
        with pytest.raises(KeyError, match="Target column 'BadGroupCol' not in metadata"):
            _prepare_ml_data(
                df_ml_N_D_clr, metadata_class, 'Sample', 
                'BadGroupCol', 'classification'
            )

    def test_prepare_ml_data_non_numeric_regression(self, df_ml_N_D_clr, metadata_class):
        """
        Tests that _prepare_ml_data raises ValueError if 'regression'
        is requested but the target column is non-numeric (e.g., strings).
        """
        with pytest.raises(ValueError, match="target 'Group' must be numeric"):
            _prepare_ml_data(
                df_ml_N_D_clr, metadata_class, 'Sample', 
                'Group', 'regression'
            )

    def test_unsupervised_feature_prefilter(self):
        """Verifies unsupervised prevalence, variance, and max_features filtering without touching metadata."""
        from pgptracker.stage2_analysis.clustering_ML import unsupervised_feature_prefilter

        df_raw = pl.DataFrame({
            "Sample": [f"S{i}" for i in range(10)],
            "Rare":   [10.0] + [0.0] * 9,                     # prevalence 0.1 < 0.3 -> dropped
            "Const":  [5.0] * 10,                             # variance 0.0 < 0.01 -> dropped
            "LowVar": [1.0, 1.3] * 5,                         # variance 0.0225 >= 0.01 -> kept, then dropped by max_features=2
            "MidVar": [1.0, 2.0] * 5,                         # variance 0.25 -> top 2
            "HiVar":  [0.0, 10.0] * 5,                        # variance 25.0 -> top 1
        })
        df_clr = df_raw.clone()

        df_filt, kept = unsupervised_feature_prefilter(
            df_clr,
            sample_id_col="Sample",
            df_wide_N_D_raw=df_raw,
            min_prevalence=0.3,
            min_variance=0.01,
            max_features=2,
        )

        assert kept == ["HiVar", "MidVar"]
        assert df_filt.columns == ["Sample", "HiVar", "MidVar"]

    def test_no_leakage_shuffled_y_supervised_cv_pipeline(self):
        """
        Anti-leakage test: on pure high-dimensional Gaussian noise (N=40, D=500)
        with shuffled balanced binary labels y, supervised screening inside nested CV
        must remain near chance (~0.5) rather than inflating accuracy via leakage.
        """
        from pgptracker.stage2_analysis.clustering_ML import run_supervised_cv_pipeline

        rng = np.random.default_rng(12345)
        n_samples, n_features = 40, 500
        X_noise = rng.normal(size=(n_samples, n_features))
        y_labels = np.array(["A"] * (n_samples // 2) + ["B"] * (n_samples // 2))
        rng.shuffle(y_labels)

        samples = [f"S{i:02d}" for i in range(n_samples)]
        df_clr = pl.DataFrame(
            {"Sample": samples, **{f"F{j:03d}": X_noise[:, j] for j in range(n_features)}}
        )
        meta = pl.DataFrame({"Sample": samples, "Group": y_labels.tolist()})

        imp_df, summary = run_supervised_cv_pipeline(
            df_clr,
            meta,
            sample_id_col="Sample",
            target_col="Group",
            analysis_type="classification",
            max_features=20,
            n_splits=5,
            inner_splits=3,
            random_state=42,
            n_jobs=1,
        )

        assert imp_df.height == n_features
        assert summary["mode"] == "supervised_nested_cv"
        assert len(summary["cv_scores"]) == 5
        # Without leakage on shuffled y, accuracy stays near 0.5 (well below leaky ~0.95)
        assert summary["cv_mean"] < 0.75

    def test_run_boruta_max_depth_max_iter_n_jobs(self, df_ml_N_D_clr, metadata_class, mocker):
        """Verifies run_boruta uses max_depth=5 by default and forwards max_iter and n_jobs."""
        from pgptracker.stage2_analysis import clustering_ML

        rf_spy = mocker.spy(clustering_ML, "RandomForestClassifier")
        boruta_spy = mocker.spy(clustering_ML, "BorutaPy")

        res = run_boruta(
            df_ml_N_D_clr,
            metadata_class,
            "Sample",
            "Group",
            random_state=42,
            max_iter=25,
            n_jobs=1,
        )

        assert res.height == 3
        rf_kwargs = rf_spy.call_args.kwargs
        assert rf_kwargs["max_depth"] == 5
        assert rf_kwargs["n_jobs"] == 1
        boruta_kwargs = boruta_spy.call_args.kwargs
        assert boruta_kwargs["max_iter"] == 25

    def test_run_supervised_cv_pipeline_scoped_warning_suppression(self, monkeypatch):
        """
        Verifies run_supervised_cv_pipeline suppresses known constant-feature warnings
        from f_classif without swallowing unrelated UserWarnings.
        """
        import warnings
        from pgptracker.stage2_analysis import clustering_ML

        samples = [f"S{i}" for i in range(10)]
        df_const = pl.DataFrame({
            "Sample": samples,
            "ConstFeat": [1.0] * 10,
            "SignalFeat": [1.0, 1.1, 1.2, 1.0, 1.3, 9.0, 9.1, 8.9, 9.2, 9.0],
        })
        meta = pl.DataFrame({"Sample": samples, "Group": ["A"] * 5 + ["B"] * 5})

        # 1. Constant feature warnings from f_classif are suppressed
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clustering_ML.run_supervised_cv_pipeline(
                df_const, meta, "Sample", "Group", "classification",
                max_features=2, n_splits=2, inner_splits=2, random_state=42, n_jobs=1,
            )
        assert not any("are constant" in str(w.message) for w in caught)

        # 2. Unrelated UserWarning is NOT suppressed
        orig_f_classif = clustering_ML.f_classif

        def noisy_f_classif(X, y):
            warnings.warn("custom unrelated warning", UserWarning)
            return orig_f_classif(X, y)

        monkeypatch.setattr(clustering_ML, "f_classif", noisy_f_classif)
        with warnings.catch_warnings(record=True) as caught_custom:
            warnings.simplefilter("always")
            clustering_ML.run_supervised_cv_pipeline(
                df_const, meta, "Sample", "Group", "classification",
                max_features=2, n_splits=2, inner_splits=2, random_state=42, n_jobs=1,
            )
        assert any("custom unrelated warning" in str(w.message) for w in caught_custom)


def _reference_unsupervised_prefilter(
    df_wide_N_D_clr: pl.DataFrame,
    sample_id_col: str = "Sample",
    df_wide_N_D_raw=None,
    min_prevalence: float = 0.1,
    min_variance: float = 0.0,
    max_features=2000,
):
    """Exact pre-v1.5.1 naive reference implementation for numerical equivalence tests."""
    feature_cols = [c for c in df_wide_N_D_clr.columns if c != sample_id_col]
    kept_cols = list(feature_cols)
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
                    kept_cols = [c for c, prev in zip(shared_cols, prevalence) if prev >= min_prevalence]
        else:
            clr_mat = df_wide_N_D_clr.select(kept_cols).to_numpy().astype(np.float64, copy=False)
            prevalence = np.mean(clr_mat != 0.0, axis=0)
            kept_cols = [c for c, prev in zip(kept_cols, prevalence) if prev >= min_prevalence]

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

    if not kept_cols:
        kept_cols = list(feature_cols)
        if max_features is not None and max_features > 0 and len(kept_cols) > max_features:
            X_all = df_wide_N_D_clr.select(kept_cols).to_numpy().astype(np.float64, copy=False)
            variances = np.var(X_all, axis=0)
            top_idx = np.argsort(-variances, kind="mergesort")[:max_features]
            kept_cols = [kept_cols[i] for i in top_idx]

    return df_wide_N_D_clr.select([sample_id_col] + kept_cols), kept_cols


class TestUnsupervisedPrefilterEquivalence:
    def test_exact_equivalence_across_modes_ties_nans_and_reordered_raw(self, monkeypatch):
        from pgptracker.stage2_analysis import clustering_ML

        # Force multiple column blocks to exercise block boundaries
        monkeypatch.setattr(clustering_ML, "_PREFILTER_COL_BLOCK_SIZE", 4)

        rng = np.random.default_rng(123)
        samples = [f"S{i}" for i in range(12)]
        clr_dict = {"Sample": samples}
        raw_dict = {"Sample": list(reversed(samples))}

        # Include normal features, exact variance ties, zero-variance, sparse, and NaN
        for j in range(10):
            vals = rng.normal(loc=0.0, scale=1.0 + 0.1 * j, size=12)
            clr_dict[f"F_{j}"] = vals.tolist()
            raw_vals = np.where(rng.random(12) > 0.3, rng.integers(1, 50, size=12), 0).astype(float)
            raw_dict[f"F_{j}"] = list(reversed(raw_vals.tolist()))

        # Exact tie pair
        tie_vals = [1.0, -1.0, 2.0, -2.0, 1.0, -1.0, 2.0, -2.0, 1.0, -1.0, 2.0, -2.0]
        clr_dict["Tie_A"] = list(tie_vals)
        clr_dict["Tie_B"] = list(tie_vals)
        raw_dict["Tie_A"] = [5.0] * 12
        raw_dict["Tie_B"] = [5.0] * 12

        # Zero variance and NaN column
        clr_dict["Const_Zero"] = [0.0] * 12
        raw_dict["Const_Zero"] = [0.0] * 12
        clr_dict["Has_NaN"] = [1.0, float("nan"), 2.0, -1.0] * 3
        raw_dict["Has_NaN"] = [1.0, 0.0, 2.0, 3.0] * 3

        df_clr = pl.DataFrame(clr_dict)
        df_raw = pl.DataFrame(raw_dict)

        cases = [
            # Step 4a: raw prevalence, no variance filter, no cap
            dict(df_wide_N_D_raw=df_raw, min_prevalence=0.25, min_variance=0.0, max_features=None),
            # Step 4b: CLR-only variance cap (no prevalence filter)
            dict(df_wide_N_D_raw=None, min_prevalence=0.0, min_variance=0.0, max_features=5),
            # Combined CLR prevalence + variance + cap (single-pass branch)
            dict(df_wide_N_D_raw=None, min_prevalence=0.5, min_variance=0.5, max_features=6),
            # Combined raw prevalence + variance + cap
            dict(df_wide_N_D_raw=df_raw, min_prevalence=0.3, min_variance=0.5, max_features=6),
            # Guard-rail fallback when thresholds remove everything
            dict(df_wide_N_D_raw=df_raw, min_prevalence=0.99, min_variance=1e9, max_features=4),
        ]

        for kwargs in cases:
            ref_df, ref_feats = _reference_unsupervised_prefilter(df_clr, sample_id_col="Sample", **kwargs)
            opt_df, opt_feats = clustering_ML.unsupervised_feature_prefilter(df_clr, sample_id_col="Sample", **kwargs)
            assert opt_feats == ref_feats
            assert opt_df.columns == ref_df.columns
            np.testing.assert_array_equal(
                opt_df.select(opt_feats).to_numpy(),
                ref_df.select(ref_feats).to_numpy(),
            )

    def test_prefilter_is_recorded_by_profile_memory(self):
        from pgptracker.stage2_analysis.clustering_ML import unsupervised_feature_prefilter
        from pgptracker.utils.profiling_tools.profiler import MemoryProfiler

        df_clr = pl.DataFrame({
            "Sample": ["S1", "S2", "S3", "S4"],
            "F1": [1.0, 2.0, 3.0, 4.0],
            "F2": [0.0, 0.0, 0.0, 0.0],
        })

        MemoryProfiler.clear_profiles()
        MemoryProfiler.enable()
        try:
            _, kept = unsupervised_feature_prefilter(
                df_clr, sample_id_col="Sample", min_prevalence=0.1, min_variance=0.0, max_features=1
            )
            profiles = MemoryProfiler.get_profiles()
        finally:
            MemoryProfiler.disable()
            MemoryProfiler.clear_profiles()

        assert kept == ["F1"]
        assert any(p.function_name == "unsupervised_feature_prefilter" for p in profiles)


class TestSingletonClassesAndOOFMetrics:
    def test_singleton_class_filtered_with_warning_in_cv_and_nested_cv(self):
        """
        Reproduces PRJNA686132 singleton scenario ('not applicable' / 'inoculum' with n=1)
        alongside well-populated classes: emits warning, excludes singleton from StratifiedKFold,
        and computes valid out-of-fold metrics without crashing.
        """
        import warnings
        from pgptracker.stage2_analysis.clustering_ML import (
            evaluate_cv_metrics,
            run_supervised_cv_pipeline,
        )

        rng = np.random.default_rng(42)
        labels = ["root"] * 6 + ["rhizosphere"] * 6 + ["bulk"] * 4 + ["inoculum"] * 1
        n = len(labels)
        samples = [f"S{i:02d}" for i in range(n)]
        signal = np.array([5.0] * 6 + [0.0] * 6 + [-5.0] * 4 + [2.0])
        df_clr = pl.DataFrame({
            "Sample": samples,
            "F_sig": signal + rng.normal(0.0, 0.2, size=n),
            "F_noise1": rng.normal(0.0, 1.0, size=n),
            "F_noise2": rng.normal(0.0, 1.0, size=n),
        })
        meta = pl.DataFrame({"Sample": samples, "sample_type": labels})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cv_res = evaluate_cv_metrics(
                df_clr, meta, "Sample", "sample_type", "classification",
                n_splits=5, random_state=42, n_jobs=1,
            )

        assert cv_res["status"] == "ok"
        assert cv_res["dropped_singleton_classes"] == {"inoculum": 1}
        assert cv_res["n_splits_used"] == 4  # adjusted to minority class 'bulk' (n=4)
        assert cv_res["n_samples_evaluated"] == 16
        assert any("inoculum" in str(w.message) for w in caught)
        metrics = cv_res["metrics"]
        assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
        assert 0.0 <= metrics["f1_macro"] <= 1.0
        assert 0.0 <= metrics["roc_auc"] <= 1.0
        assert 0.0 <= metrics["auprc"] <= 1.0

        with warnings.catch_warnings(record=True) as caught_sup:
            warnings.simplefilter("always")
            _, sup_summary = run_supervised_cv_pipeline(
                df_clr, meta, "Sample", "sample_type", "classification",
                max_features=3, n_splits=5, inner_splits=3, random_state=42, n_jobs=1,
            )
        assert sup_summary["dropped_singleton_classes"] == {"inoculum": 1}
        assert sup_summary["outer_splits"] == 4
        assert len(sup_summary["cv_scores"]) == 4
        assert any("inoculum" in str(w.message) for w in caught_sup)

    def test_singleton_only_leaves_insufficient_classes_skips_cv_cleanly(self):
        """When dropping n=1 classes leaves < 2 valid classes, CV skips cleanly without crashing."""
        import warnings
        from pgptracker.stage2_analysis.clustering_ML import evaluate_cv_metrics

        samples = [f"S{i}" for i in range(6)]
        df_clr = pl.DataFrame({"Sample": samples, "F1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
        meta = pl.DataFrame({"Sample": samples, "Group": ["A", "A", "A", "A", "A", "not applicable"]})

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cv_res = evaluate_cv_metrics(
                df_clr, meta, "Sample", "Group", "classification", n_splits=5, n_jobs=1
            )
        assert cv_res["status"] == "skipped"
        assert cv_res["dropped_singleton_classes"] == {"not applicable": 1}
        assert cv_res["n_splits_used"] == 0
        assert any("not applicable" in str(w.message) for w in caught)

    def test_evaluate_cv_metrics_regression_and_boruta_max_depth_validation(self, df_ml_N_D_clr, metadata_reg, metadata_class):
        from pgptracker.stage2_analysis.clustering_ML import evaluate_cv_metrics

        cv_reg = evaluate_cv_metrics(
            df_ml_N_D_clr, metadata_reg, "Sample", "Value", "regression",
            n_splits=3, random_state=42, n_jobs=1,
        )
        assert cv_reg["status"] == "ok"
        assert cv_reg["n_splits_used"] == 3
        assert cv_reg["metrics"]["r2"] > 0.5
        assert cv_reg["metrics"]["rmse"] >= 0.0
        assert cv_reg["metrics"]["mae"] >= 0.0

        with pytest.raises(ValueError, match="max_depth"):
            run_boruta(df_ml_N_D_clr, metadata_class, "Sample", "Group", max_depth=0)

