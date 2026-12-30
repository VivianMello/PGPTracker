import pytest
import polars as pl
import numpy as np
from typing import cast, List
from pgptracker.stage2_analysis.diversity import (
    calculate_alpha_diversity,
    calculate_beta_diversity,
    permanova_test,
    AlphaMetric)

# run with: pytest tests/unit/test_diversity.py -v

# --- Test Data (NEW: N×D Format) ---

@pytest.fixture
def df_raw_wide_N_D():
    """
    N×D (samples x features) table of raw counts.
    S1: 2 features, S2: 2 features, S3: 3 features
    S1 and S2 share no features
    """
    return pl.DataFrame({
        'Sample': ['S1', 'S2', 'S3'],
        'Feat_A': [10, 0, 1],
        'Feat_B': [10, 5, 1],
        'Feat_C': [0, 5, 1],
    })

@pytest.fixture
def df_clr_wide_N_D():
    """
    N×D (samples x features) CLR table.
    """
    return pl.DataFrame({
        'Sample': ['S1', 'S2', 'S3'],
        'Feat_A': [0.5, -0.2, 0.1],
        'Feat_B': [-0.1, 0.3, -0.3],
        'Feat_C': [-0.4, -0.1, 0.2],
    })

@pytest.fixture
def metadata():
    return pl.DataFrame({
        'SampleID': ['S1', 'S2', 'S3'],
        'Group': ['A', 'A', 'B']})

@pytest.fixture
def dist_matrix(df_clr_wide_N_D):
    # Pass N×D table
    dm = calculate_beta_diversity(df_clr_wide_N_D, 'Sample', 'aitchison')
    return dm

# --- Tests ---

class TestDiversity:

    def test_calculate_alpha_diversity_numeric(self, df_raw_wide_N_D):
        """Validates the numerical values of alpha diversity."""
        metrics_str = ['observed_features', 'shannon']
        metrics = cast(List[AlphaMetric], metrics_str)
        
        # Pass N×D table
        results = calculate_alpha_diversity(df_raw_wide_N_D, 'Sample', metrics)
        
        # Validate Observed Features
        obs_feat = results.filter(pl.col('Metric') == 'observed_features')
        assert obs_feat.filter(pl.col('Sample') == 'S1')['Value'][0] == 2.0
        assert obs_feat.filter(pl.col('Sample') == 'S2')['Value'][0] == 2.0
        assert obs_feat.filter(pl.col('Sample') == 'S3')['Value'][0] == 3.0
        
        # **BUG FIX**: Test now passes because script uses log2
        shannon = results.filter(pl.col('Metric') == 'shannon')
        # [10, 10, 0] -> 1.0 (log2)
        assert shannon.filter(pl.col('Sample') == 'S1')['Value'][0] == pytest.approx(1.0)
        # [1, 1, 1] -> 1.5849... (log2)
        assert shannon.filter(pl.col('Sample') == 'S3')['Value'][0] == pytest.approx(1.5849625)

    def test_calculate_beta_braycurtis_numeric(self, df_raw_wide_N_D):
        """Validates the Bray-Curtis distance calculation."""
        # Pass N×D table
        dm = calculate_beta_diversity(df_raw_wide_N_D, 'Sample', 'braycurtis')
        
        # S1=[10, 10, 0] vs S2=[0, 5, 5]
        # Dist = 0.666...
        assert dm['S1', 'S2'] == pytest.approx(0.666666, abs=1e-5)

    def test_calculate_beta_aitchison_numeric(self, df_clr_wide_N_D):
        """Validates that Aitchison is Euclidean distance on CLR data."""
        # Pass N×D table
        dm = calculate_beta_diversity(df_clr_wide_N_D, 'Sample', 'aitchison')

        # S1_clr = [0.5, -0.1, -0.4]
        # S2_clr = [-0.2, 0.3, -0.1]
        # Dist = sqrt(0.74)
        assert dm['S1', 'S2'] == pytest.approx(np.sqrt(0.74))

    def test_permanova(self, df_raw_wide_N_D, metadata):
        """Tests that PERMANOVA runs and returns the correct key."""
        dm = calculate_beta_diversity(df_raw_wide_N_D, 'Sample', 'braycurtis')
        
        results = permanova_test(
            distance_matrix=dm,
            metadata=metadata,
            sample_id_col='SampleID',
            formula="~Group"
        )
        
        # **BUG FIX**: Test now passes because script uses 'p_value'
        assert 'p_value' in results
        assert 'test_statistic' in results
        assert results['p_value'] > 0.3 # p-value for 3 samples

    def test_calculate_alpha_diversity_metrics_coverage(self):
            """
            Validates all alpha diversity metrics with simple, known data.
            """
            df_cov = pl.DataFrame({
                'Sample': ['S1', 'S2'],
                'Feat_A': [10, 100],
                'Feat_B': [10, 0],
            })
            
            metrics_str = ['shannon', 'simpson', 'pielou_e', 'observed_features']
            metrics = cast(List[AlphaMetric], metrics_str)
            
            results = calculate_alpha_diversity(df_cov, 'Sample', metrics)

            # S1 Results (Perfect Evenness)
            s1_res = results.filter(pl.col('Sample') == 'S1').pivot(
                values="Value", index="Sample", on="Metric"
            )
            assert s1_res['observed_features'][0] == 2.0
            # **BUG FIX**: Test now passes because script uses log2
            assert s1_res['shannon'][0] == pytest.approx(1.0)      # H = log2(2)
            assert s1_res['simpson'][0] == pytest.approx(0.5)      # 1 - (0.5^2 + 0.5^2)
            assert s1_res['pielou_e'][0] == pytest.approx(1.0)      # J = H / log2(S)

            # S2 Results (No Evenness)
            s2_res = results.filter(pl.col('Sample') == 'S2').pivot(
                values="Value", index="Sample", on="Metric"
            )
            assert s2_res['observed_features'][0] == 1.0 # Only 1 feature observed
            assert s2_res['shannon'][0] == pytest.approx(0.0)
            assert s2_res['simpson'][0] == pytest.approx(0.0)      # 1 - (1^2 + 0^2)
            assert s2_res['pielou_e'][0] is None                   # Pielou is undefined when S < 2

    def test_calculate_beta_jaccard_numeric(self):
        """Validates the Jaccard distance calculation."""
        df_jac = pl.DataFrame({
            'Sample': ['S1', 'S2'],
            'Feat_A': [10, 10],
            'Feat_B': [10, 0],
            'Feat_C': [0, 10],
        })
        dm = calculate_beta_diversity(df_jac, 'Sample', 'jaccard')
        
        # S1=[10, 10, 0] vs S2=[10, 0, 10]
        # Jaccard Distance = 0.666...
        assert dm['S1', 'S2'] == pytest.approx(0.666666, abs=1e-5)

    def test_permanova_mismatched_metadata(self, dist_matrix, metadata):
        """
        Tests that PERMANOVA raises ValueError if metadata IDs
        do not match the distance matrix IDs.
        """
        bad_metadata = pl.DataFrame({
            'SampleID': ['S1', 'S2', 'S99'], # S99 does not match S3
            'Group': ['A', 'A', 'B']})
        
        with pytest.raises(ValueError, match="Metadata is missing SampleIDs"):
            permanova_test(
                dist_matrix,
                bad_metadata,
                sample_id_col='SampleID',
                formula="~Group")

    def test_permanova_bad_formula_column(self, dist_matrix, metadata):
        """
        Tests that PERMANOVA raises ValueError if the formula
        contains a column name not in the metadata.
        """
        # **BUG FIX**: Updated match string to the actual error
        with pytest.raises(ValueError, match="Column 'NonExistentColumn' not in DataFrame"):
            permanova_test(
                dist_matrix,
                metadata,
                sample_id_col='SampleID',
                formula="~NonExistentColumn")

    def test_aitchison_pdist_equivalence_with_pairwise_euclidean(self):
        """Verifies pdist/squareform Aitchison matches pairwise scipy euclidean on CLR data."""
        from scipy.spatial.distance import euclidean

        rng = np.random.default_rng(2026)
        n_samples, n_feats = 8, 25
        mat = rng.normal(loc=0.0, scale=2.5, size=(n_samples, n_feats))
        mat -= mat.mean(axis=1, keepdims=True)
        samples = [f"S{i}" for i in range(n_samples)]
        df_clr = pl.DataFrame(
            {"Sample": samples, **{f"F{j}": mat[:, j] for j in range(n_feats)}}
        )

        dm = calculate_beta_diversity(df_clr, "Sample", "aitchison")
        for i in range(n_samples):
            for j in range(n_samples):
                expected = euclidean(mat[i], mat[j])
                assert dm[samples[i], samples[j]] == pytest.approx(expected, abs=1e-12)

    def test_permanova_r_squared_and_native_python_scalars(self):
        """Verifies exact PERMANOVA R^2 (SS_between / SS_total) and native scalar serialization."""
        from skbio.stats.distance import DistanceMatrix

        # Known 1D Euclidean distance matrix: Group A = [0, 2], Group B = [10, 12]
        # Group means: 1 and 11, grand mean: 6
        # SS_within = (1^2 + 1^2) + (1^2 + 1^2) = 4
        # SS_between = 2*(1-6)^2 + 2*(11-6)^2 = 100
        # SS_total = 104, R^2 = 100 / 104
        coords = np.array([0.0, 2.0, 10.0, 12.0])
        dmat = np.abs(coords[:, None] - coords[None, :])
        dm = DistanceMatrix(dmat, ids=["S1", "S2", "S3", "S4"])
        meta = pl.DataFrame({
            "Sample": ["S1", "S2", "S3", "S4"],
            "Group": ["A", "A", "B", "B"],
        })

        res = permanova_test(dm, meta, sample_id_col="Sample", formula="~Group")

        assert type(res["p_value"]) is float
        assert type(res["test_statistic"]) is float
        assert type(res["r_squared"]) is float
        assert type(res["permutations"]) is int
        assert "np.float" not in str(res)
        assert "np.int" not in str(res)

        expected_r2 = 100.0 / 104.0
        assert res["r_squared"] == pytest.approx(expected_r2, abs=1e-12)
        # Verify exact algebraic identity with pseudo-F: R^2 = F*(G-1) / (F*(G-1) + (N-G))
        f_stat = res["test_statistic"]
        assert res["r_squared"] == pytest.approx(f_stat / (f_stat + 2.0), abs=1e-12)

    def test_permanova_deterministic_seed(self):
        """Verifies permanova_test passes seed deterministically and records it."""
        from skbio.stats.distance import DistanceMatrix

        dmat = np.array([
            [0.0, 1.0, 2.5, 3.0, 1.8, 2.2],
            [1.0, 0.0, 2.1, 2.7, 1.5, 2.0],
            [2.5, 2.1, 0.0, 0.9, 1.4, 1.1],
            [3.0, 2.7, 0.9, 0.0, 1.9, 1.3],
            [1.8, 1.5, 1.4, 1.9, 0.0, 0.8],
            [2.2, 2.0, 1.1, 1.3, 0.8, 0.0],
        ])
        ids = ["S1", "S2", "S3", "S4", "S5", "S6"]
        dm = DistanceMatrix(dmat, ids=ids)
        meta = pl.DataFrame({"Sample": ids, "Group": ["A", "A", "B", "B", "C", "C"]})

        r1 = permanova_test(dm, meta, "Sample", "~Group", seed=42)
        r2 = permanova_test(dm, meta, "Sample", "~Group", seed=42)
        assert r1["seed"] == 42
        assert r1["p_value"] == r2["p_value"]
        assert r1["test_statistic"] == r2["test_statistic"]

    def test_beta_diversity_explicit_d_n_orientation(self):
        """Regression test for BUG-ST2-001: explicit D_N orientation returns sample IDs, not feature IDs."""
        df_dn = pl.DataFrame({
            "Feature": ["F1", "F2", "F3"],
            "S1": [0.5, -0.1, -0.4],
            "S2": [-0.2, 0.3, -0.1],
            "S3": [0.1, -0.3, 0.2],
        })
        dm = calculate_beta_diversity(df_dn, "Feature", "aitchison", orientation="D_N")
        assert list(dm.ids) == ["S1", "S2", "S3"]
        assert dm["S1", "S2"] == pytest.approx(np.sqrt(0.74))

    def test_pielou_evenness_all_zero_sample_is_none(self):
        """Regression test for BUG-ST2-002: pielou_e must return None for S=0 consistently with S=1."""
        df_zero = pl.DataFrame({
            "Sample": ["S_zero", "S_one", "S_two"],
            "F1": [0, 10, 10],
            "F2": [0, 0, 10],
        })
        res = calculate_alpha_diversity(df_zero, "Sample", ["pielou_e"])
        val_map = dict(zip(res["Sample"].to_list(), res["Value"].to_list()))
        assert val_map["S_zero"] is None
        assert val_map["S_one"] is None
        assert val_map["S_two"] == pytest.approx(1.0)

    def test_permanova_exact_repeatability_under_ties(self):
        """Regression test for BUG-ST2-004: deterministic single-threaded PERMANOVA has zero p-value jitter."""
        from skbio.stats.distance import DistanceMatrix

        dmat = np.array(
            [
                [0, 1, 2, 3, 4, 5],
                [1, 0, 1, 2, 3, 4],
                [2, 1, 0, 1, 2, 3],
                [3, 2, 1, 0, 1, 2],
                [4, 3, 2, 1, 0, 1],
                [5, 4, 3, 2, 1, 0],
            ],
            dtype=np.float64,
        )
        ids = ["S1", "S2", "S3", "S4", "S5", "S6"]
        dm = DistanceMatrix(dmat, ids=ids)
        meta = pl.DataFrame({"Sample": ids, "Group": ["A", "A", "B", "B", "B", "A"]})

        runs = [permanova_test(dm, meta, "Sample", "~Group", seed=42) for _ in range(5)]
        stats = {r["test_statistic"] for r in runs}
        pvals = {r["p_value"] for r in runs}
        r2s = {r["r_squared"] for r in runs}
        assert len(stats) == 1
        assert len(pvals) == 1
        assert len(r2s) == 1
        assert next(iter(stats)) == pytest.approx(0.375, abs=1e-12)


class TestAlphaDiversitySchemaRegression:
    """Regression test for BUG-C01: n >= 100 integer observed_features must not truncate floats."""

    def test_n150_preserves_float64_values(self):
        rng = np.random.default_rng(123)
        n_samples = 150
        n_features = 43
        counts = rng.integers(10, 500, size=(n_samples, n_features)).astype(np.float64)
        sample_ids = [f"S{i:03d}" for i in range(n_samples)]
        data = {"Sample": sample_ids}
        for j in range(n_features):
            data[f"F{j:02d}"] = counts[:, j]
        df_raw = pl.DataFrame(data)

        res = calculate_alpha_diversity(
            df_raw,
            sample_id_col="Sample",
            metrics=["observed_features", "shannon", "pielou_e", "simpson"],
        )

        assert res.schema["Value"] == pl.Float64
        for metric in ("shannon", "pielou_e", "simpson"):
            vals = res.filter(pl.col("Metric") == metric).get_column("Value").to_numpy()
            assert vals.size == n_samples
            assert np.all(np.isfinite(vals))
            assert np.any(np.abs(vals - np.round(vals)) > 1e-4), (
                f"Metric '{metric}' appears truncated to integers for n={n_samples}"
            )
        sh_vals = res.filter(pl.col("Metric") == "shannon").get_column("Value").to_numpy()
        assert sh_vals.min() > 4.0 and len(np.unique(np.round(sh_vals, 6))) > 10
        pe_vals = res.filter(pl.col("Metric") == "pielou_e").get_column("Value").to_numpy()
        assert 0.5 < pe_vals.mean() < 1.0
        si_vals = res.filter(pl.col("Metric") == "simpson").get_column("Value").to_numpy()
        assert 0.5 < si_vals.mean() < 1.0
