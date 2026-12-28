import pytest
import polars as pl
import numpy as np
from pgptracker.stage2_analysis.statistics import (
    kruskal_wallis_test, mann_whitney_u_test,
    cliffs_delta, fdr_correction)

# run with: pytest tests/unit/test_statistics.py -v
# --- Test Data ---

@pytest.fixture
def df_wide_N_D_stats():
    """
    N×D (samples x features) table.
    PGPT_1: Groups clearly separated
    PGPT_2: Groups mixed
    """
    return pl.DataFrame({
        "Sample": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "PGPT_1": [1.0, 2.0, 3.0, 8.0, 9.0, 10.0],
        "PGPT_2": [1.0, 10.0, 2.0, 9.0, 3.0, 11.0],
    })

@pytest.fixture
def metadata_stats():
    return pl.DataFrame({
        "Sample": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "Group": ['A', 'A', 'A', 'B', 'B', 'B']
    })

# --- Tests ---

class TestStatistics:

    def test_kruskal_wallis(self, df_wide_N_D_stats, metadata_stats):
        """Validates the numerical output of Kruskal-Wallis."""
        results = kruskal_wallis_test(
            df_wide_N_D_stats,
            metadata_stats,
            sample_id_col='Sample',
            feature_col='Feature',
            group_col='Group',
            value_col='Value'
        )
        
        assert results.shape == (2, 4)
        assert "epsilon_sq" in results.columns
        
        res_p1 = results.filter(pl.col('Feature') == 'PGPT_1')
        res_p2 = results.filter(pl.col('Feature') == 'PGPT_2')

        # PGPT_1: Groups are perfectly separated -> low p-value
        # **BUG FIX**: Updated p-value to match scipy's output
        assert res_p1['p_value'][0] == pytest.approx(0.0495346)
        expected_eps1 = np.clip((res_p1['test_statistic'][0] - 2 + 1) / (6 - 2), 0.0, 1.0)
        assert res_p1['epsilon_sq'][0] == pytest.approx(expected_eps1, abs=1e-12)
        
        # PGPT_2: Groups are mixed -> high p-value
        assert res_p2['p_value'][0] == pytest.approx(0.2752335)
        expected_eps2 = np.clip((res_p2['test_statistic'][0] - 2 + 1) / (6 - 2), 0.0, 1.0)
        assert res_p2['epsilon_sq'][0] == pytest.approx(expected_eps2, abs=1e-12)

    def test_mann_whitney_u(self, df_wide_N_D_stats, metadata_stats):
        """Validates the numerical output of Mann-Whitney U."""
        results = mann_whitney_u_test(
            df_wide_N_D_stats,
            metadata_stats,
            sample_id_col='Sample',
            feature_col='Feature',
            group_col='Group',
            value_col='Value',
            group_1='A',
            group_2='B'
        )
        
        assert results.shape == (2, 4)
        assert "cliffs_delta" in results.columns
        
        res_p1 = results.filter(pl.col('Feature') == 'PGPT_1')
        res_p2 = results.filter(pl.col('Feature') == 'PGPT_2')

        assert res_p1['p_value'][0] == pytest.approx(0.1)
        assert res_p1['cliffs_delta'][0] == pytest.approx(-1.0)
        assert res_p2['p_value'][0] == pytest.approx(0.4)
        assert res_p2['cliffs_delta'][0] == pytest.approx(
            cliffs_delta(np.array([1.0, 10.0, 2.0]), np.array([9.0, 3.0, 11.0]))
        )

    @pytest.mark.parametrize("g1, g2, expected_delta", [
        # Case 1: Perfect separation (G2 > G1)
        (np.array([1, 2, 3]), np.array([4, 5, 6]), -1.0),
        # Case 2: Perfect separation (G1 > G2)
        (np.array([10, 20]), np.array([1, 2]), 1.0),
        # Case 3: No dominance (perfect tie)
        (np.array([1, 5]), np.array([2, 4]), 0.0),
        # Case 4: Partial dominance (Corrected)
        # (-1*4 + 1*2) / 6 = -2 / 6 = -0.333...
        (np.array([1, 2, 5]), np.array([3, 4]), -0.333333333),])
    
    def test_cliffs_delta_numeric(self, g1, g2, expected_delta):
        """Validates the numerical calculation of Cliff's Delta."""
        delta = cliffs_delta(g1, g2)
        assert delta == pytest.approx(expected_delta)

    def test_fdr_correction(self):
        """Validates the FDR (Benjamini-Hochberg) calculation."""
        pvals = pl.Series("p_value", [0.01, 0.03, 0.5, 0.02, None])
        
        # Expected: [0.04, 0.04, 0.5, 0.04, None]
        expected_list = [0.04, 0.04, 0.5, 0.04, None]
        
        qvals = fdr_correction(pvals, method='fdr_bh')
        qvals_list = qvals.to_list()
        
        assert qvals_list[0] == pytest.approx(expected_list[0])
        assert qvals_list[1] == pytest.approx(expected_list[1])
        assert qvals_list[2] == pytest.approx(expected_list[2])
        assert qvals_list[3] == pytest.approx(expected_list[3])
        assert np.isnan(qvals_list[4])

    def test_mann_whitney_u_single_group(self, df_wide_N_D_stats, metadata_stats):
        """
        Tests that MWU returns NaN when only one group is present.
        """
        df_one_group = df_wide_N_D_stats.filter(pl.col('Sample').is_in(['S1', 'S2', 'S3']))
        
        results = mann_whitney_u_test(
            df_one_group,
            metadata_stats, # Pass full metadata, filter happens inside
            sample_id_col='Sample',
            feature_col='Feature',
            group_col='Group',
            value_col='Value',
            group_1='A',
            group_2='B') # Group B does not exist in the filtered input
        
        # **BUG FIX**: Use np.isnan() to check for nan, not 'is None'
        assert np.isnan(results.filter(pl.col('Feature') == 'PGPT_1')['p_value'][0])
        assert np.isnan(results.filter(pl.col('Feature') == 'PGPT_2')['p_value'][0])

    def test_fdr_correction_empty_input(self):
        """
        Tests that fdr_correction returns an empty Series
        when given an empty Series.
        """
        pvals = pl.Series("p_value", [], dtype=pl.Float64)
        expected = pl.Series("q_value", [], dtype=pl.Float64)
        
        qvals = fdr_correction(pvals)
        
        assert qvals.equals(expected)

    def test_cliffs_delta_empty_input(self):
        """Tests that Cliff's Delta returns NaN if one group is empty."""
        g1 = np.array([1, 2, 3])
        g2_empty = np.array([])
        
        delta = cliffs_delta(g1, g2_empty)
        assert np.isnan(delta)

    def test_fdr_correction_with_nan_values(self):
        """Ensures float NaN p-values do not poison valid q-values during BH FDR correction."""
        pvals = pl.Series("p_value", [0.01, float("nan"), 0.02, 0.5, None])
        qvals = fdr_correction(pvals, method="fdr_bh").to_list()

        # Valid p-values [0.01, 0.02, 0.5] -> BH q-values [0.03, 0.03, 0.5]
        assert qvals[0] == pytest.approx(0.03)
        assert np.isnan(qvals[1])
        assert qvals[2] == pytest.approx(0.03)
        assert qvals[3] == pytest.approx(0.5)
        assert np.isnan(qvals[4])

        all_nan = pl.Series("p_value", [float("nan"), float("nan")])
        qvals_all_nan = fdr_correction(all_nan, method="fdr_bh").to_list()
        assert all(np.isnan(v) for v in qvals_all_nan)

    def test_kruskal_wallis_vectorized_equivalence_ties_const_and_nan(self):
        """
        Verifies vectorized kruskal_wallis_test matches scipy.stats.kruskal
        across normal, tied, constant (NaN), and NaN-containing (fallback) columns.
        """
        import scipy.stats as ss

        rng = np.random.default_rng(123)
        samples = [f"S{i}" for i in range(18)]
        groups = ["G1"] * 6 + ["G2"] * 6 + ["G3"] * 6
        meta = pl.DataFrame({"Sample": samples, "Group": groups})

        col_norm = rng.normal(size=18)
        col_ties = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0,
                             2.0, 2.0, 4.0, 4.0, 5.0, 5.0,
                             5.0, 5.0, 6.0, 6.0, 6.0, 6.0])
        col_const = np.full(18, 7.5)
        col_nan = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0,
                            6.0, 7.0, 8.0, 9.0, 10.0, 11.0,
                            12.0, 13.0, 14.0, np.nan, 15.0, 16.0])

        df = pl.DataFrame({
            "Sample": samples,
            "F_norm": col_norm,
            "F_ties": col_ties,
            "F_const": col_const,
            "F_nan": col_nan,
        })

        res = kruskal_wallis_test(df, meta, "Sample", "Feature", "Group", "Value")
        res_map = {r["Feature"]: (r["test_statistic"], r["p_value"]) for r in res.iter_rows(named=True)}

        # Constant column -> NaN
        assert np.isnan(res_map["F_const"][0])
        assert np.isnan(res_map["F_const"][1])

        # Normal & tied columns match scipy.stats.kruskal exactly
        for name, arr in [("F_norm", col_norm), ("F_ties", col_ties)]:
            exp_h, exp_p = ss.kruskal(arr[:6], arr[6:12], arr[12:])
            assert res_map[name][0] == pytest.approx(exp_h, rel=1e-10, abs=1e-10)
            assert res_map[name][1] == pytest.approx(exp_p, rel=1e-10, abs=1e-10)

        # NaN column fallback matches scipy.stats.kruskal on non-NaN values
        exp_h_nan, exp_p_nan = ss.kruskal(
            col_nan[:6][~np.isnan(col_nan[:6])],
            col_nan[6:12][~np.isnan(col_nan[6:12])],
            col_nan[12:][~np.isnan(col_nan[12:])],
        )
        assert res_map["F_nan"][0] == pytest.approx(exp_h_nan, rel=1e-10, abs=1e-10)
        assert res_map["F_nan"][1] == pytest.approx(exp_p_nan, rel=1e-10, abs=1e-10)

    def test_mann_whitney_u_vectorized_equivalence_large_and_ties(self):
        """Verifies vectorized mann_whitney_u_test (axis=0) matches per-column scipy.stats.mannwhitneyu."""
        import scipy.stats as ss

        rng = np.random.default_rng(7)
        samples = [f"S{i}" for i in range(20)]
        groups = ["A"] * 10 + ["B"] * 10
        meta = pl.DataFrame({"Sample": samples, "Group": groups})

        data = {"Sample": samples}
        for j in range(15):
            col = rng.normal(loc=0.0 if j % 2 else 1.5, size=20)
            if j == 3:
                col = np.round(col, 0)  # Ties
            if j == 7:
                col = np.full(20, 4.2)  # Constant
            data[f"F_{j:02d}"] = col

        df = pl.DataFrame(data)
        res = mann_whitney_u_test(df, meta, "Sample", "Feature", "Group", "Value", "A", "B")
        res_map = {r["Feature"]: (r["test_statistic"], r["p_value"]) for r in res.iter_rows(named=True)}

        for j in range(15):
            col = data[f"F_{j:02d}"]
            exp_u, exp_p = ss.mannwhitneyu(col[:10], col[10:], alternative="two-sided")
            got_u, got_p = res_map[f"F_{j:02d}"]
            assert got_u == pytest.approx(exp_u, rel=1e-10, abs=1e-10)
            if np.isnan(exp_p):
                assert np.isnan(got_p)
            else:
                assert got_p == pytest.approx(exp_p, rel=1e-10, abs=1e-10)

    def test_cliffs_delta_matrix_equivalence_with_scalar(self):
        """Verifies cliffs_delta_matrix matches scalar cliffs_delta across random, tied, and NaN columns."""
        from pgptracker.stage2_analysis.statistics import cliffs_delta_matrix

        rng = np.random.default_rng(99)
        g1 = rng.normal(size=(8, 6))
        g2 = rng.normal(loc=0.5, size=(10, 6))
        # Introduce ties in col 2, perfect separation in col 3, and NaN in col 5
        g1[:, 2] = np.array([1, 1, 2, 2, 3, 3, 4, 4], dtype=float)
        g2[:, 2] = np.array([2, 2, 2, 3, 3, 4, 4, 5, 5, 5], dtype=float)
        g1[:, 3] = 100.0
        g2[:, 3] = 1.0
        g1[0, 5] = np.nan

        vec_deltas = cliffs_delta_matrix(g1, g2)
        assert vec_deltas.shape == (6,)

        for j in range(5):
            assert vec_deltas[j] == pytest.approx(cliffs_delta(g1[:, j], g2[:, j]), abs=1e-12)
        assert np.isnan(vec_deltas[5])

    def test_kruskal_wallis_epsilon_sq_three_groups_and_nan_fallback(self):
        """Verifies epsilon_sq = clip((H - k + 1)/(n - k), 0, 1) across 3 groups, ties, constant, and NaN."""
        samples = [f"S{i}" for i in range(9)]
        meta = pl.DataFrame({"Sample": samples, "Group": ["A"] * 3 + ["B"] * 3 + ["C"] * 3})
        df = pl.DataFrame({
            "Sample": samples,
            "Sep": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            "Const": [5.0] * 9,
            "WithNaN": [1.0, np.nan, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
        })
        res = kruskal_wallis_test(df, meta, "Sample", "Feature", "Group", "Value")
        m = {r["Feature"]: r for r in res.iter_rows(named=True)}

        # Sep: n=9, k=3 -> H = 7.2, epsilon_sq = (7.2 - 3 + 1) / (9 - 3) = 5.2 / 6
        assert m["Sep"]["epsilon_sq"] == pytest.approx((m["Sep"]["test_statistic"] - 2.0) / 6.0, abs=1e-12)
        assert 0.0 <= m["Sep"]["epsilon_sq"] <= 1.0
        assert np.isnan(m["Const"]["epsilon_sq"])
        # WithNaN: n=8 non-NaN, k=3 -> (H - 2) / 5
        assert m["WithNaN"]["epsilon_sq"] == pytest.approx(
            np.clip((m["WithNaN"]["test_statistic"] - 2.0) / 5.0, 0.0, 1.0), abs=1e-12
        )
