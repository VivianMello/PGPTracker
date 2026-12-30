# run with: 
# pytest tests/unit/test_clr_normalize_v2.py -v
import pytest
import polars as pl
from polars.testing import assert_frame_equal
import numpy as np
from pathlib import Path

# Import functions to be tested
from pgptracker.stage2_analysis.clr_normalize import (
    apply_clr,
    _combine_feature_columns,
    _pivot_long_to_wide_N_D,
    _transpose_D_N_to_N_D,
    _transpose_N_D_to_D_N,
    _clr_wide_N_D,
    _create_D_N_split_table
)

# Tolerance for floating point comparisons
TOLERANCE = 1e-5

# --- Helper Function for creating test files ---
def _create_test_file(tmp_path: Path, df: pl.DataFrame, name: str) -> Path:
    """Writes a DataFrame to a temporary TSV file."""
    p = tmp_path / name
    df.write_csv(p, separator="\t")
    return p

# === Unit Tests for Helper Functions ===

def test_combine_feature_columns_multiple(df_long_stratified):
    """ Tests combining 'Family' and 'Lv3' into 'FeatureID' """
    result = _combine_feature_columns(
        df_long_stratified,
        sample_col="Sample",
        value_col="Total_PGPT_Abundance"
    )
    
    expected_data = {
        "FeatureID": [
            "Fam1|NITROGEN", 
            "Fam1|NITROGEN", 
            "Fam2|PHOSPHATE", 
            "Fam2|PHOSPHATE", 
            "Fam3|SIDEROPHORE"
        ],
        "Sample": ["S1", "S2", "S1", "S3", "S1"],
        "Total_PGPT_Abundance": [10, 5, 15, 20, 100],
    }
    expected = pl.DataFrame(expected_data).select(
        "FeatureID", "Sample", "Total_PGPT_Abundance"
    )
    
    assert_frame_equal(result, expected)

def test_combine_feature_columns_single(df_long_unstratified):
    """ Tests when only one feature column exists (just renames) """
    result = _combine_feature_columns(
        df_long_unstratified,
        sample_col="Sample",
        value_col="Abundance"
    )
    # Expect it to just rename 'FeatureID'
    assert "FeatureID" in result.columns
    assert "Abundance" in result.columns
    assert "Sample" in result.columns

def test_combine_feature_columns_no_features_error():
    """ Tests error when no feature columns are found """
    df = pl.DataFrame({"Sample": ["S1"], "Value": [10]})
    with pytest.raises(ValueError, match="No feature columns found"):
        _combine_feature_columns(df, sample_col="Sample", value_col="Value")

def test_pivot_long_to_wide_N_D(df_long_stratified):
    """ Tests pivoting from long (combined) to wide N_D """
    df_combined = _combine_feature_columns(
        df_long_stratified, "Sample", "Total_PGPT_Abundance"
    )
    
    result = _pivot_long_to_wide_N_D(
        df_combined,
        sample_col="Sample",
        value_col="Total_PGPT_Abundance"
    )
    
    expected_data = {
        "Sample": ["S1", "S2", "S3"],
        "Fam1|NITROGEN": [10.0, 5.0, 0.0],
        "Fam2|PHOSPHATE": [15.0, 0.0, 20.0],
        "Fam3|SIDEROPHORE": [100.0, 0.0, 0.0],
    }
    expected = pl.DataFrame(expected_data)
    
    # Sort columns for comparison stability
    result = result.select(sorted(result.columns))
    expected = expected.select(sorted(expected.columns))
    
    assert_frame_equal(result, expected)

def test_transpose_D_N_to_N_D(df_wide_D_N):
    """ Tests transposing D_N (Feat x Sample) to N_D (Sample x Feat) """
    result = _transpose_D_N_to_N_D(df_wide_D_N, id_col_name="Lv3")
    
    expected_data = {
        "Sample": ["S1", "S2"],
        "Feat1": [10.0, 5.0],
        "Feat2": [15.0, 20.0],
    }
    expected = pl.DataFrame(expected_data)
    
    assert_frame_equal(result, expected)

def test_transpose_D_N_to_N_D_non_numeric_error(df_wide_D_N_with_metadata):
    """ Tests that D_N transpose fails if metadata columns are present """
    with pytest.raises(ValueError, match="Non-numeric metadata columns found"):
        _transpose_D_N_to_N_D(df_wide_D_N_with_metadata, id_col_name="Lv3")

def test_transpose_N_D_to_D_N(df_wide_N_D):
    """ Tests transposing N_D (Sample x Feat) to D_N (Feat x Sample) """
    result = _transpose_N_D_to_D_N(df_wide_N_D)
    
    expected_data = {
        "FeatureID": ["Feat1", "Feat2"],
        "S1": [10.0, 15.0],
        "S2": [5.0, 20.0],
    }
    expected = pl.DataFrame(expected_data)
    
    assert_frame_equal(result, expected)

def test_clr_wide_N_D_normal_case(df_wide_N_D):
    """ Tests CLR calculation on a standard N_D table """
    result = _clr_wide_N_D(df_wide_N_D)
    
    # S1: [10, 15] -> gmean = (10*15)**0.5 = 12.247
    # clr(10) = ln(10) - ln(gmean) = -0.20273
    # clr(15) = ln(15) - ln(gmean) =  0.20273
    # S2: [5, 20] -> gmean = (5*20)**0.5 = 10
    # clr(5) = ln(5) - ln(10) = -0.69315
    # clr(20) = ln(20) - ln(10) = 0.69315
    
    expected_data = {
        "Sample": ["S1", "S2"],
        "Feat1": [-0.20273, -0.69315],
        "Feat2": [0.20273, 0.69315],
    }
    expected = pl.DataFrame(expected_data)
    
    assert_frame_equal(result, expected, abs_tol=TOLERANCE)

def test_clr_wide_N_D_all_zeros_row(df_wide_N_D_all_zeros):
    """ Tests CLR guard rail for rows that are all zeros """
    result = _clr_wide_N_D(df_wide_N_D_all_zeros)
    
    # S2_zeros row should remain [0.0, 0.0]
    expected_data = {
        "Sample": ["S1", "S2_zeros"],
        "Feat1": [-0.20273, 0.0],
        "Feat2": [0.20273, 0.0],
    }
    expected = pl.DataFrame(expected_data)
    
    assert_frame_equal(result, expected, abs_tol=TOLERANCE)

def test_clr_wide_N_D_single_feature(df_wide_N_D_single_feature):
    """ Tests CLR guard rail for D=1 (single feature) """
    result = _clr_wide_N_D(df_wide_N_D_single_feature)
    
    # CLR is not defined for D=1, should return zeros
    expected_data = {
        "Sample": ["S1", "S2"],
        "Feat1": [0.0, 0.0],
    }
    expected = pl.DataFrame(expected_data)
    
    assert_frame_equal(result, expected, abs_tol=TOLERANCE)

def test_clr_wide_N_D_no_id_col_error():
    """ Tests CLR error if no non-numeric ID column is found """
    df = pl.DataFrame({"Feat1": [10], "Feat2": [15]})
    with pytest.raises(ValueError, match="No ID column"):
        _clr_wide_N_D(df)

def test_create_D_N_split_table_normal(df_wide_N_D):
    """ Tests splitting FeatureID (no split) """
    # This N_D table has features "Feat1", "Feat2" (no '|')
    # It should just transpose to D_N
    result = _create_D_N_split_table(df_wide_N_D)
    
    expected_data = {
        "FeatureID": ["Feat1", "Feat2"],
        "S1": [10.0, 15.0],
        "S2": [5.0, 20.0],
    }
    expected = pl.DataFrame(expected_data)
    assert_frame_equal(result, expected)

def test_create_D_N_split_table_inconsistent_error(df_long_inconsistent_features):
    """ Tests error on inconsistent feature splits (e.g., 'A|B' and 'A|B|C') """
    df_combined = _combine_feature_columns(
        df_long_inconsistent_features, "Sample", "Value"
    )
    df_N_D = _pivot_long_to_wide_N_D(
        df_combined, "Sample", "Value"
    )
    
    # This should fail validation inside _create_D_N_split_table
    with pytest.raises(ValueError, match="Inconsistent FeatureID levels detected"):
        _create_D_N_split_table(df_N_D)

# === Integration Tests for apply_clr (Main Function) ===

def test_integration_apply_clr_long_stratified(tmp_path, df_long_stratified):
    """ Full pipeline test for 'long'/'stratified' input """
    input_file = _create_test_file(
        tmp_path, df_long_stratified, "long_stratified.tsv"
    )
    output_dir = tmp_path / "output_long"
    base_name = "test.tsv"
    
    paths = apply_clr(
        input_path=input_file,
        input_format='long',
        output_dir=output_dir,
        base_name=base_name,
        export_sparcc_format=True,
        keep_feature_cols_separate=True,
        long_sample_col="Sample",
        long_value_col="Total_PGPT_Abundance"
    )
    
    # 1. Check all files were created
    assert "raw_long" in paths
    assert "raw_wide_N_D" in paths
    assert "clr_wide_N_D" in paths
    assert "raw_wide_D_N" in paths
    assert "clr_wide_D_N_split" in paths
    
    assert paths["raw_long"].exists()
    assert paths["clr_wide_D_N_split"].exists()
    
    # 2. Check the most complex output: clr_wide_D_N_split
    df_split = pl.read_csv(paths["clr_wide_D_N_split"], separator="\t")
    
    assert "Feature_Level_1" in df_split.columns
    assert "Feature_Level_2" in df_split.columns
    assert "S1" in df_split.columns
    assert "S2" in df_split.columns
    assert "S3" in df_split.columns
    
    # Check values (manually calculated CLR for S1: [10, 15, 100])
    # gmean = (10*15*100)**(1/3) = 24.66
    # clr(10) = ln(10) - ln(24.66) = -0.902
    # clr(15) = ln(15) - ln(24.66) = -0.499
    # clr(100) = ln(100) - ln(24.66) = 1.401
    
    s1_values = df_split.select("S1").to_series().to_list()
    assert np.isclose(float(s1_values[0]), -0.902683, atol=TOLERANCE) # Fam1|NITROGEN
    assert np.isclose(float(s1_values[1]), -0.497218, atol=TOLERANCE) # Fam2|PHOSPHATE
    assert np.isclose(float(s1_values[2]), 1.399901, atol=TOLERANCE) # Fam3|SIDEROPHORE

def test_integration_apply_clr_wide_D_N(tmp_path, df_wide_D_N):
    """ Full pipeline test for 'wide' 'D_N' input """
    input_file = _create_test_file(tmp_path, df_wide_D_N, "wide_D_N.tsv")
    output_dir = tmp_path / "output_wide_DN"
    base_name = "test_DN.tsv"

    paths = apply_clr(
        input_path=input_file,
        input_format='wide',
        output_dir=output_dir,
        base_name=base_name,
        export_sparcc_format=False,
        keep_feature_cols_separate=False,
        wide_orientation="D_N",
        wide_id_col="Lv3"
    )
    
    # 1. Check standard files were created
    assert "raw_wide_N_D" in paths
    assert "clr_wide_N_D" in paths
    assert "raw_long" not in paths
    assert "clr_wide_D_N_split" not in paths
    
    # 2. Check CLR values
    df_clr = pl.read_csv(paths["clr_wide_N_D"], separator="\t")
    
    # Values from test_clr_wide_N_D_normal_case
    expected_data = {
        "Sample": ["S1", "S2"],
        "Feat1": [-0.20273, -0.69315],
        "Feat2": [0.20273, 0.69315],
    }
    expected = pl.DataFrame(expected_data)
    assert_frame_equal(df_clr, expected, abs_tol=TOLERANCE)

def test_integration_apply_clr_wide_N_D(tmp_path, df_wide_N_D):
    """ Full pipeline test for 'wide' 'N_D' input """
    input_file = _create_test_file(tmp_path, df_wide_N_D, "wide_N_D.tsv")
    output_dir = tmp_path / "output_wide_ND"
    base_name = "test_ND.tsv"

    paths = apply_clr(
        input_path=input_file,
        input_format='wide',
        output_dir=output_dir,
        base_name=base_name,
        wide_orientation="N_D",
        wide_id_col="Sample"
    )
    
    # Check CLR values (should be identical to previous test)
    df_clr = pl.read_csv(paths["clr_wide_N_D"], separator="\t")
    expected_data = {
        "Sample": ["S1", "S2"],
        "Feat1": [-0.20273, -0.69315],
        "Feat2": [0.20273, 0.69315],
    }
    expected = pl.DataFrame(expected_data)
    assert_frame_equal(df_clr, expected, abs_tol=TOLERANCE)

def test_apply_clr_invalid_format_error(tmp_path):
    """ Tests error on invalid 'input_format' """
    with pytest.raises(ValueError, match="Invalid format: 'invalid_format'"):
        apply_clr(
            input_path=Path("fake.tsv"),
            input_format='invalid_format',
            output_dir=tmp_path,
            base_name="test.tsv"
        )

def test_apply_clr_invalid_wide_orientation_error(tmp_path, df_wide_D_N):
    """ Tests error on invalid 'wide_orientation' """
    input_file = _create_test_file(tmp_path, df_wide_D_N, "wide_D_N.tsv")
    
    with pytest.raises(ValueError, match="Invalid 'wide_orientation'"):
        apply_clr(
            input_path=input_file,
            input_format='wide',
            output_dir=tmp_path,
            base_name="test.tsv",
            wide_orientation="INVALID_ORIENTATION",
            wide_id_col="Lv3"
        )


def test_long_to_sparse_csr_duplicates_and_explicit_zeros():
    """
    Verifies _long_to_sparse_csr calls sum_duplicates() and eliminate_zeros()
    so duplicate entries are summed and explicit zeros do not inflate prevalence.
    """
    from pgptracker.stage2_analysis.clr_normalize import (
        _long_to_sparse_csr,
        _sparse_feature_prevalence,
    )

    df_dup_zero = pl.DataFrame({
        "FeatureID": [
            "Fam1|N", "Fam1|N",  # Duplicate in S1: 4.0 + 6.0 = 10.0
            "Fam1|N",            # Explicit zero in S2
            "Fam2|P",            # Explicit NaN in S1 -> treated as 0.0
            "Fam2|P",            # Positive in S2
            "Fam3|FE", "Fam3|FE" # Canceling duplicates in S1: 5.0 + (-5.0) = 0.0
        ],
        "Sample": ["S1", "S1", "S2", "S1", "S2", "S1", "S1"],
        "Total_PGPT_Abundance": [4.0, 6.0, 0.0, float("nan"), 12.0, 5.0, -5.0],
    })

    csr, samples, features = _long_to_sparse_csr(
        df_dup_zero, sample_col="Sample", value_col="Total_PGPT_Abundance"
    )

    assert samples == ["S1", "S2"]
    assert features == ["Fam1|N", "Fam2|P", "Fam3|FE"]
    # Only (S1, Fam1|N)=10.0 and (S2, Fam2|P)=12.0 are non-zero (NaN and zeros eliminated)
    assert csr.nnz == 2
    assert not np.isnan(csr.data).any()
    np.testing.assert_allclose(
        csr.toarray(),
        np.array([[10.0, 0.0, 0.0], [0.0, 12.0, 0.0]]),
    )
    # Prevalence must be [0.5, 0.5, 0.0] (explicit & canceling zeros eliminated)
    prevalence = _sparse_feature_prevalence(csr)
    np.testing.assert_allclose(prevalence, np.array([0.5, 0.5, 0.0]))


def test_apply_clr_sparse_equivalence_with_dense_and_duplicates(tmp_path):
    """
    Verifies sparse streaming apply_clr matches dense reference outputs
    when long input contains duplicates, explicit zeros, and an all-zero sample.
    """
    df_long = pl.DataFrame({
        "Family": ["Fam1", "Fam1", "Fam2", "Fam1", "Fam2", "Fam1", "Fam2"],
        "Lv3":    ["N",    "N",    "P",    "N",    "P",    "N",    "P"],
        "Sample": ["S1",   "S1",   "S1",   "S2",   "S2",   "S3_zero", "S3_zero"],
        "Total_PGPT_Abundance": [4.0, 6.0, 15.0, 0.0, 20.0, 0.0, 0.0],
    })
    input_file = _create_test_file(tmp_path, df_long, "dup_zeros.tsv")

    paths = apply_clr(
        input_path=input_file,
        input_format="long",
        output_dir=tmp_path / "out_sparse",
        base_name="dup",
        export_sparcc_format=True,
        keep_feature_cols_separate=True,
        long_sample_col="Sample",
        long_value_col="Total_PGPT_Abundance",
    )

    # Dense reference pipeline
    df_comb = _combine_feature_columns(df_long, "Sample", "Total_PGPT_Abundance")
    ref_raw_N_D = _pivot_long_to_wide_N_D(df_comb, "Sample", "Total_PGPT_Abundance")
    ref_clr_N_D = _clr_wide_N_D(ref_raw_N_D)
    ref_raw_D_N = _transpose_N_D_to_D_N(ref_raw_N_D)
    ref_clr_split = _create_D_N_split_table(ref_clr_N_D)

    got_raw_N_D = pl.read_csv(paths["raw_wide_N_D"], separator="\t")
    got_clr_N_D = pl.read_csv(paths["clr_wide_N_D"], separator="\t")
    got_raw_D_N = pl.read_csv(paths["raw_wide_D_N"], separator="\t")
    got_clr_split = pl.read_csv(paths["clr_wide_D_N_split"], separator="\t")

    assert_frame_equal(got_raw_N_D, ref_raw_N_D, check_dtypes=False, abs_tol=1e-6)
    assert_frame_equal(got_clr_N_D, ref_clr_N_D, check_dtypes=False, abs_tol=1e-6)
    assert_frame_equal(got_raw_D_N, ref_raw_D_N, check_dtypes=False, abs_tol=1e-6)
    assert_frame_equal(got_clr_split, ref_clr_split, check_dtypes=False, abs_tol=1e-6)


def test_rclr_dense_and_sparse_preserve_zeros_and_center_positive_entries(tmp_path):
    """Verifies rCLR computes log-ratio over strictly positive entries and leaves zeros as 0.0."""
    # Dense N_D: S1 has a zero on Feat3; S2 is strictly positive; S3 is all zeros; S4 has 1 positive
    df_nd = pl.DataFrame({
        "Sample": ["S1", "S2", "S3_zero", "S4_one"],
        "Feat1": [10.0, 5.0, 0.0, 42.0],
        "Feat2": [40.0, 20.0, 0.0, 0.0],
        "Feat3": [0.0, 80.0, 0.0, 0.0],
    })
    res_rclr = _clr_wide_N_D(df_nd, clr_method="rclr")

    # S1: positive [10, 40] -> log=[ln10, ln40], mean=ln20 -> [-ln2, +ln2, 0.0]
    s1 = res_rclr.filter(pl.col("Sample") == "S1")
    assert s1["Feat1"].item() == pytest.approx(-np.log(2.0), abs=1e-12)
    assert s1["Feat2"].item() == pytest.approx(np.log(2.0), abs=1e-12)
    assert s1["Feat3"].item() == pytest.approx(0.0, abs=1e-12)

    # S2: strictly positive -> matches standard multiplicative CLR identically
    res_mult = _clr_wide_N_D(df_nd, clr_method="multiplicative")
    for col in ("Feat1", "Feat2", "Feat3"):
        assert res_rclr.filter(pl.col("Sample") == "S2")[col].item() == pytest.approx(
            res_mult.filter(pl.col("Sample") == "S2")[col].item(), abs=1e-10
        )

    # S3_zero and S4_one -> all 0.0
    for s_lbl in ("S3_zero", "S4_one"):
        for col in ("Feat1", "Feat2", "Feat3"):
            assert res_rclr.filter(pl.col("Sample") == s_lbl)[col].item() == pytest.approx(0.0)

    # Sparse long path matches dense rCLR identically
    df_long = pl.DataFrame({
        "Family": ["Fam1", "Fam2", "Fam1", "Fam2", "Fam3"],
        "Lv3":    ["A",    "B",    "A",    "B",    "C"],
        "Sample": ["S1",   "S1",   "S2",   "S2",   "S2"],
        "Total_PGPT_Abundance": [10.0, 40.0, 5.0, 20.0, 80.0],
    })
    long_file = _create_test_file(tmp_path, df_long, "long_rclr.tsv")
    paths = apply_clr(
        input_path=long_file,
        input_format="long",
        output_dir=tmp_path / "out_rclr_long",
        base_name="rclr",
        clr_method="rclr",
    )
    got_long = pl.read_csv(paths["clr_wide_N_D"], separator="\t")
    assert got_long.filter(pl.col("Sample") == "S1")["Fam1|A"].item() == pytest.approx(-np.log(2.0), abs=1e-10)
    assert got_long.filter(pl.col("Sample") == "S1")["Fam2|B"].item() == pytest.approx(np.log(2.0), abs=1e-10)
    assert got_long.filter(pl.col("Sample") == "S1")["Fam3|C"].item() == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(ValueError, match="Invalid 'clr_method'"):
        _clr_wide_N_D(df_nd, clr_method="invalid_method")


def test_apply_clr_sparse_wide_over_100_rows_and_leading_zero_ids(tmp_path):
    """Regression test for BUG-ST2-005/006: >100 leading integer zeros before float + leading-zero IDs."""
    from pgptracker.stage2_analysis.clr_normalize import read_wide_numeric_tsv

    n_rows = 106
    sample_ids = [f"{i:03d}" for i in range(1, n_rows + 1)]
    lines = ["Sample\tF_sparse\tF_dense"]
    for i, sid in enumerate(sample_ids):
        sparse_val = "33.76" if i == n_rows - 1 else "0"
        lines.append(f"{sid}\t{sparse_val}\t{i + 1}")
    wide_nd = tmp_path / "sparse_nd.tsv"
    wide_nd.write_text("\n".join(lines) + "\n", encoding="utf-8")

    paths = apply_clr(
        input_path=wide_nd,
        input_format="wide",
        output_dir=tmp_path / "out_sparse_nd",
        base_name="sparse_nd",
        wide_orientation="N_D",
        wide_id_col="Sample",
    )
    df_raw = read_wide_numeric_tsv(paths["raw_wide_N_D"], id_col="Sample")
    df_clr = read_wide_numeric_tsv(paths["clr_wide_N_D"], id_col="Sample")
    assert df_raw.height == n_rows
    assert df_raw["Sample"][0] == "001"
    assert df_raw["Sample"][-1] == "106"
    assert df_raw["F_sparse"].dtype == pl.Float64
    assert df_raw["F_sparse"][-1] == pytest.approx(33.76)
    assert df_clr["Sample"][0] == "001"
    assert df_clr["F_sparse"].dtype == pl.Float64

    # Wide D_N with 105 zero rows before float and leading-zero feature IDs
    dn_lines = ["Lv3\tS1\tS2"]
    for i in range(1, n_rows + 1):
        val = "19.9" if i == n_rows else "0"
        dn_lines.append(f"{i:04d}\t{val}\t1")
    wide_dn = tmp_path / "sparse_dn.tsv"
    wide_dn.write_text("\n".join(dn_lines) + "\n", encoding="utf-8")
    paths_dn = apply_clr(
        input_path=wide_dn,
        input_format="wide",
        output_dir=tmp_path / "out_sparse_dn",
        base_name="sparse_dn",
        wide_orientation="D_N",
        wide_id_col="Lv3",
    )
    df_dn_raw = read_wide_numeric_tsv(paths_dn["raw_wide_N_D"], id_col="Sample")
    assert "0001" in df_dn_raw.columns
    assert "0106" in df_dn_raw.columns
    assert df_dn_raw["0106"][0] == pytest.approx(19.9)

    # Wide D_N with accidental non-numeric metadata column must still raise ValueError
    bad_dn = tmp_path / "bad_dn.tsv"
    bad_dn.write_text("Lv3\tS1\tNote\nF1\t10\tabc\nF2\t20\tdef\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Non-numeric metadata columns"):
        apply_clr(
            input_path=bad_dn,
            input_format="wide",
            output_dir=tmp_path / "out_bad_dn",
            base_name="bad_dn",
            wide_orientation="D_N",
            wide_id_col="Lv3",
        )
