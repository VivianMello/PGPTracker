"""
Unit tests for pgptracker.stage1_processing.strat_pgpt logic.

Covers:
- Sample column identification (`identify_sample_columns`)
- ASV-level abundance preparation and unclassified handling (`prepare_asv_abundances`)
- ASV-level KO -> PGPT collapsing (`collapse_ko_to_pgpt_by_asv`)
- Batched ASV-level join & multiplication (`join_and_calculate_batched`)
- End-to-end stratified pipeline (`generate_stratified_analysis`)
- Ecological fallacy / zero-copy regression test
- Multi-KO per PGPT and 1-KO-to-many-PGPTs mapping tests
- Exact conservation law vs. unstratified pipeline (`gen_ko_abun` + `unstrat_pgpt`)
- `keep_unclassified=False` exact difference verification
- NSTI-filtered ASV exclusion verification

Run with: pytest tests/unit/test_stratify.py -v
"""

import gzip
from pathlib import Path
from unittest.mock import patch

import polars as pl
import polars.testing as pl_testing
import pytest

from pgptracker.stage1_processing.gen_ko_abun import _unstrat_funcs_only_by_samples_polars
from pgptracker.stage1_processing.strat_pgpt import (
    collapse_ko_to_pgpt_by_asv,
    generate_stratified_analysis,
    identify_sample_columns,
    prepare_asv_abundances,
)
from pgptracker.stage1_processing.unstrat_pgpt import generate_unstratified_pgpt


# --- Fixtures for Synthetic Data ---


@pytest.fixture
def tax_level():
    """Provides the default taxonomic level used in unit tests."""
    return "Genus"


@pytest.fixture
def ftable_mock(tax_level):
    """
    Mock normalized feature table with taxonomy.
    Includes multiple ASVs per Genus, a null (unclassified) Genus, zeros, and an extra metadata col.
    """
    return pl.DataFrame({
        "ASV_ID": ["A1", "A2", "A3", "A4", "A5"],
        tax_level: ["GenusA", "GenusA", "GenusB", None, "GenusB"],
        "Phylum": ["P1", "P1", "P2", "P1", "P2"],
        "Sample_1": [10.0, 5.0, 0.0, 8.0, 2.0],
        "Sample_2": [0.0, 15.0, 20.0, 0.0, 0.0],
        "meta_depth": [100, 110, 120, 130, 140],
    })


@pytest.fixture
def ko_mock():
    """
    Mock KO predictions per ASV.
    Includes different ASV column name ('sequence'), zeros, missing ASV (A5), and metadata cols.
    """
    return pl.DataFrame({
        "sequence": ["A1", "A2", "A3", "A4"],
        "ko:K001": [1.0, 2.0, 0.0, 4.0],
        "ko:K002": [0.0, 3.0, 5.0, 0.0],
        "metadata_NSTI": [0.1, 0.2, 0.3, 0.4],
        "closest_reference_genome": ["G1", "G2", "G3", "G4"],
    })


@pytest.fixture
def pathways_mock():
    """
    Mock KO -> PGPT lookup where:
    - PGPT_A receives copies from both ko:K001 and ko:K002 (multi-KO -> same PGPT)
    - ko:K002 maps to both PGPT_A and PGPT_B (one KO -> multiple PGPTs)
    """
    return pl.DataFrame({
        "KO": ["ko:K001", "ko:K002", "ko:K002"],
        "Lv3": ["PGPT_A", "PGPT_A", "PGPT_B"],
    })


def _write_tsv(df: pl.DataFrame, path: Path) -> Path:
    df.write_csv(path, separator="\t")
    return path


def _write_tsv_gz(df: pl.DataFrame, path: Path) -> Path:
    with gzip.open(path, "wb") as f:
        df.write_csv(f, separator="\t")
    return path


# --- Tests for identify_sample_columns ---


class TestIdentifySampleColumns:

    def test_default_behavior(self, ftable_mock):
        """Returns all columns that are not ASV_ID or recognized TAXONOMY_COLS."""
        expected = ["Sample_1", "Sample_2", "meta_depth"]
        result = identify_sample_columns(ftable_mock)
        assert sorted(result) == sorted(expected)

    def test_with_sample_prefix(self, ftable_mock):
        """Filters sample columns by prefix."""
        expected = ["Sample_1", "Sample_2"]
        result = identify_sample_columns(ftable_mock, sample_prefix="Sample_")
        assert sorted(result) == sorted(expected)

    def test_with_exclude_cols(self, ftable_mock):
        """Excludes explicitly listed metadata columns."""
        expected = ["Sample_1", "Sample_2"]
        result = identify_sample_columns(ftable_mock, exclude_cols=["meta_depth"])
        assert sorted(result) == sorted(expected)

    def test_no_samples_found_error(self):
        """Raises ValueError if no sample columns remain."""
        simple_ftable = pl.DataFrame({"ASV_ID": ["A1"], "Genus": ["GenusA"]})
        with pytest.raises(ValueError, match="No sample columns identified"):
            identify_sample_columns(simple_ftable)


# --- Tests for prepare_asv_abundances ---


class TestPrepareAsvAbundances:

    def test_keep_unclassified_false(self, ftable_mock, tax_level):
        """Drops null-taxonomy ASVs and filters zero abundances while keeping ASV granularity."""
        sample_cols = ["Sample_1", "Sample_2"]
        asv_abun, tax_map, asv_col = prepare_asv_abundances(
            ftable_mock, tax_level, sample_cols, keep_unclassified=False
        )

        assert asv_col == "ASV_ID"
        assert "A4" not in tax_map["ASV_ID"].to_list()
        assert sorted(tax_map["ASV_ID"].to_list()) == ["A1", "A2", "A3", "A5"]

        expected_abun = pl.DataFrame({
            "ASV_ID": ["A1", "A2", "A2", "A3", "A5"],
            tax_level: ["GenusA", "GenusA", "GenusA", "GenusB", "GenusB"],
            "Sample": ["Sample_1", "Sample_1", "Sample_2", "Sample_2", "Sample_1"],
            "Abundance": [10.0, 5.0, 15.0, 20.0, 2.0],
        }).sort(["ASV_ID", "Sample"])

        pl_testing.assert_frame_equal(
            asv_abun.sort(["ASV_ID", "Sample"]), expected_abun, check_dtypes=False
        )

    def test_keep_unclassified_true(self, ftable_mock, tax_level):
        """Fills null taxonomy with 'Unclassified_<tax_level>' and retains those ASVs."""
        sample_cols = ["Sample_1", "Sample_2"]
        asv_abun, tax_map, _ = prepare_asv_abundances(
            ftable_mock, tax_level, sample_cols, keep_unclassified=True
        )

        a4_tax = tax_map.filter(pl.col("ASV_ID") == "A4")[tax_level].item()
        assert a4_tax == f"Unclassified_{tax_level}"
        assert asv_abun.filter(pl.col("ASV_ID") == "A4")["Abundance"].item() == 8.0

    def test_missing_tax_level_raises(self, ftable_mock):
        """Raises ValueError if requested taxonomic level is absent."""
        with pytest.raises(ValueError, match="not found"):
            prepare_asv_abundances(ftable_mock, "Species", ["Sample_1", "Sample_2"])


# --- Tests for collapse_ko_to_pgpt_by_asv ---


class TestCollapseKoToPgptByAsv:

    def test_collapse_and_chunking_consistency(self, ftable_mock, ko_mock, pathways_mock, tax_level):
        """
        Verifies KO -> PGPT summation per ASV, metadata dropping, ASV column alignment,
        and identical results regardless of chunk size.
        """
        _, tax_map, _ = prepare_asv_abundances(
            ftable_mock, tax_level, ["Sample_1", "Sample_2"], keep_unclassified=True
        )

        # Expected ASV -> PGPT copies:
        # A1 (GenusA): K001=1 -> PGPT_A=1
        # A2 (GenusA): K001=2, K002=3 -> PGPT_A=5, PGPT_B=3
        # A3 (GenusB): K002=5 -> PGPT_A=5, PGPT_B=5
        # A4 (Unclassified_Genus): K001=4 -> PGPT_A=4
        expected = pl.DataFrame({
            "ASV_ID": ["A1", "A2", "A2", "A3", "A3", "A4"],
            tax_level: ["GenusA", "GenusA", "GenusA", "GenusB", "GenusB", f"Unclassified_{tax_level}"],
            "Lv3": ["PGPT_A", "PGPT_A", "PGPT_B", "PGPT_A", "PGPT_B", "PGPT_A"],
            "PGPT_Copies": [1.0, 5.0, 3.0, 5.0, 5.0, 4.0],
        }).sort(["ASV_ID", "Lv3"])

        res_default = collapse_ko_to_pgpt_by_asv(
            ko_mock, tax_map, pathways_mock, tax_level, "Lv3"
        ).sort(["ASV_ID", "Lv3"])

        res_small_chunks = collapse_ko_to_pgpt_by_asv(
            ko_mock, tax_map, pathways_mock, tax_level, "Lv3", asv_chunk_size=1
        ).sort(["ASV_ID", "Lv3"])

        pl_testing.assert_frame_equal(res_default, expected, check_dtypes=False)
        pl_testing.assert_frame_equal(res_small_chunks, expected, check_dtypes=False)

    def test_collapse_ko_to_pgpt_by_asv_skips_hash_comments(self, tmp_path, ftable_mock, ko_mock, pathways_mock, tax_level):
        """Verifies collapse_ko_to_pgpt_by_asv ignores '#' comment lines in KO_predicted files."""
        _, tax_map, _ = prepare_asv_abundances(
            ftable_mock, tax_level, ["Sample_1", "Sample_2"], keep_unclassified=True
        )
        ko_path = tmp_path / "KO_predicted_commented.tsv"
        with open(ko_path, "w", encoding="utf-8") as fh:
            fh.write("# PICRUSt2 KO predictions header comment\n")
            ko_mock.write_csv(fh, separator="\t")

        res_from_df = collapse_ko_to_pgpt_by_asv(
            ko_mock, tax_map, pathways_mock, tax_level, "Lv3"
        ).sort(["ASV_ID", "Lv3"])
        res_from_file = collapse_ko_to_pgpt_by_asv(
            ko_path, tax_map, pathways_mock, tax_level, "Lv3"
        ).sort(["ASV_ID", "Lv3"])

        pl_testing.assert_frame_equal(res_from_file, res_from_df, check_dtypes=False)

    def test_preserve_hash_otu_id_header_with_leading_comment(self, tmp_path, ftable_mock, ko_mock, pathways_mock, tax_level):
        """Verifies strat_pgpt skips leading '#' comments without swallowing '#OTU ID' header lines."""
        ftable_path = tmp_path / "merged_hash_header.tsv"
        ko_path = tmp_path / "ko_hash_header.tsv"

        ftable_renamed = ftable_mock.rename({"ASV_ID": "#OTU ID"})
        ko_renamed = ko_mock.rename({"sequence": "#OTU ID"})
        with open(ftable_path, "w", encoding="utf-8") as fh:
            fh.write("# Constructed from biom file\n")
            ftable_renamed.write_csv(fh, separator="\t")
        with open(ko_path, "w", encoding="utf-8") as fh:
            fh.write("# PICRUSt2 KO comment\n")
            ko_renamed.write_csv(fh, separator="\t")

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways_mock,
        ):
            out_path = generate_stratified_analysis(
                merged_table_path=ftable_path,
                ko_predicted_path=ko_path,
                output_dir=tmp_path / "out_hash",
                taxonomic_level=tax_level,
                pgpt_level="Lv3",
                keep_unclassified=True,
            )

        res = pl.read_csv(out_path, separator="\t")
        assert res.height > 0
        assert "Total_PGPT_Abundance" in res.columns


# --- Mandatory Mathematical Correctness & Invariant Tests ---


class TestStratificationMathematicalCorrectness:

    def test_ecological_fallacy_and_zero_copies(self, tmp_path):
        """
        Regression test for ecological fallacy and zero-filtering bias:
        Family F1 has:
          - ASV_1: Abundance = 10000, ko:K00001 = 0
          - ASV_2: Abundance = 10,    ko:K00001 = 2
        True functional abundance for (F1, PGPT1, S1) MUST be:
          10000 * 0 + 10 * 2 = 20.0
        (NOT 20020.0 from filtering zeros before mean, and NOT 10010.0 from unweighted taxon mean).
        """
        ftable = pl.DataFrame({
            "OTU/ASV_ID": ["ASV_1", "ASV_2"],
            "Family": ["F1", "F1"],
            "S1": [10000.0, 10.0],
        })
        ko_df = pl.DataFrame({
            "sequence": ["ASV_1", "ASV_2"],
            "ko:K00001": [0.0, 2.0],
            "metadata_NSTI": [0.05, 0.05],
        })
        pathways = pl.DataFrame({
            "KO": ["ko:K00001"],
            "Lv3": ["PGPT1"],
        })

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")
        out_dir = tmp_path / "out"

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            out_path = generate_stratified_analysis(
                merged_table_path=ftable_path,
                ko_predicted_path=ko_path,
                output_dir=out_dir,
                taxonomic_level="Family",
                pgpt_level="Lv3",
                keep_unclassified=True,
            )

        res = pl.read_csv(out_path, separator="\t")
        assert res.height == 1
        val = res.filter(
            (pl.col("Family") == "F1")
            & (pl.col("Lv3") == "PGPT1")
            & (pl.col("Sample") == "S1")
        )["Total_PGPT_Abundance"].item()

        assert val == pytest.approx(20.0, abs=1e-9)
        assert val != pytest.approx(20020.0)
        assert val != pytest.approx(10010.0)

    def test_multiple_kos_same_pgpt_and_one_ko_multiple_pgpts(self, tmp_path):
        """
        Verifies both many-to-one (multiple KOs -> same PGPT) and one-to-many
        (single KO -> multiple PGPTs) copy-number summation at the ASV level.
        """
        ftable = pl.DataFrame({
            "ASV_ID": ["ASV_1", "ASV_2"],
            "Family": ["FamA", "FamA"],
            "S1": [10.0, 3.0],
            "S2": [0.0, 4.0],
        })
        ko_df = pl.DataFrame({
            "sequence": ["ASV_1", "ASV_2"],
            "ko:K00001": [2.0, 1.0],
            "ko:K00002": [3.0, 0.0],
            "ko:K00003": [0.0, 5.0],
        })
        # K00001 + K00002 -> PGPT_SHARED (multiple KOs in same PGPT)
        # K00002 -> PGPT_SHARED and PGPT_MULTI_A and PGPT_MULTI_B (one KO in multiple PGPTs)
        # K00003 -> PGPT_MULTI_B
        pathways = pl.DataFrame({
            "KO": ["ko:K00001", "ko:K00002", "ko:K00002", "ko:K00002", "ko:K00003"],
            "Lv3": ["PGPT_SHARED", "PGPT_SHARED", "PGPT_MULTI_A", "PGPT_MULTI_B", "PGPT_MULTI_B"],
        })

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")
        out_dir = tmp_path / "out"

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            out_path = generate_stratified_analysis(
                merged_table_path=ftable_path,
                ko_predicted_path=ko_path,
                output_dir=out_dir,
                taxonomic_level="Family",
                pgpt_level="Lv3",
                keep_unclassified=True,
            )

        res = pl.read_csv(out_path, separator="\t").sort(["Family", "Lv3", "Sample"])

        # Manual exact calculation:
        # ASV_1 copies: PGPT_SHARED = 2 + 3 = 5, PGPT_MULTI_A = 3, PGPT_MULTI_B = 3
        # ASV_2 copies: PGPT_SHARED = 1,         PGPT_MULTI_A = 0, PGPT_MULTI_B = 5
        # S1:
        #   PGPT_SHARED  = 10*5 + 3*1 = 53.0
        #   PGPT_MULTI_A = 10*3 + 3*0 = 30.0
        #   PGPT_MULTI_B = 10*3 + 3*5 = 45.0
        # S2:
        #   PGPT_SHARED  = 0*5 + 4*1  = 4.0
        #   PGPT_MULTI_A = 0*3 + 4*0  = 0.0 (omitted)
        #   PGPT_MULTI_B = 0*3 + 4*5  = 20.0
        expected = pl.DataFrame({
            "Family": ["FamA", "FamA", "FamA", "FamA", "FamA"],
            "Lv3": ["PGPT_MULTI_A", "PGPT_MULTI_B", "PGPT_MULTI_B", "PGPT_SHARED", "PGPT_SHARED"],
            "Sample": ["S1", "S1", "S2", "S1", "S2"],
            "Total_PGPT_Abundance": [30.0, 45.0, 20.0, 53.0, 4.0],
        }).sort(["Family", "Lv3", "Sample"])

        pl_testing.assert_frame_equal(res, expected, check_dtypes=False)

    def test_conservation_law_vs_unstratified(self, tmp_path):
        """
        Law of Conservation test:
        Given identical synthetic (seqtab_norm, KO_predicted, taxonomy, pathways),
        summing stratified Total_PGPT_Abundance over all taxa (with keep_unclassified=True)
        MUST equal the unstratified PGPT abundance from gen_ko_abun + unstrat_pgpt
        for every (PGPT, Sample) pair within 1e-6 tolerance.
        """
        sample_cols = ["S1", "S2", "S3"]
        ko_cols = ["ko:K00001", "ko:K00002", "ko:K00003", "ko:K00004"]

        seqtab_norm = pl.DataFrame({
            "ASV_ID": ["ASV_1", "ASV_2", "ASV_3", "ASV_4", "ASV_5", "ASV_6"],
            "S1": [10000.0, 10.0, 250.5, 0.0, 42.25, 17.5],
            "S2": [0.0, 500.0, 12.75, 88.0, 0.0, 33.0],
            "S3": [15.5, 0.0, 0.0, 120.0, 99.75, 0.0],
        })
        taxonomy = pl.DataFrame({
            "ASV_ID": ["ASV_1", "ASV_2", "ASV_3", "ASV_4", "ASV_5", "ASV_6"],
            "Family": ["Fam1", "Fam1", "Fam2", "Fam2", None, None],
        })
        ftable = seqtab_norm.join(taxonomy, on="ASV_ID", how="left").select(
            ["ASV_ID", "Family"] + sample_cols
        )

        ko_df = pl.DataFrame({
            "sequence": ["ASV_1", "ASV_2", "ASV_3", "ASV_4", "ASV_5", "ASV_6"],
            "ko:K00001": [0.0, 2.0, 1.5, 0.0, 3.0, 0.0],
            "ko:K00002": [1.0, 0.0, 4.0, 2.0, 0.0, 1.0],
            "ko:K00003": [0.0, 5.0, 0.0, 1.0, 2.5, 0.0],
            "ko:K00004": [2.0, 1.0, 0.0, 0.0, 0.0, 4.0],  # Unmapped KO (not in pathways)
            "metadata_NSTI": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "closest_reference_genome": ["G1", "G2", "G3", "G4", "G5", "G6"],
        })

        pathways = pl.DataFrame({
            "KO": ["ko:K00001", "ko:K00002", "ko:K00002", "ko:K00003"],
            "Lv3": ["PGPT_N", "PGPT_N", "PGPT_P", "PGPT_FE"],
        })

        # 1. Run unstratified pipeline (gen_ko_abun + unstrat_pgpt)
        lf_func = ko_df.rename({"sequence": "ASV_ID"}).select(["ASV_ID"] + ko_cols).lazy()
        df_unstrat_ko = _unstrat_funcs_only_by_samples_polars(
            lf_func=lf_func,
            lf_norm=seqtab_norm.lazy(),
            ko_cols=ko_cols,
            sample_cols=sample_cols,
            id_col="ASV_ID",
        ).collect()

        unstrat_ko_path = _write_tsv_gz(df_unstrat_ko, tmp_path / "pred_metagenome_unstrat.tsv.gz")
        with patch(
            "pgptracker.stage1_processing.unstrat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            unstrat_pgpt_path = generate_unstratified_pgpt(
                unstrat_ko_path=unstrat_ko_path,
                output_dir=tmp_path / "unstrat_out",
                pgpt_level="Lv3",
            )

        # 2. Run stratified pipeline with keep_unclassified=True
        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            strat_pgpt_path = generate_stratified_analysis(
                merged_table_path=ftable_path,
                ko_predicted_path=ko_path,
                output_dir=tmp_path / "strat_out",
                taxonomic_level="Family",
                pgpt_level="Lv3",
                keep_unclassified=True,
            )

        # 3. Compare sum over all taxa vs unstratified for every (PGPT, Sample)
        df_unstrat_wide = pl.read_csv(unstrat_pgpt_path, separator="\t")
        df_unstrat_long = df_unstrat_wide.unpivot(
            index="Lv3",
            on=sample_cols,
            variable_name="Sample",
            value_name="Unstrat_Abundance",
        )

        df_strat = pl.read_csv(strat_pgpt_path, separator="\t")
        df_strat_sum = df_strat.group_by(["Lv3", "Sample"]).agg(
            pl.col("Total_PGPT_Abundance").sum().alias("Strat_Sum")
        )

        comparison = (
            df_unstrat_long.join(df_strat_sum, on=["Lv3", "Sample"], how="full", coalesce=True)
            .with_columns(
                pl.col("Unstrat_Abundance").fill_null(0.0),
                pl.col("Strat_Sum").fill_null(0.0),
            )
            .with_columns(
                (pl.col("Strat_Sum") - pl.col("Unstrat_Abundance")).abs().alias("Abs_Diff")
            )
        )

        max_diff = comparison["Abs_Diff"].max()
        assert max_diff <= 1e-6, f"Conservation law violated! Max abs diff = {max_diff}\n{comparison}"

    def test_keep_unclassified_false_difference_equals_unclassified_asvs(self, tmp_path):
        """
        Verifies that with keep_unclassified=False:
        - Stratified sum <= unstratified value for every (PGPT, Sample)
        - The exact difference equals the contribution of unclassified ASVs.
        """
        sample_cols = ["S1", "S2"]
        ko_cols = ["ko:K00001", "ko:K00002"]

        seqtab_norm = pl.DataFrame({
            "ASV_ID": ["A1", "A2", "A3_unclass", "A4_unclass"],
            "S1": [10.0, 20.0, 50.0, 5.0],
            "S2": [0.0, 15.0, 0.0, 30.0],
        })
        ftable = seqtab_norm.with_columns(
            pl.Series("Family", ["Fam1", "Fam2", None, None])
        ).select(["ASV_ID", "Family"] + sample_cols)

        ko_df = pl.DataFrame({
            "sequence": ["A1", "A2", "A3_unclass", "A4_unclass"],
            "ko:K00001": [2.0, 1.0, 4.0, 0.0],
            "ko:K00002": [0.0, 3.0, 1.0, 2.0],
        })
        pathways = pl.DataFrame({
            "KO": ["ko:K00001", "ko:K00002"],
            "Lv3": ["PGPT_1", "PGPT_2"],
        })

        # Unstratified
        lf_func = ko_df.rename({"sequence": "ASV_ID"}).lazy()
        df_unstrat_ko = _unstrat_funcs_only_by_samples_polars(
            lf_func=lf_func,
            lf_norm=seqtab_norm.lazy(),
            ko_cols=ko_cols,
            sample_cols=sample_cols,
            id_col="ASV_ID",
        ).collect()
        unstrat_ko_path = _write_tsv_gz(df_unstrat_ko, tmp_path / "pred_metagenome_unstrat.tsv.gz")
        with patch(
            "pgptracker.stage1_processing.unstrat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            unstrat_pgpt_path = generate_unstratified_pgpt(
                unstrat_ko_path, tmp_path / "unstrat_out", "Lv3"
            )

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            strat_false_path = generate_stratified_analysis(
                ftable_path, ko_path, tmp_path / "strat_false", "Family", "Lv3", keep_unclassified=False
            )
            strat_true_path = generate_stratified_analysis(
                ftable_path, ko_path, tmp_path / "strat_true", "Family", "Lv3", keep_unclassified=True
            )

        df_unstrat_long = pl.read_csv(unstrat_pgpt_path, separator="\t").unpivot(
            index="Lv3", on=sample_cols, variable_name="Sample", value_name="Unstrat"
        )
        df_false = pl.read_csv(strat_false_path, separator="\t")
        df_true = pl.read_csv(strat_true_path, separator="\t")

        assert "Unclassified_Family" not in df_false["Family"].to_list()

        false_sum = df_false.group_by(["Lv3", "Sample"]).agg(
            pl.col("Total_PGPT_Abundance").sum().alias("Strat_False")
        )
        unclass_only = df_true.filter(pl.col("Family") == "Unclassified_Family").select(
            ["Lv3", "Sample", pl.col("Total_PGPT_Abundance").alias("Unclass_Contrib")]
        )

        comp = (
            df_unstrat_long.join(false_sum, on=["Lv3", "Sample"], how="left")
            .join(unclass_only, on=["Lv3", "Sample"], how="left")
            .with_columns(
                pl.col("Strat_False").fill_null(0.0),
                pl.col("Unclass_Contrib").fill_null(0.0),
            )
        )

        for row in comp.iter_rows(named=True):
            assert row["Strat_False"] <= row["Unstrat"] + 1e-9
            assert (row["Unstrat"] - row["Strat_False"]) == pytest.approx(
                row["Unclass_Contrib"], abs=1e-6
            )

    def test_nsti_filtered_asvs_in_ko_predicted_do_not_contaminate(self, tmp_path):
        """
        Ensures ASVs present in KO_predicted.tsv.gz (e.g., high-NSTI ASVs filtered out
        upstream by gen_ko_abun.py) that are absent from norm_wt_feature_table.tsv
        never contaminate the stratified results.
        """
        ftable = pl.DataFrame({
            "ASV_ID": ["ASV_VALID"],
            "Family": ["Fam1"],
            "S1": [5.0],
        })
        # KO_predicted contains high-NSTI ASVs not present in ftable
        ko_df = pl.DataFrame({
            "sequence": ["ASV_VALID", "ASV_HIGH_NSTI_1", "ASV_HIGH_NSTI_2"],
            "ko:K00001": [2.0, 999.0, 500.0],
            "ko:K00002": [0.0, 100.0, 200.0],
            "metadata_NSTI": [0.1, 2.5, 3.8],
        })
        pathways = pl.DataFrame({
            "KO": ["ko:K00001", "ko:K00002"],
            "Lv3": ["PGPT_1", "PGPT_2"],
        })

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            out_path = generate_stratified_analysis(
                ftable_path, ko_path, tmp_path / "out", "Family", "Lv3", keep_unclassified=True
            )

        res = pl.read_csv(out_path, separator="\t")
        assert res.height == 1
        assert res["Lv3"].to_list() == ["PGPT_1"]
        assert res["Total_PGPT_Abundance"].item() == pytest.approx(10.0, abs=1e-9)

    def test_no_matching_data_raises_runtime_error(self, tmp_path):
        """Raises RuntimeError when no KO predictions match the pathway database."""
        ftable = pl.DataFrame({
            "ASV_ID": ["ASV_1"],
            "Family": ["Fam1"],
            "S1": [10.0],
        })
        ko_df = pl.DataFrame({
            "sequence": ["ASV_1"],
            "ko:K99999": [5.0],
        })
        pathways = pl.DataFrame({
            "KO": ["ko:K00001"],
            "Lv3": ["PGPT_1"],
        })

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            with pytest.raises(RuntimeError, match="No matching data found"):
                generate_stratified_analysis(
                    ftable_path, ko_path, tmp_path / "out", "Family", "Lv3"
                )

    def test_zero_abundance_sample_and_zero_pgpt_copies_asvs(self, tmp_path):
        """
        Edge cases:
        - A sample whose total abundance across all ASVs is 0 produces no rows and does not
          affect non-zero samples.
        - ASVs with 0 PGPT_Copies (either 0 KO copies or only unmapped KOs) contribute 0
          and never inflate or distort other ASVs in the same taxon.
        """
        ftable = pl.DataFrame({
            "OTU/ASV_ID": ["ASV_1", "ASV_2", "ASV_3", "ASV_4"],
            "Family": ["Fam1", "Fam1", "Fam1", "Fam2"],
            "S_active": [10.0, 500.0, 200.0, 5.0],
            "S_zero": [0.0, 0.0, 0.0, 0.0],
        })
        ko_df = pl.DataFrame({
            "sequence": ["ASV_1", "ASV_2", "ASV_3", "ASV_4"],
            "ko:K00001": [3.0, 0.0, 0.0, 0.0],   # ASV_2 has 0 copies of mapped KO
            "ko:K99999": [0.0, 0.0, 10.0, 4.0],  # ASV_3 & ASV_4 only have unmapped KO -> 0 PGPT copies
        })
        pathways = pl.DataFrame({
            "KO": ["ko:K00001"],
            "Lv3": ["PGPT_1"],
        })

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")

        with patch(
            "pgptracker.stage1_processing.strat_pgpt.load_pathways_db",
            return_value=pathways,
        ):
            out_path = generate_stratified_analysis(
                ftable_path, ko_path, tmp_path / "out", "Family", "Lv3", keep_unclassified=True
            )

        res = pl.read_csv(out_path, separator="\t")
        assert res.height == 1
        assert "S_zero" not in res["Sample"].to_list()
        assert "Fam2" not in res["Family"].to_list()
        assert res["Family"].item() == "Fam1"
        assert res["Lv3"].item() == "PGPT_1"
        assert res["Sample"].item() == "S_active"
        # Only ASV_1 contributes: 10.0 * 3.0 = 30.0
        assert res["Total_PGPT_Abundance"].item() == pytest.approx(30.0, abs=1e-9)

    def test_consistency_across_pgpt_levels_and_taxonomic_ranks(self, tmp_path):
        """
        Validates mathematical consistency across:
        - All five PGPT hierarchical levels (Lv1..Lv5) using the real bundled PLaBAse DB
        - Multiple taxonomic ranks (Phylum, Family, Genus)
        For every (PGPT_level, Sample), summing stratified totals over all taxa
        (keep_unclassified=True) MUST match across Phylum, Family, Genus and equal
        the unstratified pipeline total within 1e-6.
        """
        from pgptracker.stage1_processing.unstrat_pgpt import load_pathways_db

        # Pick real KOs present across Lv1..Lv5 in bundled pathways_plabase.txt
        lv5_db = load_pathways_db("Lv5")
        real_kos = lv5_db["KO"].unique().sort().head(6).to_list()
        assert len(real_kos) == 6

        sample_cols = ["S1", "S2", "S3"]
        seqtab_norm = pl.DataFrame({
            "ASV_ID": ["A1", "A2", "A3", "A4", "A5"],
            "S1": [120.0, 35.5, 0.0, 80.0, 15.0],
            "S2": [0.0, 210.0, 44.25, 12.0, 0.0],
            "S3": [50.0, 0.0, 90.0, 0.0, 30.5],
        })
        ftable = seqtab_norm.with_columns([
            pl.Series("Phylum", ["P1", "P1", "P2", "P2", None]),
            pl.Series("Family", ["F1", "F1", "F2", None, None]),
            pl.Series("Genus", ["G1", "G2", None, None, None]),
        ]).select(["ASV_ID", "Phylum", "Family", "Genus"] + sample_cols)

        ko_data = {"sequence": ["A1", "A2", "A3", "A4", "A5"]}
        copy_patterns = [
            [2.0, 0.0, 1.0, 3.0, 0.0],
            [0.0, 4.0, 0.0, 1.0, 2.0],
            [1.0, 1.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 2.0, 1.0],
            [3.0, 2.0, 0.0, 0.0, 4.0],
            [0.0, 1.0, 1.0, 1.0, 0.0],
        ]
        for ko, copies in zip(real_kos, copy_patterns):
            ko_data[ko] = copies
        ko_df = pl.DataFrame(ko_data)

        ftable_path = _write_tsv(ftable, tmp_path / "norm_wt_feature_table.tsv")
        ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")

        # Unstratified KO matrix once
        df_unstrat_ko = _unstrat_funcs_only_by_samples_polars(
            lf_func=ko_df.rename({"sequence": "ASV_ID"}).lazy(),
            lf_norm=seqtab_norm.lazy(),
            ko_cols=real_kos,
            sample_cols=sample_cols,
            id_col="ASV_ID",
        ).collect()
        unstrat_ko_path = _write_tsv_gz(df_unstrat_ko, tmp_path / "pred_metagenome_unstrat.tsv.gz")

        # Verify conservation across all 5 PGPT levels (Lv1..Lv5)
        for pgpt_level in ["Lv1", "Lv2", "Lv3", "Lv4", "Lv5"]:
            unstrat_path = generate_unstratified_pgpt(
                unstrat_ko_path, tmp_path / f"unstrat_{pgpt_level}", pgpt_level
            )
            df_unstrat_long = pl.read_csv(unstrat_path, separator="\t").unpivot(
                index=pgpt_level, on=sample_cols, variable_name="Sample", value_name="Unstrat"
            )

            ranks_to_check = ["Phylum", "Family", "Genus"] if pgpt_level == "Lv3" else ["Family"]
            for rank in ranks_to_check:
                strat_path = generate_stratified_analysis(
                    merged_table_path=ftable_path,
                    ko_predicted_path=ko_path,
                    output_dir=tmp_path / f"strat_{rank}_{pgpt_level}",
                    taxonomic_level=rank,
                    pgpt_level=pgpt_level,
                    keep_unclassified=True,
                )
                df_strat_sum = pl.read_csv(strat_path, separator="\t").group_by(
                    [pgpt_level, "Sample"]
                ).agg(pl.col("Total_PGPT_Abundance").sum().alias("Strat_Sum"))

                comp = (
                    df_unstrat_long.join(df_strat_sum, on=[pgpt_level, "Sample"], how="full", coalesce=True)
                    .with_columns(
                        pl.col("Unstrat").fill_null(0.0),
                        pl.col("Strat_Sum").fill_null(0.0),
                    )
                    .with_columns((pl.col("Strat_Sum") - pl.col("Unstrat")).abs().alias("Diff"))
                )
                assert comp["Diff"].max() <= 1e-6, (
                    f"Mismatch at {rank}/{pgpt_level}: max diff = {comp['Diff'].max()}"
                )


def test_stratify_cli_keep_unclassified_flag_default_and_forwarding(tmp_path, monkeypatch):
    """Verify pgptracker stratify --keep-unclassified defaults to False and forwards True."""
    from unittest.mock import MagicMock
    from pgptracker.cli.cli import create_parser
    from pgptracker.cli import subcommands

    mock_gen = MagicMock(return_value=tmp_path / "genus_stratified_pgpt.tsv")
    monkeypatch.setattr(subcommands, "generate_stratified_analysis", mock_gen)

    parser = create_parser()
    base_argv = [
        "stratify",
        "-i", str(tmp_path / "merged.tsv"),
        "-k", str(tmp_path / "ko.tsv.gz"),
        "-o", str(tmp_path / "out"),
        "-l", "Family",
        "--pgpt-level", "Lv3",
    ]

    # Default (flag omitted) -> keep_unclassified=False
    args_default = parser.parse_args(base_argv)
    assert args_default.keep_unclassified is False
    assert args_default.func(args_default) == 0
    assert mock_gen.call_args.kwargs["keep_unclassified"] is False

    # Explicit --keep-unclassified -> keep_unclassified=True
    args_keep = parser.parse_args(base_argv + ["--keep-unclassified"])
    assert args_keep.keep_unclassified is True
    assert args_keep.func(args_keep) == 0
    assert mock_gen.call_args.kwargs["keep_unclassified"] is True


def test_stratify_sparse_over_100_rows_and_leading_zero_asv_ids(tmp_path):
    """Regression test for BUG-ST1-013: sparse >100-row tables and leading-zero ASV IDs."""
    import gzip
    from pgptracker.stage1_processing.strat_pgpt import collapse_ko_to_pgpt_by_asv, generate_stratified_analysis

    n_rows = 106
    ko_lines = ["sequence\tko:K00001\tmetadata_NSTI"]
    ft_lines = ["OTU/ASV_ID\tKingdom\tPhylum\tClass\tOrder\tFamily\tGenus\tSpecies\tS_sparse"]
    for i in range(1, n_rows + 1):
        asv = f"{i:04d}"
        ko_val = "0.5" if i == n_rows else "0"
        ft_val = "12.5" if i == n_rows else "0"
        ko_lines.append(f"{asv}\t{ko_val}\t0.1")
        ft_lines.append(f"{asv}\tBacteria\tFirmicutes\tBacilli\tBacillales\tBacillaceae\tBacillus\tSubtilis\t{ft_val}")

    ko_path = tmp_path / "sparse_ko.tsv.gz"
    ft_path = tmp_path / "sparse_ft.tsv"
    with gzip.open(ko_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(ko_lines) + "\n")
    ft_path.write_text("\n".join(ft_lines) + "\n", encoding="utf-8")

    tax_map = pl.DataFrame({
        "OTU/ASV_ID": [f"{i:04d}" for i in range(1, n_rows + 1)],
        "Family": ["Bacillaceae"] * n_rows,
    })
    pathways = pl.DataFrame({"KO": ["ko:K00001"], "Lv3": ["NITROGEN_FIXATION"]})
    collapsed = collapse_ko_to_pgpt_by_asv(ko_path, tax_map, pathways, "Family", "Lv3")
    assert collapsed.height == 1
    assert collapsed["OTU/ASV_ID"][0] == "0106"
    assert collapsed["PGPT_Copies"][0] == pytest.approx(0.5)

    with patch("pgptracker.stage1_processing.strat_pgpt.load_pathways_db", return_value=pathways):
        out_path = generate_stratified_analysis(
            merged_table_path=ft_path,
            ko_predicted_path=ko_path,
            output_dir=tmp_path / "out_sparse_strat",
            taxonomic_level="Family",
            pgpt_level="Lv3",
        )
    df_out = pl.read_csv(out_path, separator="\t")
    assert df_out.height == 1
    assert df_out["Sample"][0] == "S_sparse"
    assert df_out["Total_PGPT_Abundance"][0] == pytest.approx(6.25)
