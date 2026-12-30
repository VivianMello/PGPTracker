"""Regression tests for v1.6 bug-hunt findings (BH-01 through BH-17)."""

from __future__ import annotations

import argparse
import io
import gzip
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
import pytest


def test_bh01_permanova_rejects_duplicate_metadata_ids():
    from pgptracker.stage2_analysis.diversity import calculate_beta_diversity, permanova_test

    df_clr = pl.DataFrame(
        {
            "Sample": ["S1", "S2", "S3", "S4"],
            "F1": [1.0, -1.0, 2.0, -2.0],
            "F2": [-1.0, 1.0, -2.0, 2.0],
        }
    )
    dm = calculate_beta_diversity(df_clr, "Sample", "aitchison")
    meta_dup = pl.DataFrame(
        {
            "Sample": ["S1", "S1", "S2", "S3", "S4"],
            "Group": ["A", "A", "A", "B", "B"],
        }
    )
    with pytest.raises(ValueError, match="Duplicate sample IDs"):
        permanova_test(dm, meta_dup, "Sample", "~Group")


def test_bh01_pipeline_st2_rejects_duplicate_metadata_ids(tmp_path):
    from pgptracker.stage2_analysis.pipeline_st2 import run_stage2_pipeline

    tbl = tmp_path / "tbl.tsv"
    meta = tmp_path / "meta.tsv"
    tbl.write_text("Lv3\tS1\tS2\tS3\tS4\nF1\t10\t20\t30\t40\nF2\t5\t15\t25\t35\n")
    meta.write_text("#SampleID\tGroup\nS1\tA\nS1\tA\nS2\tA\nS3\tB\nS4\tB\n")
    args = argparse.Namespace(
        input_table=str(tbl),
        metadata=str(meta),
        output_dir=str(tmp_path / "out"),
        group_col="Group",
        target_col=None,
        orientation="D_N",
        feature_col_name="Lv3",
        input_format="wide",
        metadata_id_col="#SampleID",
        clr_method="multiplicative",
        run_stats=True,
        run_ml=False,
        ml_type="classification",
        min_group_size=1,
        seed=42,
        tsne_perplexity=2.0,
        generate_report=False,
        run_plots=False,
        export_mqc=False,
        export_r=False,
        plot_formats=["png"],
        verbose=False,
    )
    with pytest.raises(SystemExit):
        run_stage2_pipeline(args)


def test_bh05_report_html_and_multiqc_handle_all_nan_q_values(tmp_path):
    from pgptracker.stage2_analysis.report_html import (
        export_multiqc_tables,
        generate_stage2_html_report,
    )

    stats_dir = tmp_path / "statistics"
    div_dir = tmp_path / "diversity"
    stats_dir.mkdir()
    div_dir.mkdir()
    (stats_dir / "differential_abundance_results.tsv").write_text(
        "Feature\ttest_statistic\tp_value\tepsilon_sq\tq_value\nF1\tNaN\tNaN\tNaN\tNaN\n"
    )
    (div_dir / "alpha_diversity.tsv").write_text("Sample\tMetric\tValue\n")

    html_path = generate_stage2_html_report(tmp_path)
    mqc_paths = export_multiqc_tables(tmp_path)
    assert html_path.exists()
    assert len(mqc_paths) >= 2


def test_bh06_unstrat_pgpt_preserves_zero_sample_and_rejects_bare_ko(tmp_path):
    from pgptracker.stage1_processing.unstrat_pgpt import generate_unstratified_pgpt

    ko_with_zero = tmp_path / "ko_zero.tsv"
    ko_with_zero.write_text("function\tS1\tS_zero\nko:K02584\t10.0\t0.0\n")
    mock_pw = pl.DataFrame({"KO": ["ko:K02584"], "Lv3": ["NITROGEN_ACQUISITION"]})

    with patch(
        "pgptracker.stage1_processing.unstrat_pgpt.load_pathways_db",
        return_value=mock_pw,
    ):
        out_path = generate_unstratified_pgpt(ko_with_zero, tmp_path / "out", "Lv3")
        df_out = pl.read_csv(out_path, separator="\t")
        assert df_out.columns == ["Lv3", "S1", "S_zero"]
        assert df_out["S_zero"][0] == 0.0

        bare_ko = tmp_path / "ko_bare.tsv"
        bare_ko.write_text("function\tS1\tS2\nK02584\t10.0\t5.0\n")
        with pytest.raises(ValueError, match="Zero matching KO entries"):
            generate_unstratified_pgpt(bare_ko, tmp_path / "out2", "Lv3")


def test_bh08_pipeline_st2_validates_group_col_and_min_group_size(tmp_path):
    from pgptracker.stage2_analysis.pipeline_st2 import run_stage2_pipeline

    tbl = tmp_path / "tbl.tsv"
    meta = tmp_path / "meta.tsv"
    tbl.write_text("Lv3\tS1\tS2\nF1\t10\t20\nF2\t5\t15\n")
    meta.write_text("#SampleID\tGroup\nS1\tA\nS2\tB\n")

    base_kwargs = dict(
        input_table=str(tbl),
        metadata=str(meta),
        output_dir=str(tmp_path / "out_bad_col"),
        target_col=None,
        orientation="D_N",
        feature_col_name="Lv3",
        input_format="wide",
        metadata_id_col="#SampleID",
        clr_method="multiplicative",
        run_stats=True,
        run_ml=False,
        ml_type="classification",
        seed=42,
        tsne_perplexity=2.0,
        generate_report=False,
        run_plots=False,
        export_mqc=False,
        export_r=False,
        plot_formats=["png"],
        verbose=False,
    )

    with pytest.raises(ValueError, match="missing required --group-col"):
        run_stage2_pipeline(argparse.Namespace(group_col="TypoCol", min_group_size=1, **base_kwargs))

    base_kwargs["output_dir"] = str(tmp_path / "out_min_grp")
    with pytest.raises(ValueError, match="--min-group-size 3 left 0 sample"):
        run_stage2_pipeline(argparse.Namespace(group_col="Group", min_group_size=3, **base_kwargs))


def test_bh10_validator_nd_leading_zero_custom_id_col(tmp_path):
    from pgptracker.utils.validator import validate_dataset

    tbl = tmp_path / "tbl.tsv"
    meta = tmp_path / "meta.tsv"
    tbl.write_text("custom_id\tF1\tF2\n001\t10\t20\n010\t5\t15\n")
    meta.write_text("custom_id\tGroup\n001\tA\n010\tB\n")

    rep = validate_dataset(
        input_table=tbl,
        metadata=meta,
        input_format="wide",
        orientation="N_D",
        metadata_id_col="custom_id",
        strict=True,
    )
    assert rep.passed, rep.errors


def test_bh11a_export_r_rsplit_pipe_in_taxon():
    from pgptracker.stage2_analysis.export_r import _build_tax_table

    df = _build_tax_table(["Taxon|Sub|NITROGEN_FIXATION"])
    assert df.to_dicts() == [
        {
            "Feature": "Taxon|Sub|NITROGEN_FIXATION",
            "Taxon": "Taxon|Sub",
            "PGPT": "NITROGEN_FIXATION",
        }
    ]


def test_bh12_clr_nd_pipe_rename_avoids_duplicate_error(tmp_path):
    from pgptracker.stage2_analysis.clr_normalize import apply_clr

    tbl = tmp_path / "tbl.tsv"
    tbl.write_text("Sample\tA|B\tA_B\nS1\t10\t20\nS2\t5\t15\n")
    paths = apply_clr(
        tbl,
        "wide",
        tmp_path / "out",
        "data",
        wide_orientation="N_D",
        wide_id_col="Sample",
        keep_feature_cols_separate=True,
    )
    df_clr = pl.read_csv(paths["clr_wide_N_D"], separator="\t")
    assert df_clr.shape == (2, 3)
    assert len(set(df_clr.columns)) == 3


def test_bh13_gen_ko_abun_rejects_all_zero_table(tmp_path):
    from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline

    (tmp_path / "tbl.tsv").write_text("#OTU ID\tS1\tS2\nASV1\t0\t0\n")
    (tmp_path / "mrk.tsv").write_text("sequence\t16S_rRNA_Count\tmetadata_NSTI\nASV1\t2\t0.1\n")
    (tmp_path / "ko.tsv").write_text("sequence\tko:K02584\nASV1\t1\n")

    with pytest.raises(ValueError, match="Zero non-zero KO abundances"):
        run_metagenome_pipeline(
            tmp_path / "tbl.tsv",
            tmp_path / "mrk.tsv",
            tmp_path / "ko.tsv",
            tmp_path / "out",
        )


def test_bh14_alpha_diversity_empty_and_nan():
    from pgptracker.stage2_analysis.diversity import calculate_alpha_diversity

    empty_df = pl.DataFrame(
        {"Sample": pl.Series([], dtype=pl.String), "F1": pl.Series([], dtype=pl.Float64)}
    )
    out_empty = calculate_alpha_diversity(empty_df, "Sample", ["shannon"])
    assert out_empty.columns == ["Sample", "Metric", "Value"]
    assert out_empty.height == 0

    nan_df = pl.DataFrame({"Sample": ["S1", "S2"], "F1": [10.0, np.nan], "F2": [5.0, 5.0]})
    out_nan = calculate_alpha_diversity(nan_df, "Sample", ["shannon", "pielou_e", "simpson"])
    s2_vals = out_nan.filter(pl.col("Sample") == "S2")["Value"].to_list()
    assert s2_vals == [None, None, None]


def test_bh16_cli_db_profile_preserved_and_html_removed():
    from pgptracker.cli.cli import create_parser

    parser = create_parser()
    args = parser.parse_args(
        ["db", "--profile", "production", "build", "--out-dir", "/tmp/x", "--from-dir", "/tmp/y"]
    )
    assert getattr(args, "profile", None) == "production"

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "analysis",
                "-i", "t.tsv",
                "-m", "m.tsv",
                "--group-col", "G",
                "--plot-formats", "html",
            ]
        )


def test_bh17_ordination_single_feature_and_small_sample():
    from pgptracker.stage2_analysis.ordination import run_pca, run_tsne

    df_1f = pl.DataFrame({"Sample": ["S1", "S2", "S3"], "F1": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="Cannot run PCA with n_components=2"):
        run_pca(df_1f, "Sample", n_components=2)

    tsne_df = run_tsne(np.array([[1.0], [2.0], [3.0]]), ["S1", "S2", "S3"], perplexity=1.0)
    assert tsne_df.shape == (3, 3)

    with pytest.raises(ValueError, match="fewer than 2 samples"):
        run_tsne(np.array([[1.0, 2.0]]), ["S1"], perplexity=1.0)


def test_bh07_gui_utils_leading_zero_csv_gz_and_dup_meta(tmp_path):
    from pgptracker.gui import utils

    clr_p = tmp_path / "clr.tsv"
    meta_p = tmp_path / "meta.tsv"
    clr_p.write_text("Sample\tF1\tF2\n001\t1.0\t-1.0\n010\t-1.0\t1.0\n")
    meta_p.write_text("sample_id\tGroup\n001\tA\n001\tA\n010\tB\n")

    df_clr = utils.load_tsv_file.__wrapped__(clr_p)
    df_meta = utils.load_tsv_file.__wrapped__(meta_p)
    merged, _, _, _, _ = utils.merge_data(df_clr, df_meta, "sample_id", clr_filename="clr.tsv")
    assert merged.height == 2
    assert set(merged["Sample"].to_list()) == {"001", "010"}

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(b"sample_id,F1,F2\n001,1.0,-1.0\n010,-1.0,1.0\n")
    buf.seek(0)
    buf.name = "test.csv.gz"
    df_csv_gz = utils.load_uploaded_file.__wrapped__(buf)
    assert df_csv_gz.columns == ["sample_id", "F1", "F2"]
    assert df_csv_gz["sample_id"].dtype == pl.String


def test_bh02_bh03_bh09_stage3_loaders_and_fallbacks(tmp_path):
    pytest.importorskip("pycirclize")
    from pgptracker.stage3_visualization.runner import (
        _load_clr_table,
        _load_metadata,
        _load_stratified_from_raw_wide,
        run_stage3_visualization,
    )

    # BH-02: prefers clr_wide_N_D_data.tsv over clr_wide_D_N_split_data.tsv
    s2 = tmp_path / "s2"
    norm = s2 / "normalization"
    norm.mkdir(parents=True)
    (norm / "clr_wide_D_N_split_data.tsv").write_text(
        "Feature_Level_1\tFeature_Level_2\t001\t010\nBacillus\tNITROGEN\t1.0\t-1.0\n"
    )
    clr_split = _load_clr_table(s2)
    assert list(clr_split.index) == ["Bacillus|NITROGEN"]
    assert list(clr_split.columns) == ["001", "010"]

    (norm / "clr_wide_N_D_data.tsv").write_text(
        "Sample\tBacillus|NITROGEN\n001\t1.0\n010\t-1.0\n"
    )
    clr_nd = _load_clr_table(s2)
    assert list(clr_nd.index) == ["Bacillus|NITROGEN"]
    assert list(clr_nd.columns) == ["001", "010"]

    # BH-03: metadata preserves leading-zero IDs and deduplicates
    meta_p = tmp_path / "meta.tsv"
    meta_p.write_text("Sample\tGroup\n001\tA\n001\tA\n010\tB\n")
    meta_df = _load_metadata(s2, meta_p)
    assert list(meta_df.index) == ["001", "010"]

    # BH-09: stratified fallback from raw_wide_N_D_data.tsv + skip PCA biplot gracefully
    strat_dir = tmp_path / "strat"
    (strat_dir / "normalization").mkdir(parents=True)
    (strat_dir / "normalization" / "raw_wide_N_D_data.tsv").write_text(
        "Sample\tTax|Sub|NITROGEN\n001\t10.0\n010\t5.0\n"
    )
    s_otu, s_tax = _load_stratified_from_raw_wide(strat_dir)
    assert s_tax.loc["Tax|Sub|NITROGEN", "Taxon"] == "Tax|Sub"
    assert s_tax.loc["Tax|Sub|NITROGEN", "PGPT"] == "NITROGEN"
    assert list(s_otu.columns) == ["001", "010"]

    s2_pca_only = tmp_path / "s2_pca"
    (s2_pca_only / "diversity").mkdir(parents=True)
    (s2_pca_only / "diversity" / "pca_scores.tsv").write_text(
        "Sample\tPC1\tPC2\n001\t1.0\t0.0\n010\t-1.0\t0.0\n"
    )
    res = run_stage3_visualization(
        s2_pca_only, tmp_path / "out_pca", group_col="Group", metadata_path=meta_p, formats=("png",), write_html=False
    )
    assert res.written_files == []


def test_bh04_stage3_circular_all_nan_and_chord_all_zero(tmp_path):
    pytest.importorskip("pycirclize")
    from pgptracker.stage3_visualization.circular import (
        build_chord_family_pgpt,
        build_circular_pgpt,
    )

    da = pd.DataFrame(
        {
            "Feature": ["CARBON_DIOXID_FIXATION", "NITROGEN_ACQUISITION"],
            "test_statistic": [np.nan, np.nan],
            "p_value": [np.nan, np.nan],
            "epsilon_sq": [np.nan, np.nan],
            "q_value": [np.nan, np.nan],
        }
    )
    written = build_circular_pgpt(da, tmp_path, stem="nan_test", formats=("png",))
    assert len(written) == 1 and written[0].exists()

    otu_zero = pd.DataFrame(
        {"S1": [0.0, 0.0], "S2": [0.0, 0.0]},
        index=["F1|CARBON_DIOXID_FIXATION", "F2|NITROGEN_ACQUISITION"],
    )
    tax = pd.DataFrame(
        {"Taxon": ["Bacillaceae", "Pseudomonadaceae"], "PGPT": ["CARBON_DIOXID_FIXATION", "NITROGEN_ACQUISITION"]},
        index=otu_zero.index,
    )
    assert build_chord_family_pgpt(otu_zero, tax, tmp_path, formats=("png",)) == []
