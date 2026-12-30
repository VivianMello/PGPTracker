"""
End-to-end integration tests for Stage 2 pipeline (pipeline_st2.run_stage2_pipeline).

Verifies both classification and regression modes, generating all TSV tables
and figures (.png and .pdf) and asserting that no generated plot is empty.

Run with: pytest tests/unit/test_pipeline_st2.py -v
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from pgptracker.stage2_analysis.pipeline_st2 import run_stage2_pipeline


def _build_synthetic_stage2_inputs(tmp_path: Path):
    """
    Creates a realistic long-format stratified feature table (12 samples, 3 groups,
    10 Taxon|PGPT features with clear group & continuous pH signals) and a metadata
    file that also includes an unmatched extra sample and a custom sample ID column.
    """
    rng = np.random.default_rng(42)
    samples = [f"S{i:02d}" for i in range(1, 13)]
    groups = ["Rhizo"] * 4 + ["Bulk"] * 4 + ["Compost"] * 4
    ph_vals = [5.4, 5.6, 5.5, 5.7, 6.8, 7.0, 6.9, 7.1, 7.9, 8.1, 8.0, 8.2]

    # Build long-format stratified table (Family, Lv3, Sample, Total_PGPT_Abundance)
    families = ["FamA", "FamB", "FamC", "FamD", "FamE"]
    pgpts = ["PGPT_N", "PGPT_P"]
    rows = []

    for s_idx, (sample, grp, ph) in enumerate(zip(samples, groups, ph_vals)):
        for f_idx, fam in enumerate(families):
            for p_idx, pgpt in enumerate(pgpts):
                base = 20.0
                if fam == "FamA" and pgpt == "PGPT_N":
                    # Strongly enriched in Rhizo (low pH)
                    base = 400.0 if grp == "Rhizo" else (80.0 if grp == "Bulk" else 15.0)
                elif fam == "FamB" and pgpt == "PGPT_P":
                    # Strongly enriched in Compost (high pH)
                    base = 15.0 if grp == "Rhizo" else (100.0 if grp == "Bulk" else 500.0)
                elif fam == "FamC" and pgpt == "PGPT_N":
                    # Linearly correlated with pH
                    base = 20.0 + (ph - 5.0) * 120.0
                elif fam == "FamD" and pgpt == "PGPT_P":
                    base = 250.0 if grp == "Bulk" else 40.0
                else:
                    base = 50.0 + float(rng.uniform(0.0, 20.0))

                val = max(1.0, base + float(rng.normal(0.0, 2.0)))
                rows.append({
                    "Family": fam,
                    "Lv3": pgpt,
                    "Sample": sample,
                    "Total_PGPT_Abundance": round(val, 4),
                })

    table_path = tmp_path / "family_stratified_pgpt.tsv"
    pl.DataFrame(rows).write_csv(table_path, separator="\t")

    # Include an unmatched extra sample with a 4th group and a null pH row on a matched sample
    # to verify matched-sample group detection and null-target filtering.
    meta_rows = {
        "CustomSampleID": samples + ["S_UNMATCHED_EXTRA"],
        "env_feature": groups + ["UnmatchedExtraGroup"],
        "ph": ph_vals + [6.5],
        "ph_with_null": ph_vals[:-1] + [None, 6.5],
    }
    meta_path = tmp_path / "metadata.tsv"
    pl.DataFrame(meta_rows).write_csv(meta_path, separator="\t")

    return table_path, meta_path


def _assert_non_empty_plots(directory: Path, base_names: list[str], formats: list[str]) -> None:
    for base in base_names:
        for fmt in formats:
            fig_path = directory / f"{base}.{fmt}"
            assert fig_path.exists(), f"Expected figure not found: {fig_path}"
            assert fig_path.stat().st_size > 0, f"Generated figure is empty: {fig_path}"


def test_run_stage2_pipeline_classification_end_to_end(tmp_path):
    """End-to-end Stage 2 pipeline in classification mode generating all tables and PNG/PDF plots."""
    table_path, meta_path = _build_synthetic_stage2_inputs(tmp_path)
    out_dir = tmp_path / "stage2_classification"

    args = argparse.Namespace(
        input_table=str(table_path),
        metadata=str(meta_path),
        output_dir=str(out_dir),
        group_col="env_feature",
        target_col="env_feature",
        orientation="D_N",
        feature_col_name="Lv3",
        input_format="long",
        metadata_id_col="CustomSampleID",
        run_stats=True,
        run_ml=True,
        ml_type="classification",
        tsne_perplexity=3.0,
        plot_formats=["png", "pdf"],
        verbose=False,
    )

    run_stage2_pipeline(args)

    # 1. Normalization outputs
    norm_dir = out_dir / "normalization"
    assert (norm_dir / "raw_wide_N_D_data.tsv").exists()
    assert (norm_dir / "clr_wide_N_D_data.tsv").exists()
    assert (norm_dir / "clr_wide_D_N_split_data.tsv").exists()

    # 2. Diversity & Ordination tables and figures
    div_dir = out_dir / "diversity"
    assert (div_dir / "alpha_diversity.tsv").exists()
    assert (div_dir / "pca_scores.tsv").exists()
    assert (div_dir / "tsne_scores.tsv").exists()
    assert (div_dir / "permanova_results.txt").exists()
    _assert_non_empty_plots(
        div_dir,
        [
            "alpha_observed_features",
            "alpha_shannon",
            "alpha_pielou_e",
            "alpha_simpson",
            "pca_biplot",
            "tsne_plot",
        ],
        ["png", "pdf"],
    )

    # 3. Statistical testing tables and figures
    stats_dir = out_dir / "statistics"
    stats_file = stats_dir / "differential_abundance_results.tsv"
    assert stats_file.exists()
    df_stats = pl.read_csv(stats_file, separator="\t")
    assert df_stats.height == 10
    assert df_stats["q_value"].is_not_nan().any()
    _assert_non_empty_plots(stats_dir, ["volcano_plot", "heatmap_significant"], ["png", "pdf"])

    # 4. Machine Learning (Classification: RF + Boruta)
    ml_dir = out_dir / "machine_learning"
    rf_file = ml_dir / "random_forest_importance.tsv"
    boruta_file = ml_dir / "boruta_selection.tsv"
    assert rf_file.exists() and pl.read_csv(rf_file, separator="\t").height > 0
    assert boruta_file.exists() and pl.read_csv(boruta_file, separator="\t").height == 10
    _assert_non_empty_plots(ml_dir, ["rf_importance", "heatmap_ml_top20"], ["png", "pdf"])


def test_run_stage2_pipeline_regression_end_to_end(tmp_path):
    """End-to-end Stage 2 pipeline in regression mode (with a null target sample) generating all PNG/PDF plots."""
    table_path, meta_path = _build_synthetic_stage2_inputs(tmp_path)
    out_dir = tmp_path / "stage2_regression"

    args = argparse.Namespace(
        input_table=str(table_path),
        metadata=str(meta_path),
        output_dir=str(out_dir),
        group_col="env_feature",
        target_col="ph_with_null",
        orientation="D_N",
        feature_col_name="Lv3",
        input_format="long",
        metadata_id_col="CustomSampleID",
        run_stats=True,
        run_ml=True,
        ml_type="regression",
        tsne_perplexity=3.0,
        plot_formats=["png", "pdf"],
        verbose=False,
    )

    run_stage2_pipeline(args)

    # Diversity & statistics plots
    _assert_non_empty_plots(
        out_dir / "diversity",
        ["alpha_shannon", "pca_biplot", "tsne_plot"],
        ["png", "pdf"],
    )
    _assert_non_empty_plots(
        out_dir / "statistics",
        ["volcano_plot", "heatmap_significant"],
        ["png", "pdf"],
    )

    # Machine Learning (Regression: RF + LassoCV)
    ml_dir = out_dir / "machine_learning"
    rf_file = ml_dir / "random_forest_importance.tsv"
    lasso_file = ml_dir / "lasso_coefficients.tsv"
    assert rf_file.exists() and pl.read_csv(rf_file, separator="\t").height > 0
    assert lasso_file.exists() and pl.read_csv(lasso_file, separator="\t").height > 0
    _assert_non_empty_plots(
        ml_dir,
        ["rf_importance", "heatmap_ml_top20", "lasso_importance"],
        ["png", "pdf"],
    )


def test_run_stage2_group_col_neq_target_col_and_supervised_screen(tmp_path):
    """
    Verifies that when --group-col != --target-col, ML does NOT filter features
    using differential abundance results from group_col, and supports --ml-screen supervised.
    """
    table_path, meta_path = _build_synthetic_stage2_inputs(tmp_path)
    out_dir = tmp_path / "stage2_supervised"

    args = argparse.Namespace(
        input_table=str(table_path),
        metadata=str(meta_path),
        output_dir=str(out_dir),
        group_col="env_feature",
        target_col="ph",
        orientation="D_N",
        feature_col_name="Lv3",
        input_format="long",
        metadata_id_col="CustomSampleID",
        run_stats=True,
        run_ml=True,
        ml_type="regression",
        ml_screen="supervised",
        ml_min_prevalence=0.1,
        ml_min_variance=0.0,
        ml_max_features=8,
        boruta_max_iter=20,
        n_jobs=1,
        tsne_perplexity=3.0,
        plot_formats=["png"],
        verbose=False,
    )

    run_stage2_pipeline(args)

    ml_dir = out_dir / "machine_learning"
    rf_file = ml_dir / "random_forest_importance.tsv"
    cv_file = ml_dir / "supervised_cv_summary.json"
    assert rf_file.exists()
    assert cv_file.exists()

    df_rf = pl.read_csv(rf_file, separator="\t")
    # All 10 features appear in importance table (not truncated by group_col q < 0.05)
    assert df_rf.height == 10
    assert "FamC|PGPT_N" in df_rf["Feature"].to_list()
    # Offline HTML report is enabled by default
    assert (out_dir / "stage2_report.html").exists()


def test_run_stage2_exports_and_no_report_flag(tmp_path):
    """Verify --no-report suppresses HTML report while --export-mqc and --export-r write outputs."""
    table_path, meta_path = _build_synthetic_stage2_inputs(tmp_path)
    out_dir = tmp_path / "stage2_exports"

    args = argparse.Namespace(
        input_table=str(table_path),
        metadata=str(meta_path),
        output_dir=str(out_dir),
        group_col="env_feature",
        target_col=None,
        orientation="D_N",
        feature_col_name="Lv3",
        input_format="long",
        metadata_id_col="CustomSampleID",
        run_stats=True,
        run_ml=False,
        ml_type="classification",
        generate_report=False,
        export_mqc=True,
        export_r=True,
        tsne_perplexity=3.0,
        plot_formats=["png"],
        verbose=False,
    )

    run_stage2_pipeline(args)

    assert not (out_dir / "stage2_report.html").exists()
    assert (out_dir / "multiqc" / "pgptracker_alpha_diversity_mqc.tsv").exists()
    assert (out_dir / "multiqc" / "pgptracker_diff_abundance_mqc.tsv").exists()
    r_dir = out_dir / "exports" / "r_phyloseq"
    for fname in (
        "otu_table.tsv",
        "clr_table.tsv",
        "tax_table.tsv",
        "sample_data.tsv",
        "load_pgptracker_phyloseq.R",
    ):
        assert (r_dir / fname).exists()


def test_ml_feature_caps_lasso_vs_boruta_and_metadata(tmp_path, mocker, monkeypatch):
    """
    Verifies:
    - LassoCV receives ALL prevalence/variance-filtered features by default (not capped
      by ml_max_features), and honors an explicit lasso_max_features cap consistently across
      unsupervised and supervised modes.
    - Boruta receives the ml_max_features-capped feature set consistently in both
      unsupervised and supervised modes with max_depth=5.
    - machine_learning/ml_run_metadata.json records max_depth=5 and screening metadata.
    """
    import json
    from pgptracker.stage2_analysis import clustering_ML, pipeline_st2

    # Keep real sklearn RF / nested-CV / Boruta execution fast in CI
    orig_rfc = clustering_ML.RandomForestClassifier
    orig_rfr = clustering_ML.RandomForestRegressor
    monkeypatch.setattr(
        clustering_ML,
        "RandomForestClassifier",
        lambda *a, **kw: orig_rfc(*a, **{**kw, "n_estimators": 20}),
    )
    monkeypatch.setattr(
        clustering_ML,
        "RandomForestRegressor",
        lambda *a, **kw: orig_rfr(*a, **{**kw, "n_estimators": 20}),
    )

    table_path, meta_path = _build_synthetic_stage2_inputs(tmp_path)

    # 1. Regression (unsupervised): ml_max_features=4 caps RF, but NOT LassoCV by default
    lasso_spy = mocker.spy(pipeline_st2, "run_lasso_cv")
    rf_spy = mocker.spy(pipeline_st2, "run_random_forest")

    out_reg_default = tmp_path / "reg_unsupervised_default"
    run_stage2_pipeline(
        argparse.Namespace(
            input_table=str(table_path),
            metadata=str(meta_path),
            output_dir=str(out_reg_default),
            group_col="env_feature",
            target_col="ph",
            orientation="D_N",
            feature_col_name="Lv3",
            input_format="long",
            metadata_id_col="CustomSampleID",
            run_stats=False,
            run_ml=True,
            ml_type="regression",
            ml_screen="unsupervised",
            ml_min_prevalence=0.1,
            ml_min_variance=0.0,
            ml_max_features=4,
            lasso_max_features=None,
            boruta_max_iter=10,
            n_jobs=1,
            generate_report=False,
            tsne_perplexity=3.0,
            plot_formats=["png"],
            verbose=False,
        )
    )
    # RF got capped to 4 features; LassoCV got all 10 prevalence/variance-filtered features
    rf_input_df = rf_spy.call_args.args[0]
    lasso_input_df = lasso_spy.call_args.args[0]
    assert len(rf_input_df.columns) - 1 == 4
    assert len(lasso_input_df.columns) - 1 == 10

    meta_reg = json.loads((out_reg_default / "machine_learning" / "ml_run_metadata.json").read_text())
    assert meta_reg["ml_max_features"] == 4
    assert meta_reg["lasso_max_features"] is None
    assert meta_reg["n_rf_input_features"] == 4
    assert meta_reg["n_lasso_input_features"] == 10
    assert meta_reg["boruta_max_depth"] == 5

    # 2. Regression (supervised) with explicit lasso_max_features=6
    lasso_spy.reset_mock()
    out_reg_capped = tmp_path / "reg_supervised_capped"
    run_stage2_pipeline(
        argparse.Namespace(
            input_table=str(table_path),
            metadata=str(meta_path),
            output_dir=str(out_reg_capped),
            group_col="env_feature",
            target_col="ph",
            orientation="D_N",
            feature_col_name="Lv3",
            input_format="long",
            metadata_id_col="CustomSampleID",
            run_stats=False,
            run_ml=True,
            ml_type="regression",
            ml_screen="supervised",
            ml_min_prevalence=0.1,
            ml_min_variance=0.0,
            ml_max_features=4,
            lasso_max_features=6,
            boruta_max_iter=10,
            n_jobs=1,
            generate_report=False,
            tsne_perplexity=3.0,
            plot_formats=["png"],
            verbose=False,
        )
    )
    assert len(lasso_spy.call_args.args[0].columns) - 1 == 6
    meta_reg_sup = json.loads((out_reg_capped / "machine_learning" / "ml_run_metadata.json").read_text())
    assert meta_reg_sup["ml_screen"] == "supervised"
    assert meta_reg_sup["n_rf_input_features"] == 10
    assert meta_reg_sup["n_lasso_input_features"] == 6

    # 3. Classification (supervised): Boruta is ALSO capped by ml_max_features=4 (consistent with unsupervised)
    boruta_spy = mocker.spy(pipeline_st2, "run_boruta")
    out_cls_sup = tmp_path / "cls_supervised"
    run_stage2_pipeline(
        argparse.Namespace(
            input_table=str(table_path),
            metadata=str(meta_path),
            output_dir=str(out_cls_sup),
            group_col="env_feature",
            target_col="env_feature",
            orientation="D_N",
            feature_col_name="Lv3",
            input_format="long",
            metadata_id_col="CustomSampleID",
            run_stats=False,
            run_ml=True,
            ml_type="classification",
            ml_screen="supervised",
            ml_min_prevalence=0.1,
            ml_min_variance=0.0,
            ml_max_features=4,
            boruta_max_iter=10,
            n_jobs=1,
            generate_report=False,
            tsne_perplexity=3.0,
            plot_formats=["png"],
            verbose=False,
        )
    )
    assert len(boruta_spy.call_args.args[0].columns) - 1 == 4
    assert boruta_spy.call_args.kwargs["max_depth"] == 5
    meta_cls = json.loads((out_cls_sup / "machine_learning" / "ml_run_metadata.json").read_text())
    assert meta_cls["n_boruta_input_features"] == 4
    assert meta_cls["boruta_max_depth"] == 5
    assert meta_cls["boruta_max_iter"] == 10


def test_stage2_v16_upgrades_heatmap_title_permanova_effect_size_cv_rclr_and_depth(tmp_path, mocker, monkeypatch):
    """
    Verifies all v1.6 Stage 2 fixes & upgrades end-to-end:
    - heatmap_significant relabeled clearly when 0 features pass FDR q < 0.05
    - permanova_results.txt includes r_squared and no np.float64(...)
    - differential_abundance_results.tsv includes epsilon_sq (k>=3) and cliffs_delta (k==2)
    - cv_metrics.json written and summarized in ml_run_metadata.json
    - --boruta-max-depth and --clr-method rclr wired from CLI through pipeline_st2
    """
    import json
    import pytest
    from pgptracker.cli.cli import create_parser
    from pgptracker.stage2_analysis import clustering_ML, pipeline_st2

    orig_rfc = clustering_ML.RandomForestClassifier
    monkeypatch.setattr(
        clustering_ML,
        "RandomForestClassifier",
        lambda *a, **kw: orig_rfc(*a, **{**kw, "n_estimators": 20}),
    )

    # Pure noise 2-group wide D_N table (0 features pass FDR q < 0.05) + zeros for rCLR
    samples = [f"S{i:02d}" for i in range(1, 9)]
    df_noise = pl.DataFrame({
        "Lv3": ["PGPT_1", "PGPT_2", "PGPT_3", "PGPT_4"],
        "S01": [10.0, 20.0, 0.0, 5.0],
        "S02": [11.0, 19.0, 0.0, 6.0],
        "S03": [10.5, 20.5, 1.0, 5.5],
        "S04": [9.5, 21.0, 0.0, 4.5],
        "S05": [10.2, 20.2, 0.0, 5.2],
        "S06": [10.8, 19.8, 1.0, 5.8],
        "S07": [9.8, 20.4, 0.0, 4.8],
        "S08": [10.1, 20.1, 0.0, 5.1],
    })
    table_p = tmp_path / "noise_wide.tsv"
    df_noise.write_csv(table_p, separator="\t")

    meta_p = tmp_path / "meta_2grp.tsv"
    pl.DataFrame({
        "#SampleID": samples,
        "Treatment": ["Ctrl", "Ctrl", "Ctrl", "Ctrl", "Trt", "Trt", "Trt", "Trt"],
    }).write_csv(meta_p, separator="\t")

    parser = create_parser()
    # Invalid --boruta-max-depth <= 0 rejected by parser
    with pytest.raises(SystemExit):
        parser.parse_args([
            "analysis", "-i", str(table_p), "-m", str(meta_p),
            "--group-col", "Treatment", "--boruta-max-depth", "0",
        ])

    out_dir = tmp_path / "out_v16"
    args = parser.parse_args([
        "analysis",
        "-i", str(table_p),
        "-m", str(meta_p),
        "-o", str(out_dir),
        "--group-col", "Treatment",
        "--clr-method", "rclr",
        "--boruta-max-depth", "3",
        "--boruta-max-iter", "10",
        "--n-jobs", "1",
        "--tsne-perplexity", "2.0",
        "--plot-formats", "png",
        "--export-mqc",
    ])
    args.target_col = args.group_col

    heatmap_spy = mocker.spy(pipeline_st2, "plot_heatmap")
    run_stage2_pipeline(args)

    # 1. heatmap_significant title must NOT say "Significant" when 0 pass FDR q < 0.05
    stats_hm_calls = [
        c for c in heatmap_spy.call_args_list
        if c.kwargs.get("base_name") == "heatmap_significant"
    ]
    assert len(stats_hm_calls) == 1
    hm_title = stats_hm_calls[0].kwargs.get("title", "")
    assert "0 passed FDR q < 0.05" in hm_title
    assert "Significant" not in hm_title

    # 2. permanova_results.txt has r_squared and no np.float64
    perm_txt = (out_dir / "diversity" / "permanova_results.txt").read_text(encoding="utf-8")
    assert "np.float" not in perm_txt
    assert "'r_squared':" in perm_txt

    # 3. 2-group Mann-Whitney U table includes cliffs_delta
    df_stats = pl.read_csv(out_dir / "statistics" / "differential_abundance_results.tsv", separator="\t")
    assert "cliffs_delta" in df_stats.columns
    assert "q_value" in df_stats.columns

    # 4. rCLR preserved exact zeros in normalized table
    df_clr = pl.read_csv(out_dir / "normalization" / "clr_wide_N_D_data.tsv", separator="\t")
    assert df_clr.filter(pl.col("Sample") == "S01")["PGPT_3"].item() == pytest.approx(0.0)

    # 5. cv_metrics.json & ml_run_metadata.json record CV metrics, boruta_max_depth=3, clr_method=rclr
    cv_data = json.loads((out_dir / "machine_learning" / "cv_metrics.json").read_text(encoding="utf-8"))
    assert cv_data["status"] == "ok"
    assert "balanced_accuracy" in cv_data["metrics"]
    assert "f1_macro" in cv_data["metrics"]

    ml_meta = json.loads((out_dir / "machine_learning" / "ml_run_metadata.json").read_text(encoding="utf-8"))
    assert ml_meta["boruta_max_depth"] == 3
    assert ml_meta["clr_method"] == "rclr"
    assert ml_meta["cv_metrics_summary"]["status"] == "ok"

    # 6. HTML report and MultiQC export remain intact and backward-compatible
    assert (out_dir / "stage2_report.html").exists()
    assert (out_dir / "multiqc" / "pgptracker_diff_abundance_mqc.tsv").exists()


def test_stage2_min_group_size_2_drops_singletons_upfront(tmp_path, capsys, monkeypatch):
    """--min-group-size 2 drops singleton classes before PERMANOVA/KW/RF/Boruta and logs them."""
    import json
    from pgptracker.cli.cli import create_parser
    from pgptracker.stage2_analysis import clustering_ML

    orig_rfc = clustering_ML.RandomForestClassifier
    monkeypatch.setattr(
        clustering_ML,
        "RandomForestClassifier",
        lambda *a, **kw: orig_rfc(*a, **{**kw, "n_estimators": 20}),
    )

    samples = [f"S{i:02d}" for i in range(1, 10)]
    pl.DataFrame({
        "Lv3": ["PGPT_1", "PGPT_2", "PGPT_3", "PGPT_4"],
        "S01": [10.0, 20.0, 5.0, 2.0],
        "S02": [11.0, 19.0, 6.0, 3.0],
        "S03": [12.0, 18.0, 5.5, 2.5],
        "S04": [9.5, 21.0, 4.5, 1.5],
        "S05": [2.0, 5.0, 20.0, 15.0],
        "S06": [3.0, 6.0, 19.0, 14.0],
        "S07": [2.5, 5.5, 21.0, 16.0],
        "S08": [1.5, 4.5, 18.0, 15.5],
        "S09": [50.0, 1.0, 1.0, 1.0],
    }).write_csv(tmp_path / "tbl.tsv", separator="\t")

    pl.DataFrame({
        "#SampleID": samples,
        "Group": ["A", "A", "A", "A", "B", "B", "B", "B", "SingletonC"],
    }).write_csv(tmp_path / "meta.tsv", separator="\t")

    parser = create_parser()
    out_dir = tmp_path / "out_min_grp"
    args = parser.parse_args([
        "analysis",
        "-i", str(tmp_path / "tbl.tsv"),
        "-m", str(tmp_path / "meta.tsv"),
        "-o", str(out_dir),
        "--group-col", "Group",
        "--min-group-size", "2",
        "--seed", "123",
        "--boruta-max-iter", "10",
        "--n-jobs", "1",
        "--tsne-perplexity", "2.0",
        "--plot-formats", "png",
        "--no-report",
        "-v",
    ])
    args.target_col = args.group_col

    run_stage2_pipeline(args)

    captured = capsys.readouterr()
    assert "SingletonC" in captured.err
    assert "Dropping group(s)" in captured.err

    # Dropped singleton sample must be absent from PCA scores and PERMANOVA records seed=123
    df_pca = pl.read_csv(out_dir / "diversity" / "pca_scores.tsv", separator="\t")
    assert "S09" not in df_pca["Sample"].to_list()
    assert df_pca.height == 8

    perm_txt = (out_dir / "diversity" / "permanova_results.txt").read_text(encoding="utf-8")
    assert "'seed': 123" in perm_txt

    ml_meta = json.loads((out_dir / "machine_learning" / "ml_run_metadata.json").read_text(encoding="utf-8"))
    assert ml_meta["min_group_size"] == 2
    assert ml_meta["dropped_groups_prefilter"] == {"SingletonC": 1}
    assert ml_meta["singleton_classes_detected"] == {}


def test_stage2_pipeline_sparse_wide_over_100_rows_and_leading_zeros(tmp_path):
    """Regression test for BUG-ST2-005: sparse wide N x D table with >100 zero rows + float + leading-zero Sample IDs."""
    from pgptracker.cli.cli import create_parser

    n_rows = 106
    sample_ids = [f"{i:03d}" for i in range(1, n_rows + 1)]
    rng = np.random.default_rng(7)

    tbl_lines = ["Sample\tF_sparse\tF_a\tF_b\tF_c"]
    meta_lines = ["#SampleID\tTreatment\tpH"]
    for i, sid in enumerate(sample_ids):
        sparse_val = "33.76" if i == n_rows - 1 else "0"
        grp = "G1" if i % 2 == 0 else "G2"
        fa = 10.0 + (20.0 if grp == "G1" else 1.0) + float(rng.normal(0.0, 0.5))
        fb = 10.0 + (1.0 if grp == "G1" else 20.0) + float(rng.normal(0.0, 0.5))
        fc = 5.0 + float(rng.uniform(0.0, 2.0))
        tbl_lines.append(f"{sid}\t{sparse_val}\t{fa:.3f}\t{fb:.3f}\t{fc:.3f}")
        meta_lines.append(f"{sid}\t{grp}\t{5.5 + 0.01 * i:.2f}")

    table_path = tmp_path / "sparse_wide_nd.tsv"
    meta_path = tmp_path / "meta.tsv"
    out_dir = tmp_path / "out_sparse_st2"
    table_path.write_text("\n".join(tbl_lines) + "\n", encoding="utf-8")
    meta_path.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    parser = create_parser()
    args = parser.parse_args([
        "analysis",
        "-i", str(table_path),
        "-m", str(meta_path),
        "-o", str(out_dir),
        "--input-format", "wide",
        "--orientation", "N_D",
        "--feature-col-name", "Sample",
        "--group-col", "Treatment",
        "--metadata-id-col", "#SampleID",
        "--seed", "42",
        "--no-plots",
    ])
    run_stage2_pipeline(args)

    df_alpha = pl.read_csv(
        out_dir / "diversity" / "alpha_diversity.tsv",
        separator="\t",
        schema_overrides={"Sample": pl.String},
    )
    assert df_alpha["Sample"].n_unique() == n_rows
    assert "001" in df_alpha["Sample"].to_list()
    assert "106" in df_alpha["Sample"].to_list()
    assert (out_dir / "stage2_report.html").exists()


