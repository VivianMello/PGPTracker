"""Unit tests for Stage 2 offline HTML report and MultiQC exporter."""

import base64
from pathlib import Path

import polars as pl

from pgptracker.stage2_analysis.report_html import (
    export_multiqc_tables,
    generate_stage2_html_report,
)


def _write_dummy_png(path: Path) -> None:
    # Minimal valid 1x1 transparent PNG
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def _populate_mock_stage2_dir(out_dir: Path) -> None:
    (out_dir / "normalization").mkdir(parents=True, exist_ok=True)
    (out_dir / "diversity").mkdir(parents=True, exist_ok=True)
    (out_dir / "statistics").mkdir(parents=True, exist_ok=True)
    (out_dir / "machine_learning").mkdir(parents=True, exist_ok=True)

    pl.DataFrame({"Sample": ["S1", "S2"], "F1": [-0.5, 0.5], "F2": [0.5, -0.5]}).write_csv(
        out_dir / "normalization" / "clr_wide_N_D_data.tsv", separator="\t"
    )
    pl.DataFrame(
        {"Sample": ["S1", "S2"], "observed_features": [2, 2], "shannon": [0.69, 0.68]}
    ).write_csv(out_dir / "diversity" / "alpha_diversity.tsv", separator="\t")
    (out_dir / "diversity" / "permanova_results.txt").write_text(
        "test statistic 3.45\np-value 0.012\n", encoding="utf-8"
    )
    pl.DataFrame(
        {"Feature": ["F1", "F2"], "p_value": [0.001, 0.45], "q_value": [0.002, 0.45]}
    ).write_csv(out_dir / "statistics" / "differential_abundance_results.tsv", separator="\t")
    pl.DataFrame({"Feature": ["F1", "F2"], "Importance": [0.75, 0.25]}).write_csv(
        out_dir / "machine_learning" / "random_forest_importance.tsv", separator="\t"
    )
    pl.DataFrame({"Feature": ["F1", "F2"], "Decision": ["Confirmed", "Rejected"]}).write_csv(
        out_dir / "machine_learning" / "boruta_selection.tsv", separator="\t"
    )

    _write_dummy_png(out_dir / "diversity" / "pca_biplot.png")
    _write_dummy_png(out_dir / "statistics" / "volcano_plot.png")
    _write_dummy_png(out_dir / "machine_learning" / "rf_importance.png")


def test_generate_stage2_html_report_offline_and_profiling(tmp_path):
    _populate_mock_stage2_dir(tmp_path)
    profiling_summary = {
        "total_functions": 4,
        "total_duration": 12.34,
        "max_peak_mb": 256.5,
        "host_cpu_cores": 8,
        "host_ram_gb": 32.0,
        "recommended_ram_gb": 4,
        "pretty_text": "SUMMARY / HARDWARE FOOTPRINT:\n  Peak: 256.50 MB",
    }

    report_path = generate_stage2_html_report(
        tmp_path,
        group_col="Treatment",
        target_col="Treatment",
        ml_type="classification",
        profiling_summary=profiling_summary,
    )

    assert report_path == tmp_path / "stage2_report.html"
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")

    # Offline self-contained check (no external CDN scripts/styles)
    assert "http://" not in content and "https://" not in content
    assert "data:image/png;base64," in content
    # KPIs and sections
    assert "Treatment" in content
    assert "PERMANOVA" in content
    assert "test statistic 3.45" in content
    assert "Random Forest Top Features" in content
    assert "Boruta Feature Selection" in content
    assert "Resource &amp; Memory Profiling (psutil)" in content
    assert "256.5 MB" in content


def test_export_multiqc_tables(tmp_path):
    _populate_mock_stage2_dir(tmp_path)
    profiling_summary = {
        "total_functions": 2,
        "total_duration": 5.5,
        "max_peak_mb": 128.0,
    }

    files = export_multiqc_tables(tmp_path, profiling_summary=profiling_summary)
    names = {p.name for p in files}
    assert names == {
        "pgptracker_alpha_diversity_mqc.tsv",
        "pgptracker_diff_abundance_mqc.tsv",
        "pgptracker_rf_importance_mqc.tsv",
        "pgptracker_profiling_mqc.tsv",
    }

    for p in files:
        txt = p.read_text(encoding="utf-8")
        assert "# id:" in txt
        assert "# section_name:" in txt
        assert "# format: 'tsv'" in txt
        assert "# plot_type: 'table'" in txt


def test_report_html_mid_run_profiling_duration_no_double_counting(tmp_path):
    """
    Calling report generation / MultiQC export inside an active outer @profile_memory
    scope (before run_stage2_pipeline exits) must NOT double-count nested child durations.
    """
    import time
    import pytest
    from pgptracker.utils.profiling_tools.profile_config import ProfilerConfig, set_config
    from pgptracker.utils.profiling_tools.profiler import MemoryProfiler, profile_memory
    from pgptracker.stage2_analysis.report_html import _collect_profiling_info

    _populate_mock_stage2_dir(tmp_path)

    MemoryProfiler.disable()
    MemoryProfiler.clear_profiles()
    set_config(ProfilerConfig(enabled=True))
    MemoryProfiler.enable(sample_interval_s=0.02)

    @profile_memory
    def nested_substep():
        time.sleep(0.06)

    @profile_memory
    def step_with_child():
        nested_substep()

    @profile_memory
    def step_leaf():
        time.sleep(0.05)

    captured = {}

    @profile_memory
    def outer_pipeline():
        step_with_child()
        step_leaf()
        # Called BEFORE outer_pipeline exits (depth=0 not yet recorded)
        captured["info"] = _collect_profiling_info()
        captured["report"] = generate_stage2_html_report(tmp_path, group_col="Treatment")

    try:
        outer_pipeline()
        profiles = MemoryProfiler.get_profiles()
        step1_dur = next(p.duration_seconds for p in profiles if p.function_name == "step_with_child")
        sub_dur = next(p.duration_seconds for p in profiles if p.function_name == "nested_substep")
        step2_dur = next(p.duration_seconds for p in profiles if p.function_name == "step_leaf")

        expected_no_double = round(step1_dur + step2_dur, 2)
        double_counted = round(step1_dur + sub_dur + step2_dur, 2)

        assert captured["info"] is not None
        assert captured["info"]["total_duration"] == pytest.approx(expected_no_double, abs=0.02)
        assert captured["info"]["total_duration"] < double_counted - 0.02
        assert captured["report"].exists()
    finally:
        MemoryProfiler.disable()
        MemoryProfiler.clear_profiles()
        set_config(ProfilerConfig())


def test_report_html_q_value_nulls_last_alpha_stems_and_int_cpu_cores(tmp_path):
    """
    Verifies:
    - q_value sorting places null/NaN rows last in both HTML report and MultiQC table.
    - Alpha plots (alpha_observed_features, alpha_shannon, alpha_pielou_e, alpha_simpson)
      follow preferred stem order ahead of pca_biplot.
    - host_cpu_cores is formatted as an integer (e.g. '8', not '8.0') in MultiQC profiling output.
    """
    _populate_mock_stage2_dir(tmp_path)

    # Overwrite differential abundance with null and NaN q_values first
    pl.DataFrame(
        {
            "Feature": ["F_null", "F_nan", "F_high", "F_sig"],
            "p_value": [None, float("nan"), 0.4, 0.001],
            "q_value": [None, float("nan"), 0.5, 0.004],
        }
    ).write_csv(tmp_path / "statistics" / "differential_abundance_results.tsv", separator="\t")

    # Add alpha diversity plots matching visualizations.py filenames
    for stem in ("alpha_simpson", "alpha_pielou_e", "alpha_shannon", "alpha_observed_features"):
        _write_dummy_png(tmp_path / "diversity" / f"{stem}.png")

    prof = {
        "total_functions": 3,
        "total_duration": 4.25,
        "max_peak_mb": 120.5,
        "host_cpu_cores": 8,
        "host_ram_gb": 16.0,
        "recommended_ram_gb": 4,
    }

    report_path = generate_stage2_html_report(tmp_path, group_col="Treatment", profiling_summary=prof)
    html_text = report_path.read_text(encoding="utf-8")

    # F_sig must appear before F_high, F_nan, and F_null in the statistics table
    stats_section = html_text.split("id=\"statistics\"")[1].split("</section>")[0]
    assert stats_section.index("F_sig") < stats_section.index("F_high")
    assert stats_section.index("F_high") < stats_section.index("F_null")

    # Alpha plots must appear in preferred order ahead of pca_biplot
    div_section = html_text.split("id=\"diversity\"")[1].split("</section>")[0]
    order = [
        div_section.index("alpha_observed_features.png"),
        div_section.index("alpha_shannon.png"),
        div_section.index("alpha_pielou_e.png"),
        div_section.index("alpha_simpson.png"),
        div_section.index("pca_biplot.png"),
    ]
    assert order == sorted(order)

    # MultiQC tables: q_value nulls last AND host_cpu_cores formatted as int
    files = export_multiqc_tables(tmp_path, profiling_summary=prof)
    diff_mqc = next(p for p in files if p.name == "pgptracker_diff_abundance_mqc.tsv")
    diff_lines = [l for l in diff_mqc.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    assert diff_lines[1].startswith("F_sig\t")

    prof_mqc = next(p for p in files if p.name == "pgptracker_profiling_mqc.tsv")
    prof_lines = prof_mqc.read_text(encoding="utf-8").splitlines()
    assert "host_cpu_cores\t8" in prof_lines
    assert "host_cpu_cores\t8.0" not in prof_lines
    assert "total_functions\t3" in prof_lines


def test_safe_read_tsv_and_report_html_sparse_clr_over_100_rows(tmp_path):
    """Regression test for BUG-ST2-007: sparse CLR table (>100 zeros + float) and leading-zero IDs."""
    from pgptracker.stage2_analysis.report_html import _safe_read_tsv

    _populate_mock_stage2_dir(tmp_path)
    n_rows = 106
    lines = ["Sample\tF_sparse\tF_other"]
    for i in range(1, n_rows + 1):
        val = "19.9" if i == n_rows else "0"
        lines.append(f"{i:03d}\t{val}\t{i}")
    clr_path = tmp_path / "normalization" / "clr_wide_N_D_data.tsv"
    clr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    df = _safe_read_tsv(clr_path, "CLR table")
    assert df is not None
    assert df.height == n_rows
    assert df["Sample"][0] == "001"
    assert df["F_sparse"].dtype == pl.Float64
    assert df["F_sparse"][-1] == 19.9

    report_path = generate_stage2_html_report(tmp_path, group_col="Treatment")
    html_text = report_path.read_text(encoding="utf-8")
    assert "106" in html_text
