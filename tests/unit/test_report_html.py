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
