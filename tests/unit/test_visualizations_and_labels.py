"""Unit tests for plot_labels, upgraded visualizations (300 DPI, zero vert warnings), and make_figures.py."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl
import pytest
from PIL import Image

from pgptracker.stage2_analysis.plot_labels import (
    deduplicate_labels,
    format_feature_label,
    format_metric_label,
    format_pgpt_name,
    format_taxon_name,
    split_stratified_feature,
)
from pgptracker.stage2_analysis.visualizations import (
    plot_alpha_diversity,
    plot_boruta_selection,
    plot_feature_importance,
    plot_heatmap,
    plot_ordination,
    plot_taxonomic_contribution,
    plot_volcano,
)


def _assert_valid_png(path: Path, min_width: int = 800, min_height: int = 500) -> tuple[int, int]:
    assert path.exists(), f"Missing PNG: {path}"
    assert path.stat().st_size > 5_000, f"PNG suspiciously small ({path.stat().st_size} B): {path}"
    with Image.open(path) as img:
        w, h = img.size
        assert w >= min_width and h >= min_height, f"PNG dimensions too small: {w}x{h}"
        arr = np.asarray(img.convert("RGB"))
        # Verify figure is not completely blank white
        non_white_frac = float(np.mean(np.any(arr < 245, axis=-1)))
        assert non_white_frac > 0.01, f"PNG appears blank ({non_white_frac:.4f} non-white): {path}"
    return w, h


def test_plot_labels_plabase_and_stratified():
    assert format_pgpt_name("COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE") == "Colonization: Plant Substrate Usage"
    assert format_pgpt_name("CARBON_DIOXID_FIXATION") == "Carbon Dioxide Fixation"
    assert format_pgpt_name("CE-EXOPOLYSACCHARIDE_PRODUCTION_EPS") == "CE: Exopolysaccharide (EPS)"
    assert format_pgpt_name("SULFUR_ASSIMILATION|MINERALIZATION") == "Sulfur Assimilation & Mineralization"

    # Unstratified PLaBAse key with inner '|' must NOT be split as Taxon|PGPT
    taxon, pgpt = split_stratified_feature("INDUCTION_OF_SYSTEMIC_RESISTANCE|ISR")
    assert taxon is None
    assert pgpt == "INDUCTION_OF_SYSTEMIC_RESISTANCE|ISR"

    # Stratified Family|Lv3 pair splits cleanly
    taxon, pgpt = split_stratified_feature("f__Pseudomonadaceae|NITROGEN_ACQUISITION")
    assert taxon == "f__Pseudomonadaceae"
    assert pgpt == "NITROGEN_ACQUISITION"
    assert format_taxon_name("f__Pseudomonadaceae") == "Pseudomonadaceae"
    assert format_taxon_name("Unclassified_Family") == "Unclassified (Family)"
    assert format_feature_label("f__Pseudomonadaceae|NITROGEN_ACQUISITION") == "Pseudomonadaceae: Nitrogen Acquisition"

    # Metric labels and deduplication
    assert format_metric_label("shannon") == "Shannon Diversity (H')"
    assert format_metric_label("observed_features") == "Observed Features"
    assert deduplicate_labels(["A", "B", "A", "A"]) == ["A", "B", "A (2)", "A (3)"]


def test_plot_alpha_diversity_no_vert_deprecation_warning(tmp_path):
    """plot_alpha_diversity must emit zero MatplotlibDeprecationWarning ('vert') on Matplotlib 3.11+."""
    rng = np.random.default_rng(7)
    samples = [f"S{i:02d}" for i in range(1, 13)]
    groups = ["Rhizosphere"] * 4 + ["BulkSoil"] * 4 + ["Compost"] * 4

    rows = []
    for s, g in zip(samples, groups):
        base = 3.2 if g == "Rhizosphere" else (2.4 if g == "BulkSoil" else 1.8)
        rows.append({"Sample": s, "Metric": "shannon", "Value": float(base + rng.normal(0, 0.15))})
        rows.append({"Sample": s, "Metric": "observed_features", "Value": float(base * 10 + rng.normal(0, 1.0))})

    df_alpha = pl.DataFrame(rows)
    df_meta = pl.DataFrame({"Sample": samples, "Group": groups})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot_alpha_diversity(df_alpha, df_meta, "Sample", "Group", tmp_path, formats=["png"])

    vert_warnings = [
        w for w in caught
        if issubclass(w.category, matplotlib.MatplotlibDeprecationWarning)
        and "vert" in str(w.message).lower()
    ]
    assert vert_warnings == [], f"Unexpected vert deprecation warnings: {[str(w.message) for w in vert_warnings]}"

    _assert_valid_png(tmp_path / "alpha_shannon.png")
    _assert_valid_png(tmp_path / "alpha_observed_features.png")


def test_plot_ordination_with_ellipses_variance_and_permanova(tmp_path):
    rng = np.random.default_rng(42)
    samples = [f"S{i:02d}" for i in range(1, 16)]
    groups = ["G1"] * 5 + ["G2"] * 5 + ["G3"] * 5
    pc1 = np.concatenate([rng.normal(-2.0, 0.4, 5), rng.normal(0.0, 0.4, 5), rng.normal(2.2, 0.4, 5)])
    pc2 = np.concatenate([rng.normal(1.0, 0.3, 5), rng.normal(-1.2, 0.3, 5), rng.normal(0.8, 0.3, 5)])

    df_scores = pl.DataFrame({"Sample": samples, "PC1": pc1, "PC2": pc2})
    df_meta = pl.DataFrame({"Sample": samples, "Group": groups})
    df_loadings = pl.DataFrame({
        "Feature": [
            "COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE",
            "CE-QUORUM_SENSING_RESPONSE_BIOFILM_FORMATION",
            "NITROGEN_ACQUISITION",
            "PHOSPHATE_SOLUBILIZATION",
        ],
        "PC1": [0.6, -0.5, 0.4, -0.3],
        "PC2": [0.3, 0.4, -0.5, -0.2],
    })
    perm = {"test_statistic": 18.42, "r_squared": 0.715, "p_value": 0.001}

    plot_ordination(
        df_scores,
        df_meta,
        "Sample",
        "Group",
        df_loadings=df_loadings,
        title="PCA Biplot (Aitchison)",
        output_dir=tmp_path,
        base_name="pca_biplot",
        formats=["png"],
        variance_explained=[0.423, 0.217],
        permanova_res=perm,
    )
    _assert_valid_png(tmp_path / "pca_biplot.png")


def test_plot_volcano_cliffs_delta_and_epsilon_sq_and_zero_fdr(tmp_path):
    # 2-group Cliff's delta (signed)
    df_mwu = pl.DataFrame({
        "Feature": [
            "NITROGEN_ACQUISITION",
            "PHOSPHATE_SOLUBILIZATION",
            "IRON_ACQUISITION",
            "ROOT_COLONIZATION",
        ],
        "test_statistic": [16.0, 2.0, 9.0, 8.0],
        "cliffs_delta": [0.85, -0.78, 0.12, -0.05],
        "p_value": [0.0005, 0.0012, 0.42, 0.75],
        "q_value": [0.002, 0.0024, 0.56, 0.75],
    })
    plot_volcano(df_mwu, p_val_col="q_value", output_dir=tmp_path, base_name="volcano_mwu", formats=["png"])
    _assert_valid_png(tmp_path / "volcano_mwu.png")

    # Multi-group epsilon_sq with 0 features passing FDR
    df_kw_zero = pl.DataFrame({
        "Feature": ["CARBON_DIOXID_FIXATION", "CE-BACTERIAL_FITNESS", "CE-SPORE_PRODUCTION"],
        "test_statistic": [3.2, 1.8, 0.4],
        "epsilon_sq": [0.11, 0.04, 0.0],
        "p_value": [0.12, 0.41, 0.82],
        "q_value": [0.36, 0.61, 0.82],
    })
    plot_volcano(df_kw_zero, p_val_col="q_value", output_dir=tmp_path, base_name="volcano_zero", formats=["png"])
    _assert_valid_png(tmp_path / "volcano_zero.png")


def test_plot_heatmap_boruta_and_taxonomic_contribution(tmp_path):
    rng = np.random.default_rng(11)
    samples = [f"S{i:02d}" for i in range(1, 9)]
    groups = ["Ctrl"] * 4 + ["Trt"] * 4
    df_meta = pl.DataFrame({"Sample": samples, "Group": groups})

    # Stratified raw + CLR tables
    cols_raw = {"Sample": samples}
    cols_clr = {"Sample": samples}
    families = ["Pseudomonadaceae", "Bacillaceae", "Rhizobiaceae", "Unclassified_Family"]
    pgpts = ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION", "COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE"]
    for fam in families:
        for p in pgpts:
            key = f"{fam}|{p}"
            vals = rng.uniform(5.0, 200.0, size=8)
            cols_raw[key] = vals
            cols_clr[key] = vals - np.mean(vals)

    df_raw = pl.DataFrame(cols_raw)
    df_clr = pl.DataFrame(cols_clr)

    # Heatmap with 0-FDR title
    plot_heatmap(
        df_clr,
        df_meta,
        "Sample",
        "Group",
        top_n_features=10,
        output_dir=tmp_path,
        base_name="heatmap_test",
        formats=["png"],
        title="Top {n} Features by Nominal p-value (0 passed FDR q < 0.05)",
    )
    _assert_valid_png(tmp_path / "heatmap_test.png")

    # Taxonomic contribution stacked barplot (stratified -> True, unstratified -> False)
    created = plot_taxonomic_contribution(
        df_raw,
        sample_col="Sample",
        top_n_pgpts=3,
        top_n_taxa=3,
        output_dir=tmp_path,
        base_name="taxonomic_contribution",
        formats=["png"],
    )
    assert created is True
    _assert_valid_png(tmp_path / "taxonomic_contribution.png")

    df_unstrat = pl.DataFrame({"Sample": samples, "NITROGEN_ACQUISITION": [10.0] * 8})
    assert plot_taxonomic_contribution(df_unstrat, output_dir=tmp_path, base_name="should_not_exist", formats=["png"]) is False
    assert not (tmp_path / "should_not_exist.png").exists()

    # RF + Boruta plots
    feat_keys = [c for c in df_clr.columns if c != "Sample"]
    df_rf = pl.DataFrame({"Feature": feat_keys, "Importance": np.linspace(0.25, 0.02, len(feat_keys))})
    df_boruta = pl.DataFrame({
        "Feature": feat_keys,
        "Decision": ["Confirmed"] * 3 + ["Tentative"] * 2 + ["Rejected"] * (len(feat_keys) - 5),
        "Rank": list(range(1, len(feat_keys) + 1)),
    })
    plot_feature_importance(df_rf, output_dir=tmp_path, base_name="rf_importance", formats=["png"], boruta_df=df_boruta)
    plot_boruta_selection(df_boruta, rf_df=df_rf, output_dir=tmp_path, base_name="boruta_importance", formats=["png"])
    _assert_valid_png(tmp_path / "rf_importance.png")
    _assert_valid_png(tmp_path / "boruta_importance.png")


def test_make_figures_cli_help_and_synthetic_manifest(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "paper" / "make_figures.py"
    assert script.exists()

    res_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=True)
    assert "--manifest-tsv" in res_help.stdout
    assert "--smoke-test" in res_help.stdout

    # Build minimal synthetic dataset directory for 2 datasets
    manifest_rows = []
    for ds_idx, ds_name in enumerate(["DS_A", "DS_B"]):
        s1 = tmp_path / ds_name / "stage1"
        s2 = tmp_path / ds_name / "stage2" / "statistics"
        s1.mkdir(parents=True, exist_ok=True)
        s2.mkdir(parents=True, exist_ok=True)

        (s1 / "bench_summary.json").write_text(
            json.dumps({
                "metrics": {
                    "n_input_asvs": 1000 + ds_idx * 500,
                    "n_bacteria_assigned": 950 + ds_idx * 450,
                    "n_archaea_assigned": 25 + ds_idx * 15,
                    "n_nsti_excluded": 10 + ds_idx * 5,
                    "wall_seconds_by_step": {
                        "hmmalign": 10.0,
                        "epa_ng": 40.0 + ds_idx * 15.0,
                        "gappa": 1.0,
                        "nsti": 1.5,
                        "hsp_pic": 20.0,
                    },
                    "peak_rss_mb": 4096.0 + ds_idx * 1024.0,
                },
                "timings_seconds": {"metagenome": 5.0, "merge": 2.0, "unstratify_pgpt": 1.0},
                "wall_seconds_total": 85.0 + ds_idx * 20.0,
                "peak_rss_mb": 4096.0 + ds_idx * 1024.0,
                "mass_conservation": {
                    "max_abs_error": 1e-9 * (ds_idx + 1),
                    "tolerance": 1e-6,
                    "unclassified_pct": 5.0 + ds_idx * 8.0,
                },
            }),
            encoding="utf-8",
        )
        pl.DataFrame({
            "sequence": ["A1", "A2", "A3", "A4"],
            "domain": ["bacteria", "bacteria", "archaea", "archaea"],
            "bac_nsti": [0.15, 0.42, None, None],
            "arc_nsti": [None, None, 0.22, 0.55],
        }).write_csv(s1 / "placement_summary.tsv", separator="\t")

        pl.DataFrame({
            "Feature": ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION", "IRON_ACQUISITION"],
            "epsilon_sq": [0.45, 0.25 + ds_idx * 0.1, 0.02],
            "p_value": [0.001, 0.01, 0.6],
            "q_value": [0.003, 0.015, 0.6],
        }).write_csv(s2 / "differential_abundance_results.tsv", separator="\t")

        manifest_rows.append({
            "dataset_id": ds_name,
            "label": f"{ds_name} Synthetic",
            "stage1_dir": str(s1),
            "stage2_dir": str(tmp_path / ds_name / "stage2"),
        })

    manifest_path = tmp_path / "datasets.tsv"
    pl.DataFrame(manifest_rows).write_csv(manifest_path, separator="\t")
    out_figs = tmp_path / "out_figs"

    res_run = subprocess.run(
        [sys.executable, str(script), "--manifest-tsv", str(manifest_path), "--out-dir", str(out_figs), "--formats", "png"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Generated 4 figure file(s)" in res_run.stdout
    for stem in (
        "fig1_scaling_runtime_rss",
        "fig2_archaea_nsti_summary",
        "fig3_cross_dataset_effects",
        "fig4_conservation_summary",
    ):
        _assert_valid_png(out_figs / f"{stem}.png")
