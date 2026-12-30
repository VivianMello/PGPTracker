"""Unit tests for plot_labels, upgraded visualizations (300 DPI, zero vert warnings), and make_figures.py."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from PIL import Image

from pgptracker.stage2_analysis.plot_funcs import (
    DEFAULT_PLOT_FORMATS,
    JOURNAL_PRESETS,
    OKABE_ITO_PALETTE,
    export_figure,
    journal_figsize,
    journal_rcparams,
    label_points_no_overlap,
    panel_label,
    publication_style,
)
from pgptracker.stage2_analysis.plot_labels import (
    deduplicate_labels,
    format_feature_label,
    format_metric_label,
    format_pgpt_name,
    format_taxon_name,
    split_stratified_feature,
)
from pgptracker.stage2_analysis.report_html import generate_stage2_html_report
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
        n_significant_fdr=0,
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


def test_journal_presets_stateless_rcparams_and_vector_export(tmp_path):
    """Verify physical mm figsize math, pdf.fonttype=42, no global rcParams leak, and TIFF export."""
    w_els, h_els = journal_figsize("elsevier_double", aspect=0.5)
    assert w_els == pytest.approx(190.0 / 25.4, rel=1e-6)
    assert h_els == pytest.approx((190.0 / 25.4) * 0.5, rel=1e-6)

    w_nat2, _ = journal_figsize("nature_double", aspect=0.6)
    assert w_nat2 == pytest.approx(183.0 / 25.4, rel=1e-6)

    w_nat1, h_nat1 = journal_figsize("nature_single", height_mm=60.0)
    assert w_nat1 == pytest.approx(89.0 / 25.4, rel=1e-6)
    assert h_nat1 == pytest.approx(60.0 / 25.4, rel=1e-6)

    assert panel_label(0, "nature_double") == "a"
    assert panel_label(2, "nature_single") == "c"
    assert panel_label(0, "elsevier_double") == "A"
    assert DEFAULT_PLOT_FORMATS == ("pdf", "svg", "png")

    rc_els = journal_rcparams("elsevier_double")
    assert rc_els["pdf.fonttype"] == 42
    assert rc_els["ps.fonttype"] == 42
    assert rc_els["svg.fonttype"] == "none"
    assert rc_els["font.size"] == 7.5
    assert rc_els["axes.titlesize"] == 9.0
    assert rc_els["axes.spines.top"] is False
    assert rc_els["axes.spines.right"] is False
    assert rc_els["axes.linewidth"] == pytest.approx(0.6)
    assert rc_els["legend.frameon"] is False
    assert rc_els["savefig.dpi"] == 300

    rc_nat = journal_rcparams("nature_single")
    assert rc_nat["font.size"] == 6.0
    assert rc_nat["axes.titlesize"] == 7.0
    assert JOURNAL_PRESETS["nature_single"]["panel_pt"] == 8.0

    # Ensure publication_style does not leak global rcParams
    prev_font_size = plt.rcParams["font.size"]
    with publication_style("nature_single"):
        assert plt.rcParams["font.size"] == 6.0
        assert plt.rcParams["pdf.fonttype"] == 42
        fig, ax = plt.subplots(figsize=journal_figsize("nature_single", aspect=0.7), layout="constrained")
        ax.scatter([0.1, 0.5, 0.9], [0.2, 0.6, 0.8])
        artists = label_points_no_overlap(
            ax, ["Alpha", "Beta", "Gamma"], [0.1, 0.5, 0.9], [0.2, 0.6, 0.8], use_adjust_text=False
        )
        assert len(artists) == 3
        written = export_figure(fig, "vector_check", tmp_path, formats=["pdf", "svg", "png", "tiff"], tiff_dpi=500)
    assert plt.rcParams["font.size"] == prev_font_size
    assert {p.suffix for p in written} == {".pdf", ".svg", ".png", ".tiff"}
    for p in written:
        assert p.stat().st_size > 1_000


def test_plot_heatmap_zero_fdr_title_never_says_significant(tmp_path, monkeypatch):
    """When 0 features pass FDR, plot_heatmap must state 0 passed FDR and never say 'Significant'."""
    captured_titles = []
    orig_export = export_figure

    def _capture_export(fig, base_name, output_dir, **kwargs):
        if fig._suptitle is not None:
            captured_titles.append(fig._suptitle.get_text())
        return orig_export(fig, base_name, output_dir, **kwargs)

    monkeypatch.setattr("pgptracker.stage2_analysis.visualizations.export_figure", _capture_export)

    df_clr = pl.DataFrame({
        "Sample": ["S1", "S2", "S3", "S4"],
        "NITROGEN_ACQUISITION": [1.0, -1.0, 0.5, -0.5],
        "IRON_ACQUISITION": [-0.5, 0.8, -0.2, 0.1],
        "PHOSPHATE_SOLUBILIZATION": [0.2, 0.4, -0.3, -0.1],
    })
    df_meta = pl.DataFrame({"Sample": ["S1", "S2", "S3", "S4"], "Group": ["A", "A", "B", "B"]})

    plot_heatmap(
        df_clr,
        df_meta,
        "Sample",
        "Group",
        output_dir=tmp_path,
        base_name="heatmap_zero_fdr",
        formats=["png"],
        n_significant_fdr=0,
    )
    assert len(captured_titles) == 1
    assert "0 passed FDR" in captured_titles[0]
    assert "significant" not in captured_titles[0].lower()


def test_custom_plotly_template_and_offline_html_report(tmp_path):
    """Verify custom Okabe-Ito Plotly template, GUI unslop, and zero external URLs in stage2_report.html."""
    import plotly.io as pio
    from pgptracker.gui.views.exploration import (
        PGPTRACKER_PLOTLY_TEMPLATE,
        register_pgptracker_plotly_template,
    )

    tpl_name = register_pgptracker_plotly_template()
    assert tpl_name == PGPTRACKER_PLOTLY_TEMPLATE
    assert tpl_name in pio.templates
    tpl = pio.templates[tpl_name]
    assert list(tpl.layout.colorway) == list(OKABE_ITO_PALETTE)
    assert tpl.layout.paper_bgcolor == "white"

    # Verify exploration.py has no bare plotly_white templates left
    repo_root = Path(__file__).resolve().parents[2]
    expl_src = (repo_root / "src/pgptracker/gui/views/exploration.py").read_text(encoding="utf-8")
    assert 'template="plotly_white"' not in expl_src

    # Verify generated HTML report has zero external http:// or https:// URLs
    report_path = generate_stage2_html_report(tmp_path, group_col="Group", n_samples=4, n_features=3)
    html_text = report_path.read_text(encoding="utf-8")
    assert "http://" not in html_text
    assert "https://" not in html_text


def test_make_figures_cli_help_and_synthetic_manifest(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "paper" / "make_figures.py"
    assert script.exists()

    res_help = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=True)
    assert "--manifest-tsv" in res_help.stdout
    assert "--journal" in res_help.stdout
    assert "--check-cvd" in res_help.stdout
    assert "--smoke-test" in res_help.stdout

    # Build minimal synthetic dataset directory for 2 datasets (including stratified CLR + orthogonal TSV)
    manifest_rows = []
    for ds_idx, ds_name in enumerate(["DS_A", "DS_B"]):
        s1 = tmp_path / ds_name / "stage1"
        s2_stats = tmp_path / ds_name / "stage2" / "statistics"
        s2_div = tmp_path / ds_name / "stage2" / "diversity"
        s2_ml = tmp_path / ds_name / "stage2" / "machine_learning"
        s2_norm = tmp_path / ds_name / "stage2" / "normalization"
        for d in (s1, s2_stats, s2_div, s2_ml, s2_norm):
            d.mkdir(parents=True, exist_ok=True)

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
            "epsilon_sq": [0.45 - ds_idx * 0.1, 0.25 + ds_idx * 0.2, 0.02],
            "p_value": [0.001 + ds_idx * 0.01, 0.01 - ds_idx * 0.008, 0.6],
            "q_value": [0.003 + ds_idx * 0.01, 0.015 - ds_idx * 0.01, 0.6],
        }).write_csv(s2_stats / "differential_abundance_results.tsv", separator="\t")

        (s2_div / "permanova_results.txt").write_text(
            f"{{'test_statistic': {12.5 + ds_idx}, 'r_squared': {0.42 + ds_idx * 0.15}, 'p_value': 0.001}}\n",
            encoding="utf-8",
        )
        (s2_ml / "cv_metrics.json").write_text(
            json.dumps({"balanced_accuracy": 0.78 + ds_idx * 0.08}),
            encoding="utf-8",
        )

        # Stratified CLR table on dataset 0 to exercise Plate 2 stratified branch
        if ds_idx == 0:
            pl.DataFrame({
                "Sample": ["S1", "S2", "S3", "S4"],
                "Pseudomonadaceae|NITROGEN_ACQUISITION": [1.2, 0.9, -0.8, -1.1],
                "Bacillaceae|PHOSPHATE_SOLUBILIZATION": [-0.7, -0.4, 0.9, 1.3],
                "Rhizobiaceae|COLONIZATION-SURFACE_ATTACHMENT": [0.5, -0.2, 0.4, -0.6],
                "Pseudomonadaceae|PHYTOHORMONE-ETHYLENE_DEGRADATION": [0.8, 0.3, -0.5, -0.9],
            }).write_csv(s2_norm / "clr_wide_N_D_strat.tsv", separator="\t")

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
        [
            sys.executable,
            str(script),
            "--manifest-tsv",
            str(manifest_path),
            "--out-dir",
            str(out_figs),
            "--journal",
            "nature_double",
            "--formats",
            "pdf",
            "png",
            "--check-cvd",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "fig5_dual_domain_nsti" in res_run.stdout
    for stem in (
        "fig1_scaling_runtime_rss",
        "fig2_taxon_function_stratification",
        "fig3_cross_dataset_synthesis",
        "fig4_ranking_validation",
        "fig5_dual_domain_nsti",
    ):
        _assert_valid_png(out_figs / f"{stem}.png")
        assert (out_figs / f"{stem}.pdf").exists()
        assert (out_figs / f"{stem}_cvd_qa.png").exists()
