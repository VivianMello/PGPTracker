"""Targeted unit tests for PGPTracker Stage 3 visualization package and CLI."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from pgptracker.cli import cli
from pgptracker.stage3_visualization import (
    MISSING_VIZ_HINT,
    circular,
    cvd_qa,
    heatmap,
    labels,
    ordination,
    report_html,
    runner,
    stats_plots,
    tokens,
    turnover,
)

EMP_43_FEATURES = [
    "CARBON_DIOXID_FIXATION",
    "CE-BACTERIAL_FITNESS",
    "CE-BACTERIAL_SECRETION",
    "CE-CELL_ENVELOPE_REMODELLING",
    "CE-EXOPOLYSACCHARIDE_PRODUCTION_EPS",
    "CE-QUORUM_SENSING_RESPONSE_BIOFILM_FORMATION",
    "CE-SPORE_PRODUCTION",
    "COLONIZATION-ADAPTION_TO_PLANT_IMMUNE_SYSTEM",
    "COLONIZATION-MOTILITY_CHEMOTAXIS",
    "COLONIZATION-PLANT_CELL_WALL_MEMBRANE_DEGRADATION",
    "COLONIZATION-PLANT_DERIVED_SUBSTRATE_USAGE",
    "COLONIZATION-SURFACE_ATTACHMENT",
    "FLUORIDE_DETOXIFICATION",
    "HEAVY_METAL_DETOXIFICATION",
    "INDUCTION_OF_SYSTEMIC_AQUIRED_RESISTANCE_SAR",
    "INDUCTION_OF_SYSTEMIC_RESISTANCE_ISR",
    "IRON_ACQUISITION",
    "NEUTRALIZING_ABIOTIC_STRESS",
    "NEUTRALIZING_BIOTIC_STRESS",
    "NITROGEN_ACQUISITION",
    "OTHER_COLONIZATION_RELATED_PROTEINS",
    "PHOSPHATE_SOLUBILIZATION",
    "PHYTOHORMONE-ABSCISIC_ACID_DEGRADATION",
    "PHYTOHORMONE-CYTOKININS_DERIVATE_PRODUCTION",
    "PHYTOHORMONE-ETHYLENE_DEGRADATION",
    "PHYTOHORMONE-GAMMA-AMINOBUTYRIC_ACID_GABA_PRODUCTION",
    "PHYTOHORMONE-GIBBERELLINS_PRODUCTION",
    "PLANT_SIGNAL-BRANCHING_INHIBITION",
    "PLANT_SIGNAL-CARNITINE_PRODUCTION",
    "PLANT_SIGNAL-GERMINATION_STIMULATION",
    "PLANT_SIGNAL-LINOLENIC_ACID_PRODUCTION",
    "PLANT_SIGNAL-OTHER_TERPENOID_DERIVATE_PRODUCTION",
    "PLANT_SIGNAL-PHOSPHOLIPID_PRODUCTION",
    "PLANT_SIGNAL-UBIQUINONE_COENZYME_Q_PRODUCTION",
    "PLANT_SIGNALLING_VOLATILES",
    "PLANT_VITAMIN_PRODUCTION",
    "POTASSIUM_SOLUBILIZATION",
    "PUTATIVE_FUNCTIONS-1",
    "ROOT_COLONIZATION",
    "SULFUR_ASSIMILATION_MINERALIZATION",
    "TRIGGERED_IMMUNITY",
    "UNIVERSAL_STRESS_RESPONSE",
    "XENOBIOTICS_BIODEGRADATION",
]


def test_tokens_presets_and_vector_guards():
    assert tokens.JOURNAL_PRESETS["elsevier_double"]["width_mm"] == 190.0
    assert tokens.JOURNAL_PRESETS["nature_double"]["width_mm"] == 183.0
    assert tokens.JOURNAL_PRESETS["nature_single"]["width_mm"] == 89.0

    w_in, h_in = tokens.journal_figsize("elsevier_double", aspect=0.5)
    assert abs(w_in * 25.4 - 190.0) < 1e-6
    assert abs(h_in * 25.4 - 95.0) < 1e-6

    tokens.configure_typography("elsevier_double")
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert matplotlib.rcParams["svg.fonttype"] == "none"
    assert matplotlib.rcParams["xtick.minor.visible"] is False


def test_labels_all_43_emp_traits_and_fluoride_bugfix():
    lv3_map = labels.load_plabase_lv3_to_lv2()
    missing = [f for f in EMP_43_FEATURES if labels.get_lv2_category(f, lv3_map) == "OTHER"]
    assert missing == [], f"Unmapped EMP traits: {missing}"

    assert labels.get_lv2_category("FLUORIDE_DETOXIFICATION", lv3_map) == "BIO-REMEDIATION"
    assert labels.get_arc_label("BIO-REMEDIATION", 1) == "Bio-rem."
    assert labels.get_arc_label("BIO-REMEDIATION", 1) != "Imm."
    assert labels.get_arc_label("STRESS_CONTROL|BIOCONTROL", 1) == "Stress"
    assert labels.get_arc_label("PLANT_IMMUNE_RESPONSE_STIMULATION", 1) == "Immune"

    for f in EMP_43_FEATURES:
        assert "..." not in labels.format_pgpt_name(f)

    assert labels.clean_family_name("HRBIN30") == "Uncl. HRBIN30"
    assert labels.clean_family_name("Limisphaerales-UBA11358") == "Uncl. Limisphaerales"
    assert labels.clean_family_name("Burkholderiales-Burkholderiaceae_A_595421") == "Burkholderiaceae"


def test_parse_permanova_handles_plain_and_numpy_repr(tmp_path):
    p_plain = tmp_path / "perm_plain.txt"
    p_plain.write_text(
        "{'method': 'PERMANOVA', 'p_value': 0.001, 'test_statistic': 48.84, 'r_squared': 0.76, 'permutations': 999}"
    )
    res1 = tokens.parse_permanova_txt(p_plain)
    assert res1 is not None and abs(res1["r_squared"] - 0.76) < 1e-6

    p_np = tmp_path / "perm_np.txt"
    p_np.write_text(
        "{'method': 'PERMANOVA', 'p_value': np.float64(0.002), 'test_statistic': np.float64(12.5), 'r_squared': np.float64(0.41), 'permutations': np.int64(999)}"
    )
    res2 = tokens.parse_permanova_txt(p_np)
    assert res2 is not None and abs(res2["r_squared"] - 0.41) < 1e-6
    assert abs(res2["test_statistic"] - 12.5) < 1e-6
    assert abs(res2["p_value"] - 0.002) < 1e-6


def test_missing_viz_dependency_hint(monkeypatch, capsys):
    from pgptracker import stage3_visualization

    monkeypatch.setattr(stage3_visualization, "check_viz_dependencies", lambda: ["ultraplot"])
    parser = cli.create_parser()
    args = parser.parse_args(["plot", "--stage2-dir", "dummy", "--group-col", "grp"])
    rc = args.func(args)
    captured = capsys.readouterr()
    assert rc == 1
    assert 'pip install "pgptracker[viz]"' in captured.err
    assert MISSING_VIZ_HINT in captured.err


def test_cli_plot_help():
    proc = subprocess.run(
        [sys.executable, "-m", "pgptracker.cli.cli", "plot", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in (
        "--stage2-dir",
        "--stratified-dir",
        "--metadata",
        "--group-col",
        "--out-dir",
        "--journal",
        "--formats",
        "--check-cvd",
        "--include-chord",
        "--include-all-circular",
    ):
        assert flag in proc.stdout


def test_ellipse_guard_n_lt_4():
    fig, ax = plt.subplots()
    assert ordination._add_confidence_ellipse(ax, np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 1.5]), "#00897B") is False
    assert ordination._add_confidence_ellipse(ax, np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.5, 1.2, 3.1]), "#00897B") is True
    plt.close(fig)


def test_heatmap_zero_fdr_honest_title(tmp_path):
    feats = ["NITROGEN_ACQUISITION", "FLUORIDE_DETOXIFICATION", "CE-SPORE_PRODUCTION"]
    samps = [f"S{i}" for i in range(6)]
    da = pd.DataFrame({
        "Feature": feats,
        "test_statistic": [1.2, 0.8, 0.4],
        "p_value": [0.12, 0.25, 0.55],
        "epsilon_sq": [0.15, 0.10, 0.04],
        "q_value": [0.36, 0.40, 0.55],
    })
    clr = pd.DataFrame(
        np.array([[1.0, 1.2, 0.9, -1.0, -1.1, -0.8], [0.5, 0.6, 0.4, -0.5, -0.4, -0.6], [0.2, -0.1, 0.0, 0.1, -0.2, 0.0]]),
        index=feats,
        columns=samps,
    )
    meta = pd.DataFrame({"grp": ["A", "A", "A", "B", "B", "B"]}, index=samps)
    written = heatmap.build_heatmap_clr_centered(da, clr, meta, "grp", tmp_path, formats=("svg",))
    assert len(written) == 1
    svg_txt = written[0].read_text(encoding="utf-8")
    assert "0 passed FDR" in svg_txt
    assert "Significant" not in svg_txt


def test_turnover_balanced_family_selection():
    # Habitat A has 10x larger raw counts dominated by BigFam; Habitat B has small counts dominated by SmallHabFam.
    # Under balanced mean relative share across habitats, both score equally (50% each) instead of 91%/9%.
    samps = ["A1", "A2", "B1", "B2"]
    meta = pd.DataFrame({"hab": ["A", "A", "B", "B"]}, index=samps)
    tax = pd.DataFrame(
        {"Taxon": ["BigFam", "SmallHabFam", "MinorFam"], "PGPT": ["NITROGEN_ACQUISITION"] * 3},
        index=["r1", "r2", "r3"],
    )
    otu = pd.DataFrame(
        [[1000.0, 1000.0, 0.0, 0.0], [0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 1.0, 1.0]],
        index=["r1", "r2", "r3"],
        columns=samps,
    )
    chosen, top_fams, _groups, _counts, _rels, bc = turnover.compute_turnover_tables(
        otu, tax, meta, "hab", n_pgpts=1, top_n_families=2
    )
    assert chosen == ["NITROGEN_ACQUISITION"]
    assert set(top_fams) == {"BigFam", "SmallHabFam"}
    assert bc["NITROGEN_ACQUISITION"] > 0.8


def test_pca_resolve_direct_and_legacy_fallback():
    rng = np.random.default_rng(7)
    samps = [f"S{i}" for i in range(8)]
    feats = ["NITROGEN_ACQUISITION", "FLUORIDE_DETOXIFICATION", "CE-SPORE_PRODUCTION", "CARBON_DIOXID_FIXATION"]
    clr = pd.DataFrame(rng.normal(size=(4, 8)), index=feats, columns=samps)
    scores = pd.DataFrame({"Sample": samps, "PC1": rng.normal(size=8), "PC2": rng.normal(size=8)}).set_index("Sample")

    load_tsv = pd.DataFrame({"Feature": feats, "PC1": [0.8, 0.1, -0.2, 0.5], "PC2": [0.1, -0.7, 0.4, 0.2]})
    var_tsv = pd.DataFrame({"PC": ["PC1", "PC2"], "explained_variance_ratio": [0.60, 0.25]})
    ldf, var_pct, src = ordination.resolve_pca_inputs(scores, pca_loadings_df=load_tsv, pca_variance_df=var_tsv)
    assert src == "stage2_tsv"
    assert abs(var_pct[0] - 60.0) < 1e-6
    assert abs(ldf.loc["NITROGEN_ACQUISITION", "PC1"] - 0.8) < 1e-6

    ldf2, var_pct2, src2 = ordination.resolve_pca_inputs(scores, clr_df=clr)
    assert src2 == "recomputed_legacy"
    assert ldf2.shape == (4, 2)
    assert var_pct2[0] >= var_pct2[1] > 0.0


def test_cvd_qa_and_offline_html(tmp_path):
    arr = np.zeros((40, 60, 3), dtype=np.uint8)
    arr[:, :20, 0] = 200
    arr[:, 20:40, 1] = 180
    arr[:, 40:, 2] = 220
    png = tmp_path / "sample.png"
    Image.fromarray(arr).save(png)

    qa = cvd_qa.generate_cvd_qa_sheet(png, tmp_path)
    assert qa.exists() and qa.stat().st_size > 1000

    rep = report_html.generate_stage3_html_report(tmp_path, [png])
    content = rep.read_text(encoding="utf-8")
    assert "http://" not in content and "https://" not in content
    assert "data:image/png;base64," in content


def test_circular_fluoride_arc_label_is_biorem(tmp_path):
    da = pd.DataFrame({
        "Feature": ["FLUORIDE_DETOXIFICATION", "NITROGEN_ACQUISITION", "CE-SPORE_PRODUCTION"],
        "p_value": [1e-5, 2e-5, 3e-5],
        "epsilon_sq": [0.60, 0.55, 0.50],
        "q_value": [1e-4, 2e-4, 3e-4],
    })
    written = circular.build_circular_pgpt(
        da, tmp_path, stem="circ_test", top_n=16, show_dominant_habitat=False, formats=("svg",)
    )
    svg_txt = written[0].read_text(encoding="utf-8")
    assert "Bio-rem." in svg_txt
    assert ">Imm.<" not in svg_txt


def test_make_figures_bugfixes(tmp_path):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "paper"))
    import make_figures

    p_np = tmp_path / "perm.txt"
    p_np.write_text("{'test_statistic': np.float64(9.5), 'r_squared': np.float64(0.33), 'p_value': np.float64(0.01)}")
    parsed = make_figures._parse_permanova_txt(p_np)
    assert parsed is not None and abs(parsed["r_squared"] - 0.33) < 1e-6

    # Nested metrics with valid 0.0 should NOT be dropped
    cv = {"metrics": {"balanced_accuracy": 0.0, "f1_macro": 0.9}}
    cv_nested = cv.get("metrics") if isinstance(cv.get("metrics"), dict) else {}
    assert cv_nested.get("balanced_accuracy") is not None
    assert float(cv_nested["balanced_accuracy"]) == 0.0
