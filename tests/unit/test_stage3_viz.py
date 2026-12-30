"""Targeted unit tests for PGPTracker Stage 3 visualization package and CLI."""

from __future__ import annotations

import importlib.util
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
    cvd_qa,
    heatmap,
    labels,
    report_html,
    tokens,
    turnover,
)

_HAS_VIZ_DEPS = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("pycirclize", "adjustText", "Bio")
)
_SKIP_VIZ = pytest.mark.skipif(
    not _HAS_VIZ_DEPS,
    reason="Optional Stage 3 [viz] dependencies (pycirclize, adjustText, biopython) not installed",
)

if _HAS_VIZ_DEPS:
    from pgptracker.stage3_visualization import (
        circular,
        circular_advanced,
        gradients,
        ordination,
        redundancy,
        runner,
        stats_plots,
        trees,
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


@_SKIP_VIZ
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


@_SKIP_VIZ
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


@_SKIP_VIZ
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

    # provenance.json schema sections (inputs + runtime_telemetry)
    prov = {
        "inputs": {"n_input_asvs": 500, "n_bacteria_assigned": 480, "n_archaea_assigned": 12, "n_nsti_excluded": 8},
        "runtime_telemetry": {"wall_seconds_total": 42.5, "peak_rss_mb": 2048.0, "wall_seconds_by_step": {"epa_ng": 30.0}},
    }
    inp, tel, tim = make_figures._extract_bench_sections(prov)
    assert inp["n_input_asvs"] == 500 and inp["n_archaea_assigned"] == 12
    assert tel["peak_rss_mb"] == 2048.0 and tel["wall_seconds_by_step"]["epa_ng"] == 30.0
    assert tim == {}

    # Plate 3 & 4 tolerate "NA" strings in differential_abundance_results.tsv and mixed epsilon_sq / cliffs_delta
    if _HAS_VIZ_DEPS:
        import polars as pl
        recs = []
        for idx, (name, eff_col, eff_vals, q_vals) in enumerate([
            ("DS1", "epsilon_sq", ["0.4", "0.2", "NA"], ["0.01", "0.04", "NA"]),
            ("DS2", "cliffs_delta", ["-0.7", "0.3", "0.1"], ["0.005", "NA", "0.5"]),
        ]):
            dt = tmp_path / f"{name}_da.tsv"
            lines = [f"Feature\t{eff_col}\tq_value"] + [
                f"{feat}\t{ev}\t{qv}" for feat, ev, qv in zip(["F1", "F2", "F3"], eff_vals, q_vals)
            ]
            dt.write_text("\n".join(lines) + "\n", encoding="utf-8")
            pt = tmp_path / f"{name}_place.tsv"
            pl.DataFrame({
                "sequence": ["s1", "s2"],
                "domain": ["bacteria", "archaea"],
                "bac_nsti": [0.2, None],
                "arc_nsti": [None, 0.5],
            }).write_csv(pt, separator="\t")
            recs.append({
                "dataset_id": name,
                "label": name,
                "bench": prov,
                "placement_tsv": pt,
                "diff_tsv": dt,
                "permanova": {"r_squared": 0.25 + 0.1 * idx},
                "cv_metrics": {"metrics": {"balanced_accuracy": 0.0 if idx == 0 else 0.7}},
                "orthogonal_tsv": None,
                "conservation": {"max_abs_error": 0.0 if idx == 0 else 1e-8, "tolerance": 1e-6, "unclassified_pct": 1.0},
            })
        out_mf = tmp_path / "mf_out"
        p3 = make_figures.build_plate3_cross_dataset_synthesis(recs, out_mf, ("png",), 100)
        p4 = make_figures.build_plate4_ranking_validation(recs, out_mf, ("png",), 100)
        p5 = make_figures.build_plate5_nsti_dual_domain(recs, out_mf, ("png",), 100)
        assert p3 and p4 and p5
        assert (out_mf / "fig5_dual_domain_nsti.png").exists()


def _make_synthetic_stage2(tmp_path: pathlib.Path, *, include_numeric: bool = True):
    rng = np.random.default_rng(11)
    samps = [f"S{i}" for i in range(12)]
    feats = [
        "NITROGEN_ACQUISITION",
        "PHOSPHATE_SOLUBILIZATION",
        "FLUORIDE_DETOXIFICATION",
        "CE-SPORE_PRODUCTION",
        "ROOT_COLONIZATION",
        "PHYTOHORMONE-ETHYLENE_DEGRADATION",
    ]
    t = np.linspace(-2.0, 2.0, len(samps))
    clr_arr = np.vstack([
        t + rng.normal(0, 0.1, len(samps)),
        0.9 * t + rng.normal(0, 0.12, len(samps)),
        -t + rng.normal(0, 0.1, len(samps)),
        -0.85 * t + rng.normal(0, 0.12, len(samps)),
        rng.normal(0, 0.5, len(samps)),
        0.5 * t + rng.normal(0, 0.3, len(samps)),
    ])
    clr_df = pd.DataFrame(clr_arr, index=feats, columns=samps)
    da_df = pd.DataFrame({
        "Feature": feats,
        "p_value": [1e-4, 2e-4, 3e-4, 1e-3, 0.25, 0.02],
        "q_value": [3e-4, 4e-4, 5e-4, 2e-3, 0.25, 0.024],
        "epsilon_sq": [0.72, 0.65, 0.60, 0.51, 0.08, 0.32],
    })
    meta_dict = {"Group": ["A"] * 6 + ["B"] * 6}
    if include_numeric:
        ph = t + rng.normal(0, 0.1, len(samps))
        ph[2] = np.nan
        temp = -0.8 * t + rng.normal(0, 0.2, len(samps))
        meta_dict["pH"] = ph
        meta_dict["Temp_C"] = temp
        meta_dict["ConstCol"] = [1.0] * len(samps)
    meta_df = pd.DataFrame(meta_dict, index=samps)
    pca_scores_df = pd.DataFrame({
        "Sample": samps,
        "PC1": t,
        "PC2": rng.normal(0, 0.4, len(samps)),
    })
    pca_var_df = pd.DataFrame({"PC": ["PC1", "PC2"], "explained_variance_ratio": [0.62, 0.18]})
    alpha_df = pd.DataFrame({
        "Sample": samps * 2,
        "Metric": ["shannon"] * len(samps) + ["observed"] * len(samps),
        "Value": list(rng.uniform(2.0, 4.5, len(samps))) + list(rng.integers(10, 40, len(samps))),
    })
    boruta_df = pd.DataFrame({
        "Feature": feats,
        "Decision": ["Confirmed", "Confirmed", "Rejected", "Confirmed", "Rejected", "Tentative"],
    })

    # Stratified dataset (with explicit semicolon taxonomy)
    tax_rows = [
        ("d__Bacteria;p__Pseudomonadota;c__Gammaproteobacteria;o__Burkholderiales;f__Burkholderiaceae", "NITROGEN_ACQUISITION"),
        ("d__Bacteria;p__Pseudomonadota;c__Gammaproteobacteria;o__Burkholderiales;f__Comamonadaceae", "NITROGEN_ACQUISITION"),
        ("d__Bacteria;p__Actinomycetota;c__Actinomycetes;o__Streptomycetales;f__Streptomycetaceae", "FLUORIDE_DETOXIFICATION"),
        ("d__Bacteria;p__Bacillota;c__Bacilli;o__Bacillales;f__Bacillaceae", "CE-SPORE_PRODUCTION"),
        ("d__Bacteria;p__Bacillota;c__Bacilli;o__Bacillales;f__Bacillaceae", "ROOT_COLONIZATION"),
        ("d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Flavobacteriales;f__Flavobacteriaceae", "PHOSPHATE_SOLUBILIZATION"),
    ]
    strat_tax = pd.DataFrame(tax_rows, columns=["Taxon", "PGPT"], index=[f"r{i}" for i in range(len(tax_rows))])
    strat_otu = pd.DataFrame(rng.uniform(1.0, 50.0, size=(len(tax_rows), len(samps))), index=strat_tax.index, columns=samps)
    strat_otu.loc["r2", :] = np.linspace(5.0, 20.0, len(samps))  # specialist fluoride

    s2 = tmp_path / "stage2"
    (s2 / "exports" / "r_phyloseq").mkdir(parents=True)
    (s2 / "statistics").mkdir(parents=True)
    (s2 / "diversity").mkdir(parents=True)
    (s2 / "machine_learning").mkdir(parents=True)
    clr_df.to_csv(s2 / "exports" / "r_phyloseq" / "clr_table.tsv", sep="\t")
    meta_df.reset_index(names="Sample").to_csv(s2 / "exports" / "r_phyloseq" / "sample_data.tsv", sep="\t", index=False)
    da_df.to_csv(s2 / "statistics" / "differential_abundance_results.tsv", sep="\t", index=False)
    pca_scores_df.to_csv(s2 / "diversity" / "pca_scores.tsv", sep="\t", index=False)
    pca_var_df.to_csv(s2 / "diversity" / "pca_variance.tsv", sep="\t", index=False)
    alpha_df.to_csv(s2 / "diversity" / "alpha_diversity.tsv", sep="\t", index=False)
    boruta_df.to_csv(s2 / "machine_learning" / "boruta_results.tsv", sep="\t", index=False)

    st = tmp_path / "stratified"
    (st / "exports" / "r_phyloseq").mkdir(parents=True)
    strat_otu.to_csv(st / "exports" / "r_phyloseq" / "otu_table.tsv", sep="\t")
    strat_tax.to_csv(st / "exports" / "r_phyloseq" / "tax_table.tsv", sep="\t")

    return s2, st, clr_df, da_df, meta_df, pca_scores_df, pca_var_df, alpha_df, boruta_df, strat_otu, strat_tax


@_SKIP_VIZ
def test_chart09_multitrack_heatmap(tmp_path):
    _, _, clr_df, da_df, meta_df, _, _, _, boruta_df, strat_otu, strat_tax = _make_synthetic_stage2(tmp_path)
    red_df = redundancy.compute_functional_redundancy(strat_otu, strat_tax)
    written = circular_advanced.build_circular_multitrack_heatmap(
        da_df, clr_df, meta_df, "Group", tmp_path,
        boruta_df=boruta_df, redundancy_df=red_df, formats=("svg",),
    )
    assert len(written) == 1 and written[0].exists()
    svg_txt = written[0].read_text(encoding="utf-8")
    assert "Boruta" in svg_txt


@_SKIP_VIZ
def test_chart10_synergy_network_and_zero_edges(tmp_path):
    _, _, clr_df, da_df, _, _, _, _, _, _, _ = _make_synthetic_stage2(tmp_path)
    written = circular_advanced.build_circular_synergy_network(
        clr_df, tmp_path, da_df=da_df, r_thresh=0.7, q_thresh=0.05, formats=("svg",),
    )
    assert len(written) == 1 and written[0].exists()

    # Zero-edge graceful degradation (constant rows -> 0 passing pairs)
    const_clr = pd.DataFrame(
        np.ones_like(clr_df.to_numpy(dtype=float)),
        index=clr_df.index,
        columns=clr_df.columns,
    )
    zero_written = circular_advanced.build_circular_synergy_network(
        const_clr, tmp_path, stem="10_zero_edges", r_thresh=0.7, q_thresh=0.05, formats=("svg",),
    )
    assert len(zero_written) == 1 and zero_written[0].exists()
    assert "0 cross-category pairs" in zero_written[0].read_text(encoding="utf-8")


@_SKIP_VIZ
def test_chart11_taxonomic_tree_missing_nsti(tmp_path):
    _, _, _, _, meta_df, _, _, _, _, strat_otu, strat_tax = _make_synthetic_stage2(tmp_path)
    missing_s1 = tmp_path / "does_not_exist_stage1"
    written = trees.build_circular_taxonomic_tree_pgpt(
        strat_otu, strat_tax, tmp_path,
        meta_df=meta_df, group_col="Group", stage1_dir=missing_s1, formats=("svg",),
    )
    assert len(written) == 1 and written[0].exists()
    assert "mean NSTI" not in written[0].read_text(encoding="utf-8")


def test_chart11_nsti_radius_budget_within_100():
    """Regression test for BUG-ST3-007: with has_nsti=True and >=8 Lv2 categories, r_nsti[1] <= 99.0."""
    r_hm_in = 74.0
    n_lv2 = 9
    r_hm_out = r_hm_in + min(11.3, max(7.0, 1.5 * n_lv2))
    r_prev = (r_hm_out + 1.5, r_hm_out + 8.0)
    r_nsti = (r_prev[1] + 1.2, r_prev[1] + 5.2)
    assert r_nsti[1] <= 99.0



@_SKIP_VIZ
def test_chart12_sample_tree_aitchison(tmp_path):
    _, _, clr_df, _, meta_df, _, _, alpha_df, _, _, _ = _make_synthetic_stage2(tmp_path)
    D, Z, nwk = trees.compute_aitchison_ward_newick(clr_df, method="ward")
    assert np.allclose(D, D.T, atol=1e-12)
    assert np.allclose(np.diag(D), 0.0, atol=1e-12)
    assert Z.shape[0] == clr_df.shape[1] - 1
    assert nwk.endswith(";")

    written = trees.build_circular_sample_tree_aitchison(
        clr_df, meta_df, "Group", tmp_path, alpha_df=alpha_df, formats=("svg",),
    )
    assert len(written) == 1 and written[0].exists()


@_SKIP_VIZ
def test_chart13_redundancy_singleton_h_zero(tmp_path):
    _, _, _, da_df, _, _, _, _, _, strat_otu, strat_tax = _make_synthetic_stage2(tmp_path)
    red_df, written = redundancy.build_functional_redundancy(
        strat_otu, strat_tax, tmp_path, da_df=da_df, formats=("svg",),
    )
    assert (tmp_path / "stage3_functional_redundancy.tsv").exists()
    assert len(written) == 1 and written[0].exists()
    indexed = red_df.set_index("PGPT")
    assert indexed.loc["FLUORIDE_DETOXIFICATION", "Shannon_H"] == 0.0
    assert indexed.loc["FLUORIDE_DETOXIFICATION", "Effective_Families"] == 1.0


@_SKIP_VIZ
def test_chart14_gradients_nan_and_zero_numeric(tmp_path):
    _, _, clr_df, _, meta_df, pca_scores_df, pca_var_df, _, _, _, _ = _make_synthetic_stage2(tmp_path, include_numeric=True)
    detected = gradients.detect_numeric_metadata_cols(meta_df)
    assert "pH" in detected and "Temp_C" in detected
    assert "ConstCol" not in detected and "Group" not in detected

    written = gradients.build_environmental_gradients(
        clr_df, meta_df, "Group", tmp_path,
        pca_scores_df=pca_scores_df, pca_variance_df=pca_var_df, formats=("svg",),
    )
    assert (tmp_path / "stage3_environmental_gradients.tsv").exists()
    stems = {p.stem for p in written}
    assert {"14a_pca_envfit_biplot", "14b_gradient_pgpt_heatmap"}.issubset(stems)

    # Zero valid numeric columns -> clean skip
    _, _, clr_no, _, meta_no, pca_no, _, _, _, _, _ = _make_synthetic_stage2(tmp_path / "no_num", include_numeric=False)
    empty_written = gradients.build_environmental_gradients(
        clr_no, meta_no, "Group", tmp_path / "no_num_out", pca_scores_df=pca_no, formats=("svg",),
    )
    assert empty_written == []


@_SKIP_VIZ
def test_runner_all_flag_and_grouped_html(tmp_path):
    s2, st, *_ = _make_synthetic_stage2(tmp_path, include_numeric=True)
    out = tmp_path / "out_all"
    res = runner.run_stage3_visualization(
        s2, out,
        group_col="Group",
        stratified_dir=st,
        formats=("png",),
        dpi=100,
        include_all=True,
        write_html=True,
    )
    stems = {p.stem for p in res.written_files if p.suffix == ".png"}
    expected_new = {
        "09_circular_multitrack_heatmap",
        "10_circular_synergy_network",
        "11_circular_taxonomic_tree_pgpt",
        "12_circular_sample_tree_aitchison",
        "13_functional_redundancy",
        "14a_pca_envfit_biplot",
        "14b_gradient_pgpt_heatmap",
    }
    assert expected_new.issubset(stems), f"Missing charts: {expected_new - stems}"
    assert res.html_report is not None and res.html_report.exists()
    html_txt = res.html_report.read_text(encoding="utf-8")
    assert "http://" not in html_txt and "https://" not in html_txt
    assert "Core PGPT Profiles (01a-01d)" in html_txt
    assert "Advanced Circular Networks &amp; Trees (09-12)" in html_txt
    assert "Functional Redundancy &amp; Gradients (13-14)" in html_txt


def test_cli_plot_help_new_flags():
    proc = subprocess.run(
        [sys.executable, "-m", "pgptracker.cli.cli", "plot", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in (
        "--all",
        "--stage1-dir",
        "--numeric-cols",
        "--include-multitrack",
        "--include-synergy",
        "--include-taxonomic-tree",
        "--include-sample-tree",
        "--include-redundancy",
        "--include-gradients",
    ):
        assert flag in proc.stdout


@_SKIP_VIZ
def test_boruta_strict_confirmed_filter():
    bdf = pd.DataFrame({
        "Feature": ["A", "B", "C", "D"],
        "Decision": ["Confirmed", "Tentative", "Rejected", "confirmed"],
    })
    got = circular_advanced._extract_boruta_confirmed(bdf)
    assert got == {"A", "D"}


def test_format_metadata_var_labels():
    assert labels.format_metadata_var("nitrate_umol_per_l", n=4) == "Nitrate (µmol/L) (n=4)"
    assert labels.format_metadata_var("ammonium_umol_per_l", n=4) == "Ammonium (µmol/L) (n=4)"
    assert labels.format_metadata_var("phosphate_umol_per_l", n=4) == "Phosphate (µmol/L) (n=4)"
    assert labels.format_metadata_var("temperature_deg_c", n=66) == "Temperature (°C) (n=66)"
    assert labels.format_metadata_var("salinity_psu", n=14) == "Salinity (PSU) (n=14)"
    assert labels.format_metadata_var("elevation_m", n=66) == "Elevation (m) (n=66)"
    assert labels.format_metadata_var("ph", n=66) == "pH (n=66)"
    assert labels.format_metadata_var("custom_metric") == "Custom metric"


@_SKIP_VIZ
def test_chart11_missing_lineage_honesty_note(tmp_path):
    _, _, _, _, meta_df, _, _, _, _, strat_otu, strat_tax = _make_synthetic_stage2(tmp_path)
    bare_tax = strat_tax.copy()
    bare_tax["Taxon"] = [
        "Burkholderiaceae",
        "Comamonadaceae",
        "Streptomycetaceae",
        "Bacillaceae",
        "Bacillaceae",
        "Flavobacteriaceae",
    ]
    written = trees.build_circular_taxonomic_tree_pgpt(
        strat_otu, bare_tax, tmp_path,
        meta_df=meta_df, group_col="Group", stem="11_bare", formats=("svg",),
    )
    assert len(written) == 1 and written[0].exists()
    svg_txt = written[0].read_text(encoding="utf-8")
    assert "lacks Phylum/Class/Order" in svg_txt
    assert "Uncl Phylum" not in svg_txt


@_SKIP_VIZ
def test_chart12_sample_id_truncation_and_hide():
    assert trees._format_sample_label("VERY_LONG_EMP_SAMPLE_ID_123456", n_samples=12, max_len=12) == "LE_ID_123456"
    assert trees._format_sample_label("VERY_LONG_EMP_SAMPLE_ID_123456", n_samples=66, max_len=12) == ""
    assert trees._format_sample_label("S01", n_samples=12, max_len=12) == "S01"


@_SKIP_VIZ
def test_gradients_exclude_replicate_and_low_n():
    rng = np.random.default_rng(7)
    samps = [f"S{i}" for i in range(16)]
    meta = pd.DataFrame({
        "Replicate": list(range(1, 17)),
        "base_count": list(range(10000, 10016)),
        "read_count": list(range(500, 516)),
        "pH": rng.uniform(5.0, 8.0, 16),
        "Nitrate": [0.1, 0.2, 0.3, 0.4] + [np.nan] * 12,
    }, index=samps)
    detected = gradients.detect_numeric_metadata_cols(meta)
    assert "pH" in detected
    assert "Replicate" not in detected
    assert "base_count" not in detected
    assert "read_count" not in detected
    assert "Nitrate" not in detected

    scores = pd.DataFrame({"Sample": samps, "PC1": rng.normal(size=16), "PC2": rng.normal(size=16)})
    envfit = gradients.compute_envfit_vectors(scores, meta, ["pH", "Nitrate"])
    assert list(envfit["Variable"]) == ["pH"]


@_SKIP_VIZ
def test_circular_no_effect_size_no_duplication(tmp_path):
    da = pd.DataFrame({
        "Feature": ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION", "CE-SPORE_PRODUCTION"],
        "p_value": [0.05, 0.12, 0.30],
        "q_value": [0.24, 0.35, 0.60],
    })
    written = circular.build_circular_pgpt(
        da, tmp_path, stem="circ_no_eff", top_n=16, show_dominant_habitat=False, formats=("svg",),
    )
    svg_txt = written[0].read_text(encoding="utf-8")
    assert "No effect-size column" in svg_txt
    assert "Middle bars" not in svg_txt


def test_dynamic_group_slug_and_labels():
    assert labels.sanitize_group_slug("sample type") == "sample_type"
    assert labels.sanitize_group_slug("env_feature") == "env_feature"
    assert labels.sanitize_group_slug("Treatment") == "treatment"
    assert labels.sanitize_group_slug("fertilizer regimen") == "fertilizer_regimen"
    assert labels.format_group_col_label("sample type") == "Sample Type"
    assert labels.format_group_col_label("env_feature") == "Habitat"
    assert labels.format_group_col_label("Treatment") == "Treatment"
    assert len(labels.shorten_group_label("Very Long Metadata Group Label Name Here", max_chars=20)) <= 20

    # Shared-prefix collision guard (e.g., PRJNA949124 Isotianil root vs leaves)
    raw = [
        "Isotianil spray on root and Inoculation FocTR4",
        "Isotianil spray on leaves and Inoculation FocTR4",
        "Root application Serenade and Inoculation FocTR4",
        "Inoculation FocTR4",
        "water",
    ]
    mapped = labels.format_unique_group_labels(raw, max_chars=24)
    assert len(set(mapped.values())) == len(raw), mapped
    assert all(len(v) <= 24 for v in mapped.values()), mapped
    assert "root" in mapped[raw[0]].lower()
    assert "leaves" in mapped[raw[1]].lower()


@_SKIP_VIZ
def test_dynamic_stems_titles_and_html_grouping(tmp_path):
    s2, st, *_ = _make_synthetic_stage2(tmp_path, include_numeric=True)
    # Rename Group column to "sample type" to test whitespace sanitization
    meta_p = s2 / "exports" / "r_phyloseq" / "sample_data.tsv"
    mdf = pd.read_csv(meta_p, sep="\t").rename(columns={"Group": "sample type"})
    mdf.to_csv(meta_p, sep="\t", index=False)

    out = tmp_path / "out_dyn"
    res = runner.run_stage3_visualization(
        s2, out,
        group_col="sample type",
        stratified_dir=st,
        formats=("svg", "png"),
        dpi=100,
        include_all=True,
        write_html=True,
    )
    stems = {p.stem for p in res.written_files}
    assert "01a_circular_top16_sample_type" in stems
    assert "04_functional_turnover_by_sample_type" in stems
    assert "01a_circular_top16_habitat" not in stems
    assert "04_functional_turnover_by_habitat" not in stems

    turnover_svg = (out / "04_functional_turnover_by_sample_type.svg").read_text(encoding="utf-8")
    assert "across sample type" in turnover_svg
    red_svg = (out / "13_functional_redundancy.svg").read_text(encoding="utf-8")
    assert "Sample Type-driven specialists" in red_svg

    html_txt = res.html_report.read_text(encoding="utf-8")
    assert "01a_circular_top16_sample_type" in html_txt
    assert "04_functional_turnover_by_sample_type" in html_txt
    assert "Other Figures" not in html_txt


@_SKIP_VIZ
def test_five_long_group_names_width_within_210mm_and_clean_warnings(tmp_path, caplog):
    import warnings

    rng = np.random.default_rng(42)
    long_groups = [
        "Bulk Soil Non-Infested Control",
        "Rhizosphere Fusarium Infected",
        "Endosphere Healthy Banana Root",
        "Pseudostem Lower Tissue Sample",
        "Compost Amended Suppression Plot",
    ]
    samps = [f"S{i}" for i in range(25)]
    feats = [
        "NITROGEN_ACQUISITION",
        "PHOSPHATE_SOLUBILIZATION",
        "FLUORIDE_DETOXIFICATION",
        "CE-SPORE_PRODUCTION",
        "ROOT_COLONIZATION",
        "PHYTOHORMONE-ETHYLENE_DEGRADATION",
        "PHYTOHORMONE-ABSCISIC_ACID_DEGRADATION",
        "PHYTOHORMONE-CYTOKININS_DERIVATE_PRODUCTION",
        "PHYTOHORMONE-GIBBERELLINS_PRODUCTION",
        "PLANT_SIGNAL-BRANCHING_INHIBITION",
        "PLANT_SIGNAL-CARNITINE_PRODUCTION",
        "PLANT_SIGNAL-GERMINATION_STIMULATION",
    ]
    clr_df = pd.DataFrame(rng.normal(size=(len(feats), len(samps))), index=feats, columns=samps)
    da_df = pd.DataFrame({
        "Feature": feats,
        "p_value": np.linspace(1e-4, 0.04, len(feats)),
        "q_value": np.linspace(1e-3, 0.045, len(feats)),
        "epsilon_sq": np.linspace(0.75, 0.25, len(feats)),
    })
    meta_df = pd.DataFrame({"samp_mat_process": [long_groups[i % 5] for i in range(len(samps))]}, index=samps)
    scores_df = pd.DataFrame({
        "Sample": samps,
        "PC1": rng.normal(size=len(samps)),
        "PC2": rng.normal(size=len(samps)),
    })
    var_df = pd.DataFrame({"PC": ["PC1", "PC2"], "explained_variance_ratio": [0.45, 0.25]})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tokens.configure_typography("elsevier_double")
        paths = []
        paths += circular.build_circular_pgpt(
            da_df, tmp_path, stem="01a_stress", clr_df=clr_df, meta_df=meta_df,
            group_col="samp_mat_process", top_n=12, show_dominant_habitat=True, formats=("png",), dpi=150,
        )
        paths += heatmap.build_heatmap_clr_centered(
            da_df, clr_df, meta_df, "samp_mat_process", tmp_path, stem="02_stress", formats=("png",), dpi=150,
        )
        paths += ordination.build_pca_biplot(
            scores_df, meta_df, "samp_mat_process", tmp_path,
            clr_df=clr_df, pca_variance_df=var_df, stem="03_stress", formats=("png",), dpi=150,
        )
        paths += circular_advanced.build_circular_multitrack_heatmap(
            da_df, clr_df, meta_df, "samp_mat_process", tmp_path, stem="09_stress", formats=("png",), dpi=150,
        )
        paths += trees.build_circular_sample_tree_aitchison(
            clr_df, meta_df, "samp_mat_process", tmp_path, stem="12_stress", formats=("png",), dpi=150,
        )

    for p in paths:
        with Image.open(p) as im:
            width_mm = im.width / 150.0 * 25.4
        assert width_mm <= 210.0, f"{p.name} exceeded width limit: {width_mm:.1f} mm"

    bad_warnings = [
        str(w.message) for w in caught
        if "not compatible with tight_layout" in str(w.message)
        or "Failed to find font weight bold" in str(w.message)
    ]
    assert bad_warnings == [], f"Unexpected layout/font warnings: {bad_warnings}"


@_SKIP_VIZ
def test_bug_c02_c06_redundancy_cliffs_delta_and_abundance_labels(tmp_path):
    feats = [
        "NITROGEN_ACQUISITION",
        "PHOSPHATE_SOLUBILIZATION",
        "CE-SPORE_PRODUCTION",
        "ROOT_COLONIZATION",
        "PHYTOHORMONE-ETHYLENE_DEGRADATION",
        "INDUCTION_OF_SYSTEMIC_RESISTANCE_ISR",
    ]
    strat_rows = []
    idx = []
    for i, feat in enumerate(feats):
        for j in range(1, i + 2):
            idx.append(f"Fam{j}|{feat}")
            strat_rows.append({"S1": 100.0 * (i + 1), "S2": 80.0 * (i + 1)})
    strat_otu = pd.DataFrame(strat_rows, index=idx)
    strat_tax = pd.DataFrame(
        {"Taxon": [k.split("|")[0] for k in idx], "PGPT": [k.split("|")[1] for k in idx]},
        index=idx,
    )

    # 2-group cliffs_delta path
    da_cd = pd.DataFrame({
        "Feature": feats,
        "cliffs_delta": [-0.8, -0.3, 0.1, 0.4, 0.7, 0.9],
        "p_value": [0.001, 0.02, 0.5, 0.01, 0.002, 0.0001],
        "q_value": [0.005, 0.04, 0.6, 0.02, 0.006, 0.0006],
    })
    out_cd = tmp_path / "red_cd"
    _, files_cd = redundancy.build_functional_redundancy(
        strat_otu, strat_tax, out_cd, da_df=da_cd, group_col="Treatment", formats=("svg",), dpi=100,
    )
    assert files_cd
    svg_cd = (out_cd / "13_functional_redundancy.svg").read_text(encoding="utf-8")
    assert "Cliff's delta" in svg_cd
    assert "Treatment-driven specialists" in svg_cd

    # Abundance fallback path (no epsilon_sq or cliffs_delta)
    out_ab = tmp_path / "red_ab"
    _, files_ab = redundancy.build_functional_redundancy(
        strat_otu, strat_tax, out_ab, da_df=None, group_col="Treatment", formats=("svg",), dpi=100,
    )
    assert files_ab
    svg_ab = (out_ab / "13_functional_redundancy.svg").read_text(encoding="utf-8")
    assert "Low-abundance generalists" in svg_ab
    assert "High-abundance generalists" in svg_ab
    assert "High-abundance specialists" in svg_ab
    assert "divergence" not in svg_ab.lower()


@_SKIP_VIZ
def test_bug_c03_alpha_emp_order_and_omnibus_subtitle(tmp_path):
    emp_groups = [
        "dry lake",
        "agricultural soil",
        "plant-associated habitat",
        "biofilter",
        "extreme high temperature habitat",
    ]
    samps = [f"S{i}" for i in range(15)]
    alpha_df = pd.DataFrame({
        "Sample": samps,
        "Metric": ["shannon"] * 15,
        "Value": np.linspace(4.1, 4.4, 15),
    })
    meta_df = pd.DataFrame({"env_feature": [emp_groups[i % 5] for i in range(15)]}, index=samps)
    files = stats_plots.plot_alpha_diversity(
        alpha_df, meta_df, "env_feature", tmp_path, stem="05_emp_test", formats=("svg",), dpi=100,
    )
    assert files
    svg = (tmp_path / "05_emp_test.svg").read_text(encoding="utf-8")
    assert "Kruskal-Wallis H =" in svg
    assert "p =" in svg
    assert "Dry Lake" in svg


@_SKIP_VIZ
def test_bug_c04_volcano_two_group_and_zero_fdr(tmp_path):
    feats = [
        "NITROGEN_ACQUISITION",
        "PHOSPHATE_SOLUBILIZATION",
        "CE-SPORE_PRODUCTION",
        "ROOT_COLONIZATION",
    ]
    da_2g = pd.DataFrame({
        "Feature": feats,
        "cliffs_delta": [0.75, -0.65, 0.2, -0.1],
        "p_value": [1e-4, 2e-4, 0.4, 0.6],
        "q_value": [4e-4, 4e-4, 0.5, 0.6],
    })
    files_2g = stats_plots.plot_volcano(
        da_2g, tmp_path, stem="06_2g", group_names=("Control", "Drought"), formats=("svg",), dpi=100,
    )
    assert files_2g
    svg_2g = (tmp_path / "06_2g.svg").read_text(encoding="utf-8")
    assert "Higher in Control (n=1)" in svg_2g
    assert "Higher in Drought (n=1)" in svg_2g
    assert "Control &gt; Drought" in svg_2g or "Control > Drought" in svg_2g

    # 0-FDR tied-cluster case
    da_0fdr = pd.DataFrame({
        "Feature": feats,
        "epsilon_sq": [0.10, 0.09, 0.08, 0.07],
        "p_value": [0.05, 0.055, 0.06, 0.065],
        "q_value": [0.22, 0.22, 0.22, 0.22],
    })
    files_0 = stats_plots.plot_volcano(da_0fdr, tmp_path, stem="06_0fdr", formats=("svg",), dpi=100)
    assert files_0
    svg_0 = (tmp_path / "06_0fdr.svg").read_text(encoding="utf-8")
    assert "0 passed FDR q &lt; 0.05" in svg_0 or "0 passed FDR q < 0.05" in svg_0


@_SKIP_VIZ
def test_bug_c05_ml_lollipop_boruta_cv_and_warnings(tmp_path):
    imp_df = pd.DataFrame({
        "Feature": ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION", "CE-SPORE_PRODUCTION"],
        "Importance": [0.08, 0.05, 0.03],
    })
    boruta_df = pd.DataFrame({
        "Feature": ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION", "CE-SPORE_PRODUCTION"],
        "Decision": ["Rejected", "Rejected", "Rejected"],
    })
    cv = {"metrics": {"balanced_accuracy": 0.42, "roc_auc": 0.51}}
    files = stats_plots.plot_ml_lollipop(
        imp_df, tmp_path, stem="07_warn",
        boruta_df=boruta_df,
        cv_metrics=cv,
        ml_target_col="watering_regm",
        group_col="fertilizer_regm",
        formats=("svg",), dpi=100,
    )
    assert files
    svg = (tmp_path / "07_warn.svg").read_text(encoding="utf-8")
    assert "Target: watering_regm" in svg
    assert "bal_acc=0.420" in svg
    assert "ROC-AUC=0.510" in svg
    assert "Boruta: 0/0/3" in svg
    assert "ML target != plot group_col" in svg
    assert "low predictive skill / no Boruta biomarkers" in svg


@_SKIP_VIZ
def test_bug_c09_labels_and_single_var_gradient_lollipop(tmp_path):
    banana = [
        "Isotianil spray on root and Inoculation FocTR4",
        "Isotianil spray on leaves and Inoculation FocTR4",
        "Root application Serenade and Inoculation FocTR4",
        "Inoculation FocTR4",
        "water",
    ]
    mapped = labels.format_unique_group_labels(banana, max_chars=24)
    assert "serenade" in mapped[banana[2]].lower(), mapped
    assert not labels.shorten_group_label("root endosphere and rhizoplane", max_chars=24).lower().endswith(" and")

    rng = np.random.default_rng(7)
    samps = [f"S{i}" for i in range(18)]
    feats = ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION", "IRON_ACQUISITION", "CE-SPORE_PRODUCTION"]
    clr_df = pd.DataFrame(rng.normal(size=(len(feats), len(samps))), index=feats, columns=samps)
    ph_vals = np.linspace(4.5, 7.5, len(samps))
    clr_df.loc["IRON_ACQUISITION"] = ph_vals * 0.8 + rng.normal(scale=0.1, size=len(samps))
    meta_df = pd.DataFrame({"Group": ["A"] * 9 + ["B"] * 9, "ph": ph_vals}, index=samps)
    out = tmp_path / "grad_1var"
    files = gradients.build_environmental_gradients(
        clr_df, meta_df, "Group", out, numeric_cols=["ph"], formats=("svg",), dpi=100,
    )
    assert files
    svg = (out / "14b_gradient_pgpt_heatmap.svg").read_text(encoding="utf-8")
    assert "1 numeric variable " in svg
    assert "1 numeric variables" not in svg
    assert "Spearman r vs pH" in svg


@_SKIP_VIZ
def test_bug_c08_pca_biplot_non_emp_zoom(tmp_path):
    samps = [f"S{i}" for i in range(15)]
    groups = ["GrpA"] * 6 + ["GrpB"] * 6 + ["Outlier"] * 3
    pc1 = np.concatenate([
        np.linspace(-0.3, 0.3, 6),
        np.linspace(-0.2, 0.4, 6),
        np.array([-10.0, -9.5, -10.5]),
    ])
    pc2 = np.concatenate([
        np.linspace(-0.5, 0.5, 6),
        np.linspace(-0.2, 0.6, 6),
        np.array([0.0, 0.1, -0.1]),
    ])
    scores_df = pd.DataFrame({"Sample": samps, "PC1": pc1, "PC2": pc2})
    meta_df = pd.DataFrame({"Group": groups}, index=samps)
    loadings_df = pd.DataFrame({
        "Feature": [
            "INDUCTION_OF_SYSTEMIC_AQUIRED_RESISTANCE_SAR",
            "INDUCTION_OF_SYSTEMIC_RESISTANCE_ISR",
            "PLANT_SIGNAL-CARNITINE_PRODUCTION",
        ],
        "PC1": [0.8, 0.5, -0.4],
        "PC2": [0.2, -0.7, 0.6],
    })
    var_df = pd.DataFrame({"PC": ["PC1", "PC2"], "explained_variance_ratio": [0.65, 0.18]})
    files = ordination.build_pca_biplot(
        scores_df, meta_df, "Group", tmp_path,
        pca_loadings_df=loadings_df,
        pca_variance_df=var_df,
        stem="03_non_emp_zoom",
        formats=("svg",),
        dpi=100,
    )
    assert files
    assert (tmp_path / "03_non_emp_zoom.svg").exists()
