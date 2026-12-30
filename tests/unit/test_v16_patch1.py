"""
Targeted regression tests for V16-PATCH-1.

Covers:
1. Stage 1 organellar/non-prokaryotic filtering (default ON, --keep-organelles opt-out,
   all-organelle ValueError, summary counts/%, and exact mass conservation <= 1e-6).
2. Repeated CV (5x5 classification & regression, n_splits downscaling, metrics/metrics_std/
   n_repeats, and sample-row permutation invariance).
3. C01 leading-zero numeric sample IDs ('001', '002') in validator, statistics,
   clr_normalize, and clustering_ML.
4. C07a/b duplicate metadata sample IDs error in validator and ValueError in statistics
   and clustering_ML.
5. C11b zero 'ko:' columns ValueError in gen_ko_abun.
6. C02b literal '|' in stratified taxon names with keep_feature_cols_separate=True.
7. C05 all-zero sample warning and None encoding for simpson and pielou_e in diversity.
8. UX-01 wide pgptracker_alpha_diversity_mqc.tsv (1 row per sample, 4 metric columns).
9. F1-F7 fetch/ fixes with mocked HTTP responses.
10. CLI flags & choices (setup default pgptracker-phylo.yml vs --legacy-picrust2,
    process --keep-organelles/--keep-unclassified, stratify --pgpt-level choices,
    analysis --input-format choices).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest
import requests

from pgptracker.cli.cli import create_parser, setup_command
from pgptracker.fetch.auditor import (
    ASSAY_16S,
    ASSAY_ITS,
    ASSAY_OTHER_AMPLICON,
    audit_bioproject,
    classify_run,
)
from pgptracker.fetch.ena_client import ENA_FIELDS
from pgptracker.fetch.formatter import download_fastq_file, filter_runs
from pgptracker.fetch.ncbi_client import (
    NCBIClient,
    extract_region_hints,
    parse_ena_sample_xml,
)
from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline
from pgptracker.stage1_processing.merge_tax_abun import merge_taxonomy_to_table
from pgptracker.stage1_processing.organelle_filter import classify_organelle_taxon
from pgptracker.stage1_processing.strat_pgpt import generate_stratified_analysis
from pgptracker.stage1_processing.unstrat_pgpt import generate_unstratified_pgpt
from pgptracker.stage2_analysis.clr_normalize import apply_clr
from pgptracker.stage2_analysis.clustering_ML import evaluate_cv_metrics
from pgptracker.stage2_analysis.diversity import calculate_alpha_diversity
from pgptracker.stage2_analysis.report_html import export_multiqc_tables
from pgptracker.stage2_analysis.statistics import _prepare_stats_matrix
from pgptracker.utils.validator import compute_file_md5, validate_dataset


def _write_tsv_gz(df: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        df.write_csv(fh, separator="\t")
    return path


# ---------------------------------------------------------------------------
# 1. Stage 1 organelle filtering + mass conservation
# ---------------------------------------------------------------------------

def test_classify_organelle_taxon_priority_and_boundaries():
    assert classify_organelle_taxon("d__Bacteria; p__Proteobacteria; o__Mitochondria") == "Mitochondria"
    assert classify_organelle_taxon("d__Eukaryota; p__Streptophyta; c__Chloroplast; f__Mitochondria") == "Mitochondria"
    assert classify_organelle_taxon("d__Bacteria; c__Cyanobacteriia; o__Chloroplast") == "Chloroplast"
    assert classify_organelle_taxon("d__Eukaryota; p__Ascomycota") == "Eukaryota"
    assert classify_organelle_taxon("d__Bacteria; p__Firmicutes; g__Bacillus") is None
    assert classify_organelle_taxon("d__Bacteria; g__Chloroplastlike") is None
    assert classify_organelle_taxon(None) is None


def test_stage1_organelle_filter_default_on_opt_out_and_mass_conservation(tmp_path: Path):
    table_df = pl.DataFrame({
        "#OTU ID": ["A1", "A2", "A3", "A4", "A5"],
        "S1": [10.0, 20.0, 30.0, 40.0, 50.0],
        "S2": [5.0, 10.0, 0.0, 15.0, 20.0],
    })
    marker_df = pl.DataFrame({
        "sequence": ["A1", "A2", "A3", "A4", "A5"],
        "16S_rRNA_Count": [1.0, 1.0, 1.0, 1.0, 1.0],
        "metadata_NSTI": [0.1, 0.1, 0.1, 0.1, 0.1],
    })
    ko_df = pl.DataFrame({
        "sequence": ["A1", "A2", "A3", "A4", "A5"],
        "ko:K001": [2.0, 1.0, 3.0, 4.0, 5.0],
        "ko:K002": [1.0, 2.0, 1.0, 2.0, 1.0],
        "metadata_NSTI": [0.1, 0.1, 0.1, 0.1, 0.1],
    })
    tax_df = pl.DataFrame({
        "Feature ID": ["A1", "A2", "A3", "A4", "A5"],
        "Taxon": [
            "d__Bacteria; p__Firmicutes; g__Bacillus",
            "d__Bacteria; p__Proteobacteria",
            "d__Bacteria; p__Proteobacteria; f__Mitochondria",
            "d__Bacteria; p__Cyanobacteria; o__Chloroplast",
            "d__Eukaryota; p__Fungi",
        ],
    })
    pathways_mock = pl.DataFrame({
        "KO": ["ko:K001", "ko:K002"],
        "Lv3": ["PGPT_ALPHA", "PGPT_BETA"],
    })

    table_path = tmp_path / "table.tsv"
    marker_path = _write_tsv_gz(marker_df, tmp_path / "marker.tsv.gz")
    ko_path = _write_tsv_gz(ko_df, tmp_path / "KO_predicted.tsv.gz")
    tax_path = tmp_path / "taxonomy.tsv"
    table_df.write_csv(table_path, separator="\t")
    tax_df.write_csv(tax_path, separator="\t")

    # Default ON: excludes Mitochondria (A3), Chloroplast (A4), Eukaryota (A5)
    out_filt = tmp_path / "run_filtered"
    res = run_metagenome_pipeline(
        table_path=table_path,
        marker_path=marker_path,
        ko_predicted_path=ko_path,
        output_dir=out_filt,
        max_nsti=1.7,
        taxonomy_tsv=tax_path,
        keep_organelles=False,
    )
    summary = res["organelle_filter_summary"]
    assert summary["enabled"] is True
    assert summary["total_asvs_before"] == 5
    assert summary["total_asvs_after"] == 2
    assert summary["total_asvs_removed"] == 3
    assert summary["by_category"]["Mitochondria"]["asv_count"] == 1
    assert summary["by_category"]["Chloroplast"]["asv_count"] == 1
    assert summary["by_category"]["Eukaryota"]["asv_count"] == 1
    # Total reads = 200 (A1=15, A2=30, A3=30, A4=55, A5=70) -> removed = 155 (77.5%)
    assert abs(summary["total_norm_abundance_removed_pct"] - 77.5) < 1e-4
    assert (out_filt / "organelle_filter_summary.json").exists()

    merged_path = merge_taxonomy_to_table(
        seqtab_norm_gz=res["seqtab_norm"],
        taxonomy_tsv=tax_path,
        output_dir=out_filt,
        keep_organelles=False,
        write_organelle_summary=False,
    )
    df_merged = pl.read_csv(merged_path, separator="\t")
    assert set(df_merged["OTU/ASV_ID"].to_list()) == {"A1", "A2"}

    with patch("pgptracker.stage1_processing.unstrat_pgpt.load_pathways_db", return_value=pathways_mock), \
         patch("pgptracker.stage1_processing.strat_pgpt.load_pathways_db", return_value=pathways_mock):
        unstrat_path = generate_unstratified_pgpt(res["pred_metagenome_unstrat"], out_filt, "Lv3")
        strat_path = generate_stratified_analysis(
            merged_table_path=merged_path,
            ko_predicted_path=ko_path,
            output_dir=out_filt,
            taxonomic_level="Genus",
            pgpt_level="Lv3",
            keep_unclassified=True,
        )

    df_unstrat = pl.read_csv(unstrat_path, separator="\t")
    df_strat = pl.read_csv(strat_path, separator="\t")
    strat_sums = df_strat.group_by(["Lv3", "Sample"]).agg(pl.col("Total_PGPT_Abundance").sum())
    unstrat_long = df_unstrat.unpivot(index="Lv3", variable_name="Sample", value_name="Unstrat")
    joined = unstrat_long.join(strat_sums, on=["Lv3", "Sample"], how="full", coalesce=True).fill_null(0.0)
    max_err = float((joined["Unstrat"] - joined["Total_PGPT_Abundance"]).abs().max())
    assert max_err <= 1e-6

    # Opt-out: --keep-organelles retains all 5 ASVs
    out_keep = tmp_path / "run_keep"
    res_keep = run_metagenome_pipeline(
        table_path=table_path,
        marker_path=marker_path,
        ko_predicted_path=ko_path,
        output_dir=out_keep,
        max_nsti=1.7,
        taxonomy_tsv=tax_path,
        keep_organelles=True,
    )
    assert res_keep["organelle_filter_summary"]["enabled"] is False
    assert res_keep["organelle_filter_summary"]["total_asvs_removed"] == 0
    assert res_keep["organelle_filter_summary"]["total_asvs_after"] == 5
    assert res_keep["organelle_filter_summary"]["detected_by_category"]["Mitochondria"]["asv_count"] == 1


def test_stage1_organelle_filter_all_removed_raises(tmp_path: Path):
    table_path = tmp_path / "t.tsv"
    tax_path = tmp_path / "tax.tsv"
    pl.DataFrame({"#OTU ID": ["A1"], "S1": [10.0]}).write_csv(table_path, separator="\t")
    pl.DataFrame({"Feature ID": ["A1"], "Taxon": ["d__Eukaryota; p__Fungi"]}).write_csv(tax_path, separator="\t")
    marker_path = _write_tsv_gz(
        pl.DataFrame({"sequence": ["A1"], "16S_rRNA_Count": [1.0], "metadata_NSTI": [0.1]}),
        tmp_path / "m.tsv.gz",
    )
    ko_path = _write_tsv_gz(
        pl.DataFrame({"sequence": ["A1"], "ko:K001": [1.0], "metadata_NSTI": [0.1]}),
        tmp_path / "k.tsv.gz",
    )
    with pytest.raises(ValueError, match="--keep-organelles"):
        run_metagenome_pipeline(
            table_path=table_path,
            marker_path=marker_path,
            ko_predicted_path=ko_path,
            output_dir=tmp_path / "out",
            taxonomy_tsv=tax_path,
            keep_organelles=False,
        )


# ---------------------------------------------------------------------------
# 2. Repeated CV + Permutation Invariance
# ---------------------------------------------------------------------------

def test_evaluate_cv_metrics_repeated_and_permutation_invariant():
    rng = np.random.default_rng(7)
    n = 20
    samples = [f"S{i:02d}" for i in range(n)]
    x1 = rng.normal(loc=np.repeat([-2.0, 2.0], n // 2), scale=0.6)
    x2 = rng.normal(size=n)
    y_cls = ["A"] * (n // 2) + ["B"] * (n // 2)
    y_reg = 2.0 * x1 - 0.5 * x2 + rng.normal(scale=0.1, size=n)

    df_clr = pl.DataFrame({"Sample": samples, "f1": x1, "f2": x2})
    meta = pl.DataFrame({"Sample": samples, "Group": y_cls, "Target": y_reg})

    perm = rng.permutation(n)
    df_clr_perm = df_clr[perm.tolist()]
    meta_perm = meta[rng.permutation(n).tolist()]

    cls_res1 = evaluate_cv_metrics(df_clr, meta, "Sample", "Group", "classification", n_splits=5, n_repeats=5, n_jobs=1, n_estimators=50)
    cls_res2 = evaluate_cv_metrics(df_clr_perm, meta_perm, "Sample", "Group", "classification", n_splits=5, n_repeats=5, n_jobs=1, n_estimators=50)
    assert cls_res1["cv_strategy"] == "RepeatedStratifiedKFold"
    assert cls_res1["n_repeats"] == 5
    assert cls_res1["n_splits_used"] == 5
    assert len(cls_res1["repeat_metrics"]["balanced_accuracy"]) == 5
    for k in ("balanced_accuracy", "f1_macro", "roc_auc", "auprc"):
        assert k in cls_res1["metrics"]
        assert k in cls_res1["metrics_std"]
        assert cls_res1["metrics"][k] == pytest.approx(cls_res2["metrics"][k])
        assert cls_res1["metrics_std"][k] == pytest.approx(cls_res2["metrics_std"][k])

    # Downscaling when min class < 5 (3 samples per class)
    df_small = df_clr.filter(pl.col("Sample").is_in(["S00", "S01", "S02", "S10", "S11", "S12"]))
    meta_small = meta.filter(pl.col("Sample").is_in(["S00", "S01", "S02", "S10", "S11", "S12"]))
    small_res = evaluate_cv_metrics(df_small, meta_small, "Sample", "Group", "classification", n_splits=5, n_repeats=2, n_jobs=1, n_estimators=50)
    assert small_res["n_splits_used"] == 3
    assert small_res["n_repeats"] == 2

    reg_res1 = evaluate_cv_metrics(df_clr, meta, "Sample", "Target", "regression", n_splits=5, n_repeats=5, n_jobs=1, n_estimators=50)
    reg_res2 = evaluate_cv_metrics(df_clr_perm, meta_perm, "Sample", "Target", "regression", n_splits=5, n_repeats=5, n_jobs=1, n_estimators=50)
    assert reg_res1["cv_strategy"] == "RepeatedKFold"
    assert reg_res1["n_repeats"] == 5
    assert len(reg_res1["repeat_metrics"]["r2"]) == 5
    for k in ("r2", "rmse", "mae"):
        assert k in reg_res1["metrics"]
        assert k in reg_res1["metrics_std"]
        assert reg_res1["metrics"][k] == pytest.approx(reg_res2["metrics"][k])


# ---------------------------------------------------------------------------
# 3 & 4. C01 leading-zero IDs and C07a/b duplicate metadata IDs
# ---------------------------------------------------------------------------

def test_leading_zero_sample_ids_c01(tmp_path: Path):
    tbl_path = tmp_path / "wide_nd.tsv"
    meta_path = tmp_path / "meta.tsv"
    tbl_path.write_text("Sample\tF1\tF2\n001\t10\t20\n002\t30\t40\n", encoding="utf-8")
    meta_path.write_text("#SampleID\tGroup\n001\tA\n002\tB\n", encoding="utf-8")

    report = validate_dataset(
        input_table=tbl_path,
        metadata=meta_path,
        input_format="wide",
        orientation="N_D",
        group_col="Group",
    )
    assert not report.errors

    clr_out = apply_clr(
        input_path=tbl_path,
        input_format="wide",
        output_dir=tmp_path / "clr",
        base_name="lz",
        wide_orientation="N_D",
        wide_id_col="Sample",
    )
    df_clr = pl.read_csv(clr_out["clr_wide_N_D"], separator="\t", schema_overrides={"Sample": pl.String})
    assert df_clr["Sample"].to_list() == ["001", "002"]

    df_meta = pl.DataFrame({"Sample": [1, 2], "Group": ["A", "B"]})
    # String "001" vs int 1 must NOT silently collide; matching String "001" joins cleanly
    df_meta_str = pl.DataFrame({"Sample": ["001", "002"], "Group": ["A", "B"]})
    X, groups, _ = _prepare_stats_matrix(df_clr, df_meta_str, "Sample", "Group")
    assert X.shape == (2, 2)
    assert list(groups) == ["A", "B"]
    with pytest.raises(ValueError, match="No samples matched"):
        _prepare_stats_matrix(df_clr, df_meta, "Sample", "Group")


def test_duplicate_metadata_ids_c07(tmp_path: Path):
    tbl_path = tmp_path / "tbl.tsv"
    meta_path = tmp_path / "meta_dup.tsv"
    tbl_path.write_text("Feature\tS1\tS2\nF1\t10\t20\n", encoding="utf-8")
    meta_path.write_text("#SampleID\tGroup\nS1\tA\nS1\tB\nS2\tB\n", encoding="utf-8")

    report = validate_dataset(input_table=tbl_path, metadata=meta_path, input_format="wide", orientation="D_N")
    assert any("duplicate sample ID" in e for e in report.errors)

    df_wide = pl.DataFrame({"Sample": ["S1", "S2"], "F1": [1.0, 2.0], "F2": [3.0, 4.0]})
    df_dup_meta = pl.DataFrame({"Sample": ["S1", "S1", "S2"], "Group": ["A", "B", "B"]})
    with pytest.raises(ValueError, match="Duplicate sample IDs"):
        _prepare_stats_matrix(df_wide, df_dup_meta, "Sample", "Group")
    with pytest.raises(ValueError, match="Duplicate sample IDs"):
        evaluate_cv_metrics(df_wide, df_dup_meta, "Sample", "Group", "classification", n_jobs=1)


# ---------------------------------------------------------------------------
# 5. C11b zero ko: columns
# ---------------------------------------------------------------------------

def test_zero_ko_columns_raises_c11b(tmp_path: Path):
    table_path = tmp_path / "t.tsv"
    pl.DataFrame({"#OTU ID": ["A1"], "S1": [5.0]}).write_csv(table_path, separator="\t")
    marker_path = _write_tsv_gz(
        pl.DataFrame({"sequence": ["A1"], "16S_rRNA_Count": [1.0], "metadata_NSTI": [0.1]}),
        tmp_path / "m.tsv.gz",
    )
    ko_path = _write_tsv_gz(
        pl.DataFrame({"sequence": ["A1"], "EC:1.1.1.1": [2.0], "metadata_NSTI": [0.1]}),
        tmp_path / "k.tsv.gz",
    )
    with pytest.raises(ValueError, match="Zero KO columns"):
        run_metagenome_pipeline(table_path, marker_path, ko_path, tmp_path / "out")


# ---------------------------------------------------------------------------
# 6. C02b literal '|' in stratified taxon names
# ---------------------------------------------------------------------------

def test_clr_literal_pipe_in_stratified_taxon_c02b(tmp_path: Path):
    in_path = tmp_path / "strat_pipe.tsv"
    pl.DataFrame({
        "Genus": ["Bacillus|sp", "Bacillus|sp", "Rhizobium", "Rhizobium"],
        "Lv3": ["PGPT_A", "PGPT_B", "PGPT_A", "PGPT_B"],
        "Sample": ["S1", "S1", "S2", "S2"],
        "Total_PGPT_Abundance": [10.0, 5.0, 8.0, 4.0],
    }).write_csv(in_path, separator="\t")

    outputs = apply_clr(
        input_path=in_path,
        input_format="long",
        output_dir=tmp_path / "out",
        base_name="pipe",
        keep_feature_cols_separate=True,
    )
    df_split = pl.read_csv(outputs["clr_wide_D_N_split"], separator="\t")
    assert "Feature_Level_1" in df_split.columns
    assert "Feature_Level_2" in df_split.columns
    assert "Bacillus_sp" in df_split["Feature_Level_1"].to_list()


# ---------------------------------------------------------------------------
# 7. C05 all-zero samples in alpha diversity
# ---------------------------------------------------------------------------

def test_alpha_diversity_all_zero_sample_c05(caplog):
    df_raw = pl.DataFrame({
        "Sample": ["S_ok", "S_zero"],
        "F1": [10.0, 0.0],
        "F2": [10.0, 0.0],
    })
    with caplog.at_level(logging.WARNING, logger="pgptracker.stage2_analysis.diversity"):
        res = calculate_alpha_diversity(df_raw, "Sample", ["observed_features", "shannon", "simpson", "pielou_e"])
    assert any("all-zero sample" in r.message for r in caplog.records)
    zero_simpson = res.filter((pl.col("Sample") == "S_zero") & (pl.col("Metric") == "simpson"))["Value"].to_list()[0]
    zero_pielou = res.filter((pl.col("Sample") == "S_zero") & (pl.col("Metric") == "pielou_e"))["Value"].to_list()[0]
    assert zero_simpson is None
    assert zero_pielou is None


# ---------------------------------------------------------------------------
# 8. UX-01 MultiQC wide alpha diversity table
# ---------------------------------------------------------------------------

def test_multiqc_alpha_diversity_wide_ux01(tmp_path: Path):
    div_dir = tmp_path / "diversity"
    div_dir.mkdir(parents=True)
    pl.DataFrame({
        "Sample": ["S2", "S1", "S2", "S1", "S2", "S1", "S2", "S1"],
        "Metric": ["observed_features", "observed_features", "shannon", "shannon", "pielou_e", "pielou_e", "simpson", "simpson"],
        "Value": [10.0, 8.0, 2.5, 2.1, 0.8, 0.7, 0.75, 0.65],
    }).write_csv(div_dir / "alpha_diversity.tsv", separator="\t")

    exported = export_multiqc_tables(tmp_path)
    alpha_mqc = tmp_path / "multiqc" / "pgptracker_alpha_diversity_mqc.tsv"
    assert alpha_mqc in exported
    lines = [ln for ln in alpha_mqc.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    df_out = pl.read_csv("\n".join(lines).encode("utf-8"), separator="\t")
    assert df_out.columns == ["Sample", "observed_features", "shannon", "pielou_e", "simpson"]
    assert df_out["Sample"].to_list() == ["S1", "S2"]
    assert df_out.height == 2


# ---------------------------------------------------------------------------
# 9. Fetch fixes (F1-F7)
# ---------------------------------------------------------------------------

def test_fetch_regex_and_classification_f1_to_f5(tmp_path: Path, caplog):
    # F4: ENA fallback fields
    for field in ("experiment_title", "library_name", "sample_title", "sample_alias", "study_title"):
        assert field in ENA_FIELDS

    # F2/F3: fungal primers & glued tokens, zero false positive on English "its"
    assert "ITS" not in extract_region_hints("Study of soil and its microbiome community")
    assert "ITS" not in extract_region_hints("Analysis of soil kits and splits1")
    for token in ("ITS1F", "ITS3", "ITS4", "fITS7", "gITS7", "S12_ITS1", "RootITS2", "ITS1seq"):
        assert "ITS" in extract_region_hints(token), f"Failed to detect ITS in {token}"

    # F5: expanded 16S primers/regions
    for token in ("799F/1193R", "1175R", "V5-V7", "V5-V6", "338F/907R", "1492R"):
        hints = extract_region_hints(token)
        assert any(h in ("16S", "V5-V7", "V5-V6") for h in hints), f"Failed to detect 16S in {token}: {hints}"

    # F1: mixed project hints must not override explicit run-level marker evidence
    run_16s = {"library_strategy": "AMPLICON", "experiment_title": "16S 515F/806R amplicon"}
    assay, _ = classify_run(run_16s, project_hints=["16S", "ITS"])
    assert assay == ASSAY_16S

    run_its = {"library_strategy": "AMPLICON", "library_name": "Sample1_fITS7_ITS4"}
    assay_its, _ = classify_run(run_its, project_hints=["16S", "ITS"])
    assert assay_its == ASSAY_ITS

    # F5: silent AMPLICON/PCR run tracked and warned in audit + filter_runs
    silent_run = {
        "run_accession": "ERR999",
        "sample_accession": "SAMEA1",
        "experiment_accession": "ERX1",
        "library_strategy": "AMPLICON",
        "library_source": "METAGENOMIC",
        "library_selection": "PCR",
        "library_layout": "PAIRED",
        "fastq_files": [],
        "fastq_count": 0,
        "total_fastq_bytes": 0,
        "has_anomalous_fastq_count": False,
        "needs_sra_tools_fallback": True,
        "scientific_name": "soil metagenome",
    }
    audit_res = audit_bioproject("PRJEB12345", [silent_run], {"project_region_hints": ["16S", "ITS"]}, tmp_path)
    assert audit_res["report"]["silent_amplicon_runs"] == ["ERR999"]
    assert any("lack marker/region metadata" in w for w in audit_res["report"]["warnings"])
    assert audit_res["enriched_runs"][0]["assay_class"] == ASSAY_OTHER_AMPLICON

    with caplog.at_level(logging.WARNING, logger="pgptracker.fetch.formatter"):
        selected = filter_runs(audit_res["enriched_runs"], assay="16S")
    assert selected == []
    assert any("excluded 1 AMPLICON/PCR run" in r.message for r in caplog.records)


def test_fetch_partial_biosample_and_ena_xml_fallback_f6(tmp_path: Path):
    bp_xml = "<PackageSet><Project><ProjectDescr><Title>Test</Title></ProjectDescr></Project></PackageSet>"
    ncbi_bs_xml = """
    <BioSampleSet>
      <BioSample accession="SAMN1">
        <Ids><Id>SAMN1</Id></Ids>
        <Attributes><Attribute attribute_name="env_biome">soil</Attribute></Attributes>
      </BioSample>
    </BioSampleSet>
    """
    ena_sample_xml = """
    <SAMPLE_SET>
      <SAMPLE accession="SAMEA2">
        <IDENTIFIERS><PRIMARY_ID>SAMEA2</PRIMARY_ID></IDENTIFIERS>
        <TITLE>European soil sample</TITLE>
        <SAMPLE_NAME><SCIENTIFIC_NAME>soil metagenome</SCIENTIFIC_NAME></SAMPLE_NAME>
        <SAMPLE_ATTRIBUTES>
          <SAMPLE_ATTRIBUTE><TAG>target_gene</TAG><VALUE>16S rRNA</VALUE></SAMPLE_ATTRIBUTE>
        </SAMPLE_ATTRIBUTES>
      </SAMPLE>
    </SAMPLE_SET>
    """
    parsed_ena = parse_ena_sample_xml(ena_sample_xml)
    assert parsed_ena["SAMEA2"]["target_gene"] == "16S rRNA"
    assert "16S" in parsed_ena["SAMEA2"]["_region_hints"]

    mock_session = MagicMock(spec=requests.Session)

    def _fake_get(url, params=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        if "esearch.fcgi" in url:
            db = params["db"]
            term = params["term"]
            if db == "bioproject":
                resp.text = json.dumps({"esearchresult": {"idlist": ["1"], "count": "1"}})
            elif db == "sra":
                resp.text = json.dumps({"esearchresult": {"idlist": [], "count": "0"}})
            elif db == "biosample" and "BioProject" in term:
                resp.text = json.dumps({"esearchresult": {"idlist": ["10"], "count": "1"}})
            else:
                # Missing SAMEA2 not found in NCBI BioSample
                resp.text = json.dumps({"esearchresult": {"idlist": [], "count": "0"}})
        elif "esummary.fcgi" in url:
            resp.text = json.dumps({"result": {"1": {"project_title": "Test"}}})
        elif "efetch.fcgi" in url:
            resp.text = bp_xml if params["db"] == "bioproject" else ncbi_bs_xml
        elif "ena/browser/api/xml" in url:
            assert "SAMEA2" in url
            resp.text = ena_sample_xml
        else:
            raise AssertionError(f"Unexpected URL: {url}")
        return resp

    mock_session.get.side_effect = _fake_get
    client = NCBIClient(session=mock_session, no_cache=True, sleep_fn=lambda _: None)
    meta = client.fetch_project_metadata("PRJEB12345", sample_accessions=["SAMN1", "SAMEA2"])
    assert "SAMN1" in meta["biosamples"]
    assert "SAMEA2" in meta["biosamples"]
    assert meta["biosamples"]["SAMEA2"]["target_gene"] == "16S rRNA"


def test_fetch_download_http_416_recovers_f7(tmp_path: Path):
    dest = tmp_path / "reads.fastq.gz"
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(b"stale_partial_bytes_longer_than_file")
    payload = b"fresh_fastq_bytes"
    tmp_check = tmp_path / "check.bin"
    tmp_check.write_bytes(payload)
    expected_md5 = compute_file_md5(tmp_check)

    calls = []

    class _FakeResp:
        def __init__(self, status_code: int, body: bytes = b""):
            self.status_code = status_code
            self._body = body
            self.headers = {"content-length": str(len(body))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size=65536):
            yield self._body

    def _fake_get(url, stream=True, headers=None, timeout=None):
        calls.append(dict(headers or {}))
        if len(calls) == 1:
            return _FakeResp(416)
        return _FakeResp(200, payload)

    mock_session = MagicMock(spec=requests.Session)
    mock_session.get.side_effect = _fake_get

    rec = download_fastq_file(
        url="https://ftp.sra.ebi.ac.uk/vol1/reads.fastq.gz",
        dest_path=dest,
        expected_md5=expected_md5,
        session=mock_session,
        max_retries=1,
        sleep_fn=lambda _: None,
    )
    assert len(calls) == 2
    assert "Range" in calls[0]
    assert "Range" not in calls[1]
    assert rec["status"] == "downloaded"
    assert rec["md5_verified"] is True
    assert dest.read_bytes() == payload
    assert not part.exists()


# ---------------------------------------------------------------------------
# 10. CLI flags and choices
# ---------------------------------------------------------------------------

def test_cli_setup_and_flag_choices():
    parser = create_parser()
    args_proc = parser.parse_args([
        "process", "--rep-seqs", "a.qza", "--feature-table", "b.qza",
        "--keep-organelles", "--keep-unclassified",
    ])
    assert args_proc.keep_organelles is True
    assert args_proc.keep_unclassified is True

    args_strat = parser.parse_args([
        "stratify", "-i", "m.tsv", "-k", "k.tsv.gz", "--pgpt-level", "Lv4",
    ])
    assert args_strat.pgpt_level == "Lv4"
    with pytest.raises(SystemExit):
        parser.parse_args(["stratify", "-i", "m.tsv", "-k", "k.tsv.gz", "--pgpt-level", "Lv9"])

    args_ana = parser.parse_args([
        "analysis", "-i", "t.tsv", "-m", "m.tsv", "--group-col", "G", "--input-format", "stratified",
    ])
    assert args_ana.input_format == "stratified"
    with pytest.raises(SystemExit):
        parser.parse_args(["analysis", "-i", "t.tsv", "-m", "m.tsv", "--group-col", "G", "--input-format", "badfmt"])

    # setup defaults to pgptracker-phylo.yml, legacy picrust2.yml opt-in only
    with patch("pgptracker.cli.cli.check_environment_exists", return_value=False), \
         patch("pgptracker.cli.cli.subprocess.run") as mock_run:
        rc = setup_command(argparse.Namespace(force=False, legacy_picrust2=False))
        assert rc == 0
        ymls = [Path(c.args[0][-1]).name for c in mock_run.call_args_list]
        assert ymls == ["qiime2-amplicon-2025.10.yml", "pgptracker-phylo.yml"]

        mock_run.reset_mock()
        rc2 = setup_command(argparse.Namespace(force=False, legacy_picrust2=True))
        assert rc2 == 0
        ymls2 = [Path(c.args[0][-1]).name for c in mock_run.call_args_list]
        assert ymls2 == ["qiime2-amplicon-2025.10.yml", "pgptracker-phylo.yml", "picrust2.yml"]


def test_load_organelle_map_preserves_leading_zero_asv_ids(tmp_path):
    """Regression test for BUG-ST1-015: leading-zero ASV IDs survive organelle_filter scan."""
    from pgptracker.stage1_processing.organelle_filter import load_organelle_map

    tax_path = tmp_path / "tax_leading_zero.tsv"
    lines = ["Feature ID\tTaxon\tConfidence"]
    for i in range(1, 106):
        taxon = "d__Bacteria;p__Bacillota"
        if i == 1:
            taxon = "d__Bacteria;o__Chloroplast"
        elif i == 105:
            taxon = "d__Bacteria;f__Mitochondria"
        lines.append(f"{i:04d}\t{taxon}\t0.99")
    tax_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    omap = load_organelle_map(tax_path)
    assert omap["0001"] == "Chloroplast"
    assert omap["0105"] == "Mitochondria"
    assert "1" not in omap
