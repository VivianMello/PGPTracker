"""Focused regression tests for T-01..T-03, I-01, and F-01..F-05."""

from __future__ import annotations

import gzip
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

from pgptracker.cli.cli import create_parser
from pgptracker.fetch.auditor import audit_bioproject
from pgptracker.fetch.ena_client import _infer_fastq_role
from pgptracker.fetch.formatter import build_local_dir_manifest, filter_runs
from pgptracker.inference.epa_placement import _select_best_row
from pgptracker.taxonomy.native_nb import (
    NativeNBClassifier,
    _TaxonNode,
    _iter_fasta,
    _write_native_cache_from_arrays,
    reverse_complement_dna,
)
from pgptracker.wrappers.qiime.classify import _resolve_preset_classifier


def test_t01_prefix_tree_mixed_depth_bounds() -> None:
    classes = [
        "d__Bacteria;p__A",
        "d__Bacteria;p__A;c__B",
        "d__Bacteria;p__A;c__C",
        "d__Bacteria;p__Z",
    ]
    tree = _TaxonNode.create_tree(classes, separator=";")
    assert tree.num_leaf_nodes == 4
    p_a = tree.children["d__Bacteria"].children["p__A"]
    assert p_a.num_leaf_nodes == 3
    assert p_a.slice_bounds == (0, 3)


def test_t02_both_orientation_prefers_assigned_and_disable_prob(tmp_path: Path) -> None:
    classes = ["d__Archaea;p__Eury", "d__Bacteria;p__Firm"]
    vec_params = {
        "analyzer": "char_wb",
        "ngram_range": (4, 4),
        "n_features": 32,
        "alternate_sign": False,
        "norm": None,
        "lowercase": False,
    }
    vec = HashingVectorizer(**vec_params)
    rc_target = reverse_complement_dna("GGGGAAAACCCC")
    x_rc = vec.transform([rc_target]).toarray()[0]
    x_fwd = vec.transform(["TTTTCCCCAAAA"]).toarray()[0]
    flp = np.full((2, 32), -10.0, dtype=np.float64)
    flp[0] = np.where(x_rc > 0, -0.2, -10.0)
    flp[1] = np.where(x_fwd > 0, -0.2, -10.0)
    flp -= np.log(np.exp(flp).sum(axis=1, keepdims=True))
    clp = np.zeros(2, dtype=np.float64)

    for mode, thr in [("sparse", 1.0), ("dense", 0.0)]:
        cdir = tmp_path / mode
        _write_native_cache_from_arrays(
            feature_log_prob=flp,
            class_log_prior=clp,
            classes=classes,
            vectorizer_params=vec_params,
            source_qza_sha256="0" * 64,
            source_qza_bytes=1,
            source_sklearn_version="1.5.0",
            cache_dir=cdir,
            sparse_threshold=thr,
        )
        with NativeNBClassifier(cdir) as clf:
            res_conf = clf.classify_records(
                ["s1"], ["GGGGAAAACCCC"], confidence=0.7, read_orientation="both"
            )
            assert res_conf[0][1] == "d__Archaea;p__Eury"

            res_dis = clf.classify_records(
                ["s1"], ["GGGGAAAACCCC"], confidence="disable", read_orientation="both"
            )
            assert res_dis[0][1] == "d__Archaea;p__Eury"
            assert res_dis[0][2] == -1.0


def test_t03_iter_fasta_gz_and_preset_download_timeout(tmp_path: Path) -> None:
    fa_gz = tmp_path / "reads.fasta.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        fh.write(">seq1\nACGT\nTGCA\n")
    assert list(_iter_fasta(fa_gz)) == [("seq1", "ACGTTGCA")]

    mock_resp = MagicMock()
    mock_resp.headers = {"content-length": "4"}
    mock_resp.iter_content.return_value = [b"data"]
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    cache_dir = tmp_path / "preset_cache"
    cache_dir.mkdir()
    with (
        patch("pgptracker.wrappers.qiime.classify._get_cache_dir", return_value=cache_dir),
        patch("pgptracker.wrappers.qiime.classify.requests.get", return_value=mock_resp) as m_get,
    ):
        out = _resolve_preset_classifier("full-length")
        assert out.is_file()
        assert m_get.call_args.kwargs.get("timeout") == (30, 120)


def test_i01_select_best_row_ignores_nan_first_row() -> None:
    rows = [[99, float("nan"), 0.5], [10, -25.0, 0.3], [12, -25.0, 0.4]]
    best = _select_best_row(rows, edge_col=0, lik_col=1)
    assert best == [12, -25.0, 0.4]


def test_f01_f02_sisgen_ena_and_reserved_biosample_cols(tmp_path: Path) -> None:
    ena_runs = [
        {
            "run_accession": "ERR100",
            "sample_accession": "SAMN100",
            "experiment_accession": "ERX100",
            "library_strategy": "AMPLICON",
            "library_source": "METAGENOMIC",
            "library_selection": "PCR",
            "library_layout": "PAIRED",
            "fastq_count": 2,
            "needs_sra_tools_fallback": False,
            "has_anomalous_fastq_count": False,
            "fastq_files": [],
            "scientific_name": "rhizosphere metagenome",
            "study_title": "Microbiome collected in Minas Gerais, Brasil",
            "total_fastq_bytes": 1000,
        }
    ]
    biosamples = {
        "SAMN100": {
            "#SampleID": "HIJACK",
            "sample_accession": "BAD_SAMN",
            "run_accession": "BAD_ERR",
            "host": "maize",
        }
    }
    audit_dir = tmp_path / "audit"
    res = audit_bioproject(
        "PRJNA999",
        ena_runs,
        {"biosamples": biosamples, "bioproject": {"title": "Generic title"}, "sra_runs": {}},
        audit_dir,
    )
    assert res["report"]["sisgen_review_required"] is True
    lines = (audit_dir / "metadata_clean.tsv").read_text(encoding="utf-8").splitlines()
    hdr = lines[0].split("\t")
    row = dict(zip(hdr, lines[1].split("\t")))
    assert row["#SampleID"] == "ERR100"
    assert row["sample_accession"] == "SAMN100"
    assert row["biosample_sample_accession"] == "BAD_SAMN"


def test_f03_local_dir_manifest_deduplicates_paired_and_single(tmp_path: Path) -> None:
    fdir = tmp_path / "fastqs"
    fdir.mkdir()
    for name in ["S1_R1.fastq.gz", "S1_R2.fastq.gz", "S1.fastq.gz", "S2.fastq.gz"]:
        (fdir / name).write_bytes(b"")
    out_dir = tmp_path / "out"
    build_local_dir_manifest(fdir, out_dir)
    rows = (out_dir / "pgptracker_manifest.tsv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3  # header + S1 + S2
    sids = [r.split("\t")[0] for r in rows[1:]]
    assert sids == ["S1", "S2"]


def test_f04_single_layout_role_before_r2_regex() -> None:
    assert _infer_fastq_role("Sample_2.fastq.gz", 0, 1, "SINGLE") == "single"
    assert _infer_fastq_role("Sample_2.fastq.gz", 1, 2, "PAIRED") == "R2"


def test_f05_filter_runs_max_samples_zero_and_cli_positive_int() -> None:
    runs = [{"run_accession": "ERR1", "assay_class": "16S_AMPLICON", "library_layout": "SINGLE"}]
    assert filter_runs(runs, max_samples=0) == []
    with pytest.raises(ValueError, match="non-negative"):
        filter_runs(runs, max_samples=-1)

    parser = create_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["fetch", "PRJNA1", "--max-samples", "0"])
