"""
Contract, guardrail, manifest SHA-256, PATH-first execution, gen_ko_abun
edge-case, provenance, and CLI wiring unit tests for v1.6 inference.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
from pathlib import Path
import time

import polars as pl
import pytest

from pgptracker.cli.cli import create_parser
from pgptracker.inference import (
    FunctionalInferenceBackend,
    InferenceRequest,
    get_backend,
    list_backends,
)
from pgptracker.inference.manifest import (
    ManifestError,
    ManifestVerificationError,
    compute_file_sha256,
    load_and_verify_database,
    load_manifest,
)
from pgptracker.inference.provenance import (
    build_provenance,
    validate_provenance,
    write_provenance,
)
from pgptracker.inference.ram_guard import (
    MemoryBudgetError,
    TmpFilesystemError,
    detect_filesystem_type,
    plan_resources,
    resolve_tmp_dir,
)
from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline
from pgptracker.utils import env_manager


# ---------------------------------------------------------------------------
# 1. Backend protocol & registry
# ---------------------------------------------------------------------------

def test_backend_registry_and_protocol_compliance():
    assert "phylo16s_epang_pic" in list_backends()
    backend = get_backend("phylo16s_epang_pic")
    assert isinstance(backend, FunctionalInferenceBackend)
    caps = backend.capabilities
    assert caps.name == "phylo16s_epang_pic"
    assert caps.modality == "amplicon_16s"
    assert caps.produces_tree is True

    with pytest.raises(ValueError, match="Unknown functional inference backend"):
        get_backend("nonexistent_backend")


def test_inference_request_validation(tmp_path: Path):
    with pytest.raises(ValueError, match="min_align"):
        InferenceRequest(tmp_path / "a.fna", tmp_path / "out", min_align=1.5)
    with pytest.raises(ValueError, match="threads"):
        InferenceRequest(tmp_path / "a.fna", tmp_path / "out", threads=0)


# ---------------------------------------------------------------------------
# 2. External database manifest & SHA-256 verification (fail fast < 2s)
# ---------------------------------------------------------------------------

def _make_synthetic_db(db_dir: Path) -> Path:
    db_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "ref_msa": ("bac_ref.fna", b">R1\nACGT\n"),
        "ref_tree": ("bac_ref.tre", b"(R1:0.1,R2:0.1);\n"),
        "ref_hmm": ("bac_ref.hmm", b"HMMER3/f\n//\n"),
        "ref_model": ("bac_ref.model", b"GTR{1/1/1/1/1/1}\n"),
        "marker_traits": ("16S.txt.gz", gzip.compress(b"assembly\t16S_rRNA_Count\nR1\t2\n")),
        "ko_traits": ("ko.txt.gz", gzip.compress(b"assembly\tko:K00001\nR1\t1\n")),
    }
    dom_entry = {}
    for key, (fname, payload) in files.items():
        fpath = db_dir / fname
        fpath.write_bytes(payload)
        dom_entry[key] = {
            "path": fname,
            "sha256": compute_file_sha256(fpath),
            "bytes": len(payload),
        }

    manifest = {
        "schema_version": "1.0",
        "database_id": "test_bac_v1",
        "database_version": "2026-test",
        "domain_mode": "single_bacteria",
        "license_notice": "User-provided external reference database under upstream licenses.",
        "alignment_columns": 4,
        "hmm_match_states": 4,
        "domains": {"bacteria": dom_entry},
    }
    mpath = db_dir / "db_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


def test_manifest_sha256_valid_and_mismatch_fail_fast(tmp_path: Path):
    db_dir = tmp_path / "ext_db"
    _make_synthetic_db(db_dir)

    verified = load_and_verify_database(db_dir=db_dir)
    assert verified.manifest.database_id == "test_bac_v1"
    assert len(verified.verified_files_sha256) == 6

    # Same byte length, 1-byte tamper -> SHA-256 mismatch rejected in < 2s
    t0 = time.perf_counter()
    (db_dir / "bac_ref.fna").write_bytes(b">R1\nACGA\n")
    with pytest.raises(ManifestVerificationError, match="SHA-256 mismatch"):
        load_and_verify_database(db_dir=db_dir)
    assert time.perf_counter() - t0 < 2.0

    # Size change -> byte size mismatch rejected
    (db_dir / "bac_ref.fna").write_bytes(b">R1\nAC\n")
    with pytest.raises(ManifestVerificationError, match="Byte size mismatch"):
        load_and_verify_database(db_dir=db_dir)


def test_manifest_path_traversal_rejected(tmp_path: Path):
    db_dir = tmp_path / "ext_db"
    mpath = _make_synthetic_db(db_dir)
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    raw["domains"]["bacteria"]["ref_msa"]["path"] = "../outside.fna"
    mpath.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ManifestError, match="escapes database root"):
        load_manifest(db_dir=db_dir)


# ---------------------------------------------------------------------------
# 3. RAM guardrails & tmpfs/ramfs detection
# ---------------------------------------------------------------------------

def test_ram_guard_auto_downscale_and_fail_fast():
    # Downscales when budget is tight for V4 active columns (253 nt) above minimum floor (~4.2 GiB)
    plan = plan_resources(
        n_ref_tips=26868,
        alignment_columns=1578,
        active_columns=253,
        n_queries=12000,
        threads=8,
        epa_chunk_size=4000,
        hsp_chunk_size=512,
        ram_budget_gb=6.2,
        available_ram_gb=16.0,
    )
    assert plan.estimated_peak_gb <= 6.2
    assert plan.warnings  # logged auto-downscale

    # Fails loudly on NaN / inf / <= 0 budget
    for bad_budget in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(MemoryBudgetError, match="ram-budget-gb"):
            plan_resources(
                n_ref_tips=100,
                alignment_columns=100,
                n_queries=10,
                threads=2,
                epa_chunk_size=500,
                hsp_chunk_size=64,
                ram_budget_gb=bad_budget,
                available_ram_gb=16.0,
            )

    # Fails loudly in < 2s when budget is impossibly small
    t0 = time.perf_counter()
    with pytest.raises(MemoryBudgetError, match="Insufficient RAM budget"):
        plan_resources(
            n_ref_tips=26868,
            alignment_columns=1578,
            active_columns=422,
            n_queries=12000,
            threads=4,
            epa_chunk_size=2000,
            hsp_chunk_size=256,
            ram_budget_gb=0.5,
            available_ram_gb=16.0,
        )
    assert time.perf_counter() - t0 < 2.0


def test_ram_guard_epa_ng_calibration_and_multi_domain():
    from pgptracker.inference.ram_guard import (
        DomainMemorySpec,
        estimate_multi_domain_peak_memory_gb,
        estimate_peak_memory_gb,
    )

    est_90 = estimate_peak_memory_gb(
        n_ref_tips=26868, alignment_columns=1578, active_columns=90,
        n_queries=12257, epa_chunk_size=2000, hsp_chunk_size=256, threads=4,
    )
    est_v4_500 = estimate_peak_memory_gb(
        n_ref_tips=26868, alignment_columns=1578, active_columns=253,
        n_queries=1535, epa_chunk_size=500, hsp_chunk_size=256, threads=4,
    )
    est_v4_2000 = estimate_peak_memory_gb(
        n_ref_tips=26868, alignment_columns=1578, active_columns=253,
        n_queries=1535, epa_chunk_size=2000, hsp_chunk_size=256, threads=4,
    )
    est_v34_2000 = estimate_peak_memory_gb(
        n_ref_tips=26868, alignment_columns=1578, active_columns=422,
        n_queries=13172, epa_chunk_size=2000, hsp_chunk_size=256, threads=4,
    )

    # Conservative upper bounds matching empirical epa-ng 0.3.8 telemetry
    assert 6.68 <= est_90 <= 9.0
    assert 5.12 <= est_v4_500 <= 7.0
    assert 10.24 <= est_v4_2000 <= 12.5
    assert 13.51 <= est_v34_2000 <= 17.5
    assert est_v4_500 < est_v4_2000 < est_v34_2000
    assert est_90 < est_v4_2000

    # Multi-domain extensibility (Bacteria + smaller Archaea domain)
    est_archaea = estimate_peak_memory_gb(
        n_ref_tips=2000, alignment_columns=1400, active_columns=253,
        n_queries=500, epa_chunk_size=2000, hsp_chunk_size=256, threads=4,
    )
    assert est_archaea < est_v4_500
    multi = estimate_multi_domain_peak_memory_gb(
        [
            DomainMemorySpec(n_ref_tips=26868, alignment_columns=1578, active_columns=253, n_queries=1535),
            DomainMemorySpec(n_ref_tips=2000, alignment_columns=1400, active_columns=253, n_queries=500),
        ],
        default_n_queries=1535,
        epa_chunk_size=2000,
        hsp_chunk_size=256,
        threads=4,
    )
    assert multi == pytest.approx(est_v4_2000)


def test_tmpfs_and_ramfs_detection_warn_and_block(tmp_path: Path):
    disk_dir = tmp_path / "disk_work"
    ram_dir = tmp_path / "ram_work"
    disk_dir.mkdir()
    ram_dir.mkdir()

    mounts = tmp_path / "proc_mounts"
    mounts.write_text(
        f"/dev/sda1 / ext4 rw 0 0\n"
        f"tmpfs {ram_dir.resolve()} tmpfs rw,nosuid 0 0\n",
        encoding="utf-8",
    )

    assert detect_filesystem_type(disk_dir, proc_mounts_path=mounts) == "ext4"
    assert detect_filesystem_type(ram_dir, proc_mounts_path=mounts) == "tmpfs"

    # Disk directory: no warning
    res_disk = resolve_tmp_dir(tmp_dir=disk_dir, strict_tmp_disk=True, proc_mounts_path=mounts)
    assert res_disk.is_ram_backed is False
    assert res_disk.warnings == ()

    # tmpfs directory: warning in default mode, TmpFilesystemError in strict mode
    res_warn = resolve_tmp_dir(tmp_dir=ram_dir, strict_tmp_disk=False, proc_mounts_path=mounts)
    assert res_warn.is_ram_backed is True
    assert len(res_warn.warnings) == 1
    assert "tmpfs" in res_warn.warnings[0]

    with pytest.raises(TmpFilesystemError, match="RAM-backed filesystem"):
        resolve_tmp_dir(tmp_dir=ram_dir, strict_tmp_disk=True, proc_mounts_path=mounts)


# ---------------------------------------------------------------------------
# 4. PATH-first execution confirming conda is never invoked
# ---------------------------------------------------------------------------

def test_path_first_runner_never_invokes_conda_and_propagates_tmpdir(
    tmp_path: Path, mocker
):
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    tool_path = fake_bin / "my_mock_tool"
    tool_path.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    tool_path.chmod(0o755)

    disk_tmp = tmp_path / "my_tmp"
    disk_tmp.mkdir()

    mocker.patch("pgptracker.utils.env_manager.shutil.which", return_value=str(tool_path))
    mock_run = mocker.patch("pgptracker.utils.env_manager.subprocess.run")
    mock_run.return_value = mocker.MagicMock(returncode=0, stdout="ok", stderr="")

    resolved, mode = env_manager.find_executable("my_mock_tool")
    assert resolved == str(tool_path)
    assert mode == "path_first"

    env_manager.run_tool_command(
        ["my_mock_tool", "--flag", "1"],
        capture_output=True,
        tmp_dir=disk_tmp,
    )

    called_cmd = mock_run.call_args[0][0]
    called_env = mock_run.call_args[1]["env"]
    assert called_cmd[0] == str(tool_path)
    assert "conda" not in " ".join(called_cmd)
    assert called_env["TMPDIR"] == str(disk_tmp.resolve())
    assert called_env["TEMP"] == str(disk_tmp.resolve())
    assert called_env["TMP"] == str(disk_tmp.resolve())


def test_path_first_runner_missing_binary_without_conda_env_fails_loudly(mocker):
    mocker.patch("pgptracker.utils.env_manager.shutil.which", return_value=None)
    with pytest.raises(FileNotFoundError, match="not found on PATH"):
        env_manager.find_executable("missing_binary_xyz", conda_env=None)


# ---------------------------------------------------------------------------
# 5. gen_ko_abun.py edge cases & regression guards
# ---------------------------------------------------------------------------

def test_gen_ko_abun_zero_marker_strict_finite_blocks_inf_nan(tmp_path: Path, caplog):
    table_p = tmp_path / "table.tsv"
    marker_p = tmp_path / "marker.tsv.gz"
    ko_p = tmp_path / "ko.tsv.gz"
    out_dir = tmp_path / "out"

    table_p.write_text("# Constructed from biom file\n#OTU ID\tS1\tS2\nASV1\t10\t0\nASV2\t5\t0\n", encoding="utf-8")
    with gzip.open(marker_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\t16S_rRNA_Count\tmetadata_NSTI\tclosest_reference_genome\n")
        fh.write("ASV1\t0.0\t0.1\tGCA_1\nASV2\t2.0\t0.2\tGCA_2\n")
    with gzip.open(ko_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00001\nASV1\t1.0\nASV2\t2.0\n")

    # Non-strict mode: emits explicit warning and does NOT coerce 0 -> 1 (S1 becomes inf)
    with caplog.at_level(logging.WARNING, logger="pgptracker.stage1_processing.gen_ko_abun"):
        res = run_metagenome_pipeline(table_p, marker_p, ko_p, out_dir, max_nsti=1.7, strict_finite=False)
    assert any("marker_copies == 0" in r.message for r in caplog.records)
    df_norm = pl.read_csv(res["seqtab_norm"], separator="\t").sort("normalized")
    assert df_norm.filter(pl.col("normalized") == "ASV1")["S1"].item() == float("inf")
    assert math.isnan(df_norm.filter(pl.col("normalized") == "ASV1")["S2"].item())
    # All-zero sample S2 turns into NaN (0.0 / 0.0 = NaN propagates from zero-marker ASV1)
    df_unstrat = pl.read_csv(res["pred_metagenome_unstrat"], separator="\t")
    assert "S2" in df_unstrat.columns
    assert math.isinf(df_unstrat["S1"].item())
    assert math.isnan(df_unstrat["S2"].item())

    # Strict mode: refuses silent propagation of inf/NaN into unstratified matrix
    with pytest.raises(ValueError, match="Non-finite"):
        run_metagenome_pipeline(table_p, marker_p, ko_p, tmp_path / "out_strict", max_nsti=1.7, strict_finite=True)


def test_gen_ko_abun_nan_in_ko_predicted_warns_and_blocks_in_strict_mode(tmp_path: Path, caplog):
    table_p = tmp_path / "table.tsv"
    marker_p = tmp_path / "marker.tsv.gz"
    ko_p = tmp_path / "ko.tsv.gz"

    table_p.write_text("#OTU ID\tS1\nASV1\t10\nASV2\t5\n", encoding="utf-8")
    with gzip.open(marker_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\t16S_rRNA_Count\tmetadata_NSTI\nASV1\t2.0\t0.1\nASV2\t1.0\t0.2\n")
    with gzip.open(ko_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00001\tko:K00002\nASV1\tNaN\t1.0\nASV2\t2.0\t3.0\n")

    with caplog.at_level(logging.WARNING, logger="pgptracker.stage1_processing.gen_ko_abun"):
        res = run_metagenome_pipeline(table_p, marker_p, ko_p, tmp_path / "out_nan", strict_finite=False)
    assert any("Non-finite" in r.message for r in caplog.records)
    df_u = pl.read_csv(res["pred_metagenome_unstrat"], separator="\t").sort("function")
    assert math.isnan(df_u.filter(pl.col("function") == "ko:K00001")["S1"].item())
    assert df_u.filter(pl.col("function") == "ko:K00002")["S1"].item() == pytest.approx(20.0)

    with pytest.raises(ValueError, match="Non-finite"):
        run_metagenome_pipeline(table_p, marker_p, ko_p, tmp_path / "out_nan_strict", strict_finite=True)


def test_gen_ko_abun_empty_sample_and_duplicate_id_and_column_error_path(tmp_path: Path):
    table_p = tmp_path / "table.tsv"
    marker_p = tmp_path / "marker.tsv.gz"
    ko_p = tmp_path / "ko.tsv.gz"

    # Empty sample S_zero (all zeros)
    table_p.write_text("#OTU ID\tS1\tS_zero\nASV1\t10\t0\n", encoding="utf-8")
    with gzip.open(marker_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\t16S_rRNA_Count\tmetadata_NSTI\nASV1\t2.0\t0.1\n")
    with gzip.open(ko_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00001\nASV1\t3.0\n")

    res = run_metagenome_pipeline(table_p, marker_p, ko_p, tmp_path / "out_zero", max_nsti=1.7)
    df_u = pl.read_csv(res["pred_metagenome_unstrat"], separator="\t")
    assert df_u["S1"].item() == pytest.approx(15.0)
    assert df_u["S_zero"].item() == pytest.approx(0.0)

    # Duplicate ID rejected before join
    dup_table = tmp_path / "dup_table.tsv"
    dup_table.write_text("#OTU ID\tS1\nASV1\t10\nASV1\t20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate ASV/feature ID"):
        run_metagenome_pipeline(dup_table, marker_p, ko_p, tmp_path / "out_dup")

    # Missing ID column in marker file reports MARKER file path (not table_path!)
    bad_marker = tmp_path / "bad_marker_file.tsv.gz"
    with gzip.open(bad_marker, "wt", encoding="utf-8") as fh:
        fh.write("wrong_col\t16S_rRNA_Count\nASV1\t2.0\n")
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="bad_marker_file.tsv.gz"):
        run_metagenome_pipeline(table_p, bad_marker, ko_p, tmp_path / "out_bad_m")

    # Missing ID column in KO file reports FUNCTION file path
    bad_ko = tmp_path / "bad_ko_file.tsv.gz"
    with gzip.open(bad_ko, "wt", encoding="utf-8") as fh:
        fh.write("wrong_col\tko:K00001\nASV1\t1.0\n")
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="bad_ko_file.tsv.gz"):
        run_metagenome_pipeline(table_p, marker_p, bad_ko, tmp_path / "out_bad_k")


def test_gen_ko_abun_all_filtered_by_nsti_raises(tmp_path: Path):
    table_p = tmp_path / "table.tsv"
    marker_p = tmp_path / "marker.tsv.gz"
    ko_p = tmp_path / "ko.tsv.gz"
    table_p.write_text("#OTU ID\tS1\nASV1\t10\n", encoding="utf-8")
    with gzip.open(marker_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\t16S_rRNA_Count\tmetadata_NSTI\nASV1\t2.0\t2.5\n")
    with gzip.open(ko_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00001\nASV1\t1.0\n")

    with pytest.raises(ValueError, match="Zero overlapping ASVs"):
        run_metagenome_pipeline(table_p, marker_p, ko_p, tmp_path / "out_nsti", max_nsti=1.7)


def test_gen_ko_abun_biom_uses_path_first_tool_command(tmp_path: Path, mocker):
    biom_p = tmp_path / "feature-table.biom"
    biom_p.write_bytes(b"mock biom")
    tsv_p = tmp_path / "feature-table.tsv"
    marker_p = tmp_path / "marker.tsv.gz"
    ko_p = tmp_path / "ko.tsv.gz"

    with gzip.open(marker_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\t16S_rRNA_Count\tmetadata_NSTI\nASV1\t2.0\t0.1\n")
    with gzip.open(ko_p, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00001\nASV1\t1.0\n")

    def _fake_biom(cmd, **kwargs):
        assert cmd[0] == "biom"
        assert "qiime" not in " ".join(cmd)
        tsv_p.write_text("# Constructed from biom file\n#OTU ID\tS1\nASV1\t10\n", encoding="utf-8")
        return mocker.MagicMock(returncode=0)

    mock_tool = mocker.patch(
        "pgptracker.stage1_processing.gen_ko_abun.run_tool_command",
        side_effect=_fake_biom,
    )
    res = run_metagenome_pipeline(biom_p, marker_p, ko_p, tmp_path / "out_biom")
    assert mock_tool.called
    assert res["pred_metagenome_unstrat"].is_file()


# ---------------------------------------------------------------------------
# 6. Provenance schema & CLI flag wiring
# ---------------------------------------------------------------------------

def test_provenance_build_write_and_validate(tmp_path: Path):
    rep = tmp_path / "rep.fna"
    rep.write_text(">ASV1\nACGT\n", encoding="utf-8")
    prov = build_provenance(
        backend_name="phylo16s_epang_pic",
        backend_version="1.0.0",
        execution_mode="path_first",
        tools={"hmmalign": {"path": "/usr/bin/hmmalign", "version": "HMMER 3.1b2"}},
        database_id="bac_16s_ko_ext_v1",
        database_version="2024-12",
        manifest_sha256="a" * 64,
        verified_files_sha256={"bacteria.ref_msa": "b" * 64},
        parameters={
            "seed": 100,
            "threads": 4,
            "epa_chunk_size": 2000,
            "hsp_chunk_size": 256,
            "min_align": 0.8,
            "max_nsti": 1.7,
            "min_edge_length": 1e-5,
            "hsp_method": "pic_weighted",
            "filter_acc_lwr": 0.99,
            "filter_max": 100,
            "ram_budget_gb": 16.0,
            "tmp_dir": str(tmp_path),
            "tmp_fs_type": "ext4",
        },
        rep_seqs_path=rep,
        feature_table_path=None,
        n_input_asvs=10,
        n_aligned_kept=9,
        n_poor_align_excluded=1,
        n_nsti_excluded=0,
        wall_seconds_total=12.5,
        wall_seconds_by_step={"hmmalign": 2.0, "epa_ng": 5.0, "gappa": 1.0, "nsti": 0.5, "hsp_pic": 4.0},
        peak_rss_mb=512.0,
        peak_tmp_disk_mb=20.0,
        swap_used_delta_mb=0.0,
        warnings=[],
    )
    validate_provenance(prov)
    out_p = write_provenance(prov, tmp_path / "provenance.json")
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    validate_provenance(loaded)
    assert loaded["inputs"]["rep_seqs_sha256"] == compute_file_sha256(rep)


def test_cli_flags_wired_for_process_and_infer():
    parser = create_parser()
    args_proc = parser.parse_args(
        [
            "process",
            "--rep-seqs", "rep.qza",
            "--feature-table", "tab.qza",
            "-o", "out",
            "-t", "4",
            "--inference-backend", "phylo16s_epang_pic",
            "--db-dir", "/ext/db",
            "--ram-budget-gb", "16",
            "--tmp-dir", "/tmp_disk",
            "--strict-tmp-disk",
            "--min-align", "0.85",
            "--seed", "100",
        ]
    )
    assert args_proc.inference_backend == "phylo16s_epang_pic"
    assert args_proc.db_dir == "/ext/db"
    assert args_proc.ram_budget_gb == pytest.approx(16.0)
    assert args_proc.tmp_dir == "/tmp_disk"
    assert args_proc.strict_tmp_disk is True
    assert args_proc.min_align == pytest.approx(0.85)
    assert args_proc.seed == 100
    assert args_proc.threads == 4

    # Default for --strict-tmp-disk is False
    args_proc_default = parser.parse_args(
        ["process", "--rep-seqs", "rep.qza", "--feature-table", "tab.qza"]
    )
    assert args_proc_default.strict_tmp_disk is False

    args_inf = parser.parse_args(
        [
            "infer",
            "--rep-seqs", "dna-sequences.fna",
            "-o", "inf_out",
            "--db-dir", "/ext/db",
            "--min-align", "0.8",
        ]
    )
    assert args_inf.command == "infer"
    assert args_inf.inference_backend == "phylo16s_epang_pic"
    assert args_inf.strict_tmp_disk is False
    assert args_inf.min_align == pytest.approx(0.8)


def test_pipeline_st1_forwards_strict_tmp_disk_to_inference_request(tmp_path: Path, mocker):
    from pgptracker.stage1_processing import pipeline_st1

    parser = create_parser()
    args = parser.parse_args(
        [
            "process",
            "--rep-seqs", str(tmp_path / "rep.fna"),
            "--feature-table", str(tmp_path / "tab.biom"),
            "-o", str(tmp_path / "out"),
            "--strict-tmp-disk",
            "--tmp-dir", str(tmp_path / "my_tmp"),
        ]
    )
    captured = {}

    class _FakeBackend:
        def run(self, req):
            captured["req"] = req
            raise RuntimeError("stop after capture")

    mocker.patch.object(
        pipeline_st1,
        "validate_inputs",
        return_value={
            "sequences": tmp_path / "rep.fna",
            "table": tmp_path / "tab.biom",
            "seq_format": "fasta",
            "output": tmp_path / "out",
        },
    )
    mocker.patch.object(
        pipeline_st1,
        "export_qza_files",
        return_value={"sequences": tmp_path / "rep.fna", "table": tmp_path / "tab.biom"},
    )
    mocker.patch.object(pipeline_st1, "get_backend", return_value=_FakeBackend())

    rc = pipeline_st1.run_pipeline(args)
    assert rc == 1  # stopped intentionally after capturing InferenceRequest
    assert captured["req"].strict_tmp_disk is True
    assert captured["req"].tmp_dir == tmp_path / "my_tmp"
