"""
Unit tests for external DB builder/verifier (``pgptracker db build/verify``),
per-domain manifest fields, and ``dual_bac_arc`` multi-domain inference logic.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from pgptracker.cli.cli import create_parser
from pgptracker.inference import InferenceRequest
from pgptracker.inference.backend_phylo16s import (
    DomainCandidate,
    Phylo16SEpaNgPicBackend,
    merge_ko_predicted_tables,
    merge_marker_nsti_tables,
    resolve_domain_mode,
    select_asv_domains,
)
from pgptracker.inference.db_builder import (
    UpstreamAssetSpec,
    build_external_database,
    inspect_hmm_match_states,
    inspect_msa_alignment_columns,
    verify_external_database,
)
from pgptracker.inference.epa_placement import PlacementOutput, PlacementRecord
from pgptracker.inference.hmmalign_runner import AlignmentChunkResult
from pgptracker.inference.hsp_native import NSTIResult
from pgptracker.inference.manifest import (
    ManifestError,
    ManifestVerificationError,
    compute_file_sha256,
    load_and_verify_database,
    load_manifest,
)
from pgptracker.inference.ram_guard import DomainMemorySpec, plan_resources


def _create_raw_source_tree(root: Path, *, include_archaea: bool = True) -> Path:
    """Create a synthetic local reference directory matching PICRUSt2 default_files layout."""
    bac_ref = root / "bacteria" / "bac_ref"
    bac_ref.mkdir(parents=True, exist_ok=True)
    (bac_ref / "bac_ref.fna").write_text(">B1\nACGTAC\n>B2\nACGTTC\n", encoding="utf-8")
    (bac_ref / "bac_ref.tre").write_text("(B1:0.1,B2:0.2);\n", encoding="utf-8")
    (bac_ref / "bac_ref.hmm").write_text("HMMER3/f\nLENG  5\nHMM          A C G T\n//\n", encoding="utf-8")
    (bac_ref / "bac_ref.model").write_text("GTR{1/1/1/1/1/1}+G4m{0.5}, noname = 1-6\n", encoding="utf-8")
    (root / "bacteria" / "16S.txt.gz").write_bytes(
        gzip.compress(b"assembly\t16S_rRNA_Count\nB1\t2\nB2\t4\n")
    )
    (root / "bacteria" / "ko.txt.gz").write_bytes(
        gzip.compress(b"assembly\tko:K00001\tko:K00002\nB1\t1\t0\nB2\t2\t1\n")
    )

    if include_archaea:
        arc_ref = root / "archaea" / "arc_ref"
        arc_ref.mkdir(parents=True, exist_ok=True)
        (arc_ref / "arc_ref.fna").write_text(">A1\nTGCAT\n>A2\nTGCAA\n", encoding="utf-8")
        (arc_ref / "arc_ref.tre").write_text("(A1:0.1,A2:0.2);\n", encoding="utf-8")
        (arc_ref / "arc_ref.hmm").write_text("HMMER3/f\nLENG  4\nHMM          A C G T\n//\n", encoding="utf-8")
        (arc_ref / "arc_ref.model").write_text("GTR{1/1/1/1/1/1}+G4m{0.5}, noname = 1-5\n", encoding="utf-8")
        (root / "archaea" / "16S.txt.gz").write_bytes(
            gzip.compress(b"assembly\t16S_rRNA_Count\nA1\t1\nA2\t1\n")
        )
        (root / "archaea" / "ko.txt.gz").write_bytes(
            gzip.compress(b"assembly\tko:K00002\tko:K00399\nA1\t1\t3\nA2\t0\t1\n")
        )
    return root


# ---------------------------------------------------------------------------
# 1. Per-domain manifest fields & backward compatibility
# ---------------------------------------------------------------------------

def test_manifest_per_domain_hmm_match_states_and_single_bacteria_compat(tmp_path: Path):
    src = _create_raw_source_tree(tmp_path / "src_dual", include_archaea=True)
    out = tmp_path / "db_dual"
    verified = build_external_database(out_dir=out, from_dir=src)
    m = verified.manifest

    assert m.domain_mode == "dual_bac_arc"
    assert m.domains["bacteria"].alignment_columns == 6
    assert m.domains["bacteria"].hmm_match_states == 5
    assert m.domains["archaea"].alignment_columns == 5
    assert m.domains["archaea"].hmm_match_states == 4

    # Backward-compatible single_bacteria manifest (no per-domain alignment_columns/hmm_match_states)
    legacy_dir = tmp_path / "legacy_bac"
    legacy_src = _create_raw_source_tree(tmp_path / "src_bac", include_archaea=False)
    build_external_database(out_dir=legacy_dir, from_dir=legacy_src)
    mpath = legacy_dir / "db_manifest.json"
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    raw["domains"]["bacteria"].pop("alignment_columns")
    raw["domains"]["bacteria"].pop("hmm_match_states")
    mpath.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    m_legacy = load_manifest(db_dir=legacy_dir)
    assert m_legacy.domains["bacteria"].alignment_columns == 6
    assert m_legacy.domains["bacteria"].hmm_match_states == 5


def test_manifest_invalid_per_domain_values_rejected(tmp_path: Path):
    src = _create_raw_source_tree(tmp_path / "src", include_archaea=True)
    out = tmp_path / "db"
    build_external_database(out_dir=out, from_dir=src)
    mpath = out / "db_manifest.json"
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    raw["domains"]["archaea"]["hmm_match_states"] = 0
    mpath.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ManifestError, match="hmm_match_states must be > 0"):
        load_manifest(db_dir=out)


# ---------------------------------------------------------------------------
# 2. db build + db verify (including tamper failure & CLI wiring)
# ---------------------------------------------------------------------------

def test_db_build_from_dir_and_verify_tamper_fails_fast(tmp_path: Path):
    src = _create_raw_source_tree(tmp_path / "raw_src", include_archaea=True)
    db_out = tmp_path / "built_db"

    parser = create_parser()
    args_build = parser.parse_args(
        ["db", "build", "--from-dir", str(src), "--out-dir", str(db_out)]
    )
    assert args_build.func(args_build) == 0

    args_verify = parser.parse_args(["db", "verify", "--db-dir", str(db_out)])
    assert args_verify.func(args_verify) == 0

    # Rebuilding without --force refuses to overwrite existing db_manifest.json
    assert args_build.func(args_build) == 1

    # Tamper 1 byte in archaea MSA (same byte size) -> db verify fails with exact SHA-256 mismatch
    arc_msa = db_out / "archaea" / "arc_ref" / "arc_ref.fna"
    arc_msa.write_text(">A1\nTGCAA\n>A2\nTGCAA\n", encoding="utf-8")
    report = verify_external_database(db_out)
    assert report.ok is False
    assert len(report.issues) == 1
    assert report.issues[0].asset_key == "archaea.ref_msa"
    assert "SHA-256 mismatch" in report.issues[0].reason
    assert args_verify.func(args_verify) == 1

    # Missing file reported cleanly
    arc_msa.unlink()
    report_missing = verify_external_database(db_out)
    assert report_missing.ok is False
    assert report_missing.issues[0].reason == "missing file"


def test_db_build_download_manifest_mocked(tmp_path: Path, monkeypatch):
    from pgptracker.inference import db_builder

    src = _create_raw_source_tree(tmp_path / "remote_mirror", include_archaea=True)
    # Build mock catalog pointing to local fixture bytes
    fake_catalog = {}
    for dom, rel_map in (
        (
            "bacteria",
            {
                "ref_msa": "bacteria/bac_ref/bac_ref.fna",
                "ref_tree": "bacteria/bac_ref/bac_ref.tre",
                "ref_hmm": "bacteria/bac_ref/bac_ref.hmm",
                "ref_model": "bacteria/bac_ref/bac_ref.model",
                "marker_traits": "bacteria/16S.txt.gz",
                "ko_traits": "bacteria/ko.txt.gz",
            },
        ),
        (
            "archaea",
            {
                "ref_msa": "archaea/arc_ref/arc_ref.fna",
                "ref_tree": "archaea/arc_ref/arc_ref.tre",
                "ref_hmm": "archaea/arc_ref/arc_ref.hmm",
                "ref_model": "archaea/arc_ref/arc_ref.model",
                "marker_traits": "archaea/16S.txt.gz",
                "ko_traits": "archaea/ko.txt.gz",
            },
        ),
    ):
        specs = []
        for k, rel in rel_map.items():
            p = src / rel
            staged = db_builder._STAGED_REL_PATHS[dom][k]
            specs.append(
                UpstreamAssetSpec(
                    domain=dom,
                    key=k,
                    upstream_rel_path=rel,
                    staged_rel_path=staged,
                    expected_bytes=p.stat().st_size,
                    expected_sha256=compute_file_sha256(p),
                )
            )
        fake_catalog[dom] = tuple(specs)

    monkeypatch.setattr(db_builder, "UPSTREAM_ASSET_CATALOG", fake_catalog)

    def _fake_download(spec: UpstreamAssetSpec, dst: Path, **kwargs):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((src / spec.upstream_rel_path).read_bytes())

    monkeypatch.setattr(db_builder, "_download_file_verified", _fake_download)

    out_dir = tmp_path / "downloaded_db"
    parser = create_parser()
    args = parser.parse_args(
        ["db", "build", "--download-manifest", "--out-dir", str(out_dir)]
    )
    assert args.func(args) == 0

    verified = load_and_verify_database(db_dir=out_dir)
    assert set(verified.manifest.domains.keys()) == {"bacteria", "archaea"}
    assert "GPL-3.0" in verified.manifest.license_notice


def test_inspect_msa_and_hmm_helpers(tmp_path: Path):
    msa = tmp_path / "test.fna"
    msa.write_text(">S1\nACGT-\n>S2\nACGTA\n", encoding="utf-8")
    assert inspect_msa_alignment_columns(msa) == (5, 2)

    hmm = tmp_path / "test.hmm"
    hmm.write_text("HMMER3/f\nNAME test\nLENG  1474\nHMM A C G T\n//\n", encoding="utf-8")
    assert inspect_hmm_match_states(hmm) == 1474


# ---------------------------------------------------------------------------
# 3. dual_bac_arc domain mode resolution, selection rules & KO union merge
# ---------------------------------------------------------------------------

def test_resolve_domain_mode_defaults_and_explicit_errors(tmp_path: Path, caplog):
    src_dual = _create_raw_source_tree(tmp_path / "src_dual", include_archaea=True)
    db_dual = tmp_path / "db_dual"
    m_dual = build_external_database(out_dir=db_dual, from_dir=src_dual).manifest

    assert resolve_domain_mode(m_dual, None) == ("dual_bac_arc", ("bacteria", "archaea"))
    assert resolve_domain_mode(m_dual, "single_bacteria") == ("single_bacteria", ("bacteria",))
    assert resolve_domain_mode(m_dual, "dual_bac_arc") == ("dual_bac_arc", ("bacteria", "archaea"))

    src_bac = _create_raw_source_tree(tmp_path / "src_bac", include_archaea=False)
    db_bac = tmp_path / "db_bac"
    m_bac = build_external_database(out_dir=db_bac, from_dir=src_bac).manifest

    with caplog.at_level(logging.INFO, logger="pgptracker.inference.backend_phylo16s"):
        assert resolve_domain_mode(m_bac, None) == ("single_bacteria", ("bacteria",))
    assert any("single_bacteria" in r.message for r in caplog.records)

    with pytest.raises(ManifestVerificationError, match="Requested --domain-mode dual_bac_arc"):
        resolve_domain_mode(m_bac, "dual_bac_arc")


def test_select_asv_domains_all_rules_and_tie_breaks():
    all_ids = [
        "ASV_BAC_ONLY",
        "ASV_ARC_ONLY",
        "ASV_BOTH_BAC_WINS",
        "ASV_BOTH_ARC_WINS",
        "ASV_TIE_LWR_ARC",
        "ASV_TIE_EXACT_BAC",
        "ASV_POOR",
        "ASV_UNMATCHED",
    ]
    bac_cands = {
        "ASV_BAC_ONLY": DomainCandidate("ASV_BAC_ONLY", "bacteria", 0.12, 0.99, 10),
        "ASV_BOTH_BAC_WINS": DomainCandidate("ASV_BOTH_BAC_WINS", "bacteria", 0.05, 0.80, 11),
        "ASV_BOTH_ARC_WINS": DomainCandidate("ASV_BOTH_ARC_WINS", "bacteria", 0.90, 0.95, 12),
        "ASV_TIE_LWR_ARC": DomainCandidate("ASV_TIE_LWR_ARC", "bacteria", 0.25, 0.50, 13),
        "ASV_TIE_EXACT_BAC": DomainCandidate("ASV_TIE_EXACT_BAC", "bacteria", 0.30, 0.70, 14),
    }
    arc_cands = {
        "ASV_ARC_ONLY": DomainCandidate("ASV_ARC_ONLY", "archaea", 0.08, 0.98, 20),
        "ASV_BOTH_BAC_WINS": DomainCandidate("ASV_BOTH_BAC_WINS", "archaea", 0.85, 0.99, 21),
        "ASV_BOTH_ARC_WINS": DomainCandidate("ASV_BOTH_ARC_WINS", "archaea", 0.04, 0.60, 22),
        "ASV_TIE_LWR_ARC": DomainCandidate("ASV_TIE_LWR_ARC", "archaea", 0.25, 0.90, 23),
        "ASV_TIE_EXACT_BAC": DomainCandidate("ASV_TIE_EXACT_BAC", "archaea", 0.30, 0.70, 24),
    }

    bac_ids, arc_ids, recs = select_asv_domains(
        all_input_ids=all_ids,
        bac_candidates=bac_cands,
        arc_candidates=arc_cands,
        bac_aligned_ids=set(bac_cands.keys()) | {"ASV_UNMATCHED"},
        arc_aligned_ids=set(arc_cands.keys()),
    )

    assert bac_ids == ["ASV_BAC_ONLY", "ASV_BOTH_BAC_WINS", "ASV_TIE_EXACT_BAC"]
    assert arc_ids == ["ASV_ARC_ONLY", "ASV_BOTH_ARC_WINS", "ASV_TIE_LWR_ARC"]

    rec_by_id = {r.sequence: r for r in recs}
    assert rec_by_id["ASV_BAC_ONLY"].alt_domain_nsti is None
    assert rec_by_id["ASV_BOTH_BAC_WINS"].domain == "bacteria"
    assert rec_by_id["ASV_BOTH_BAC_WINS"].alt_domain_nsti == pytest.approx(0.85)
    assert rec_by_id["ASV_BOTH_ARC_WINS"].domain == "archaea"
    assert rec_by_id["ASV_BOTH_ARC_WINS"].alt_domain_nsti == pytest.approx(0.90)
    assert rec_by_id["ASV_TIE_LWR_ARC"].domain == "archaea"
    assert rec_by_id["ASV_TIE_EXACT_BAC"].domain == "bacteria"
    assert rec_by_id["ASV_POOR"].status == "poor_align"
    assert rec_by_id["ASV_POOR"].domain == "unassigned"
    assert rec_by_id["ASV_UNMATCHED"].status == "unmatched"


def test_merge_ko_predicted_tables_sorted_union_zero_fill_and_dup_reject(tmp_path: Path):
    bac_ko = tmp_path / "bac_ko.tsv.gz"
    arc_ko = tmp_path / "arc_ko.tsv.gz"
    out_ko = tmp_path / "merged_ko.tsv.gz"

    with gzip.open(bac_ko, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00002\tko:K00001\n")
        fh.write("ASV_1\t2.5\t1.0\n")
        fh.write("ASV_3\t0.0\t4.0\n")

    with gzip.open(arc_ko, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00399\tko:K00002\n")
        fh.write("ASV_2\t3.0\t1.5\n")

    n_rows, n_cols = merge_ko_predicted_tables(bac_ko, arc_ko, out_ko)
    assert (n_rows, n_cols) == (3, 3)

    with gzip.open(out_ko, "rt", encoding="utf-8") as fh:
        lines = [line.rstrip("\n") for line in fh]

    assert lines[0] == "sequence\tko:K00001\tko:K00002\tko:K00399"
    assert lines[1] == "ASV_1\t1.0\t2.5\t0.0"
    assert lines[2] == "ASV_2\t0.0\t1.5\t3.0"
    assert lines[3] == "ASV_3\t4.0\t0.0\t0.0"

    # Duplicate ASV across domains is rejected loudly
    arc_dup = tmp_path / "arc_dup.tsv.gz"
    with gzip.open(arc_dup, "wt", encoding="utf-8") as fh:
        fh.write("sequence\tko:K00399\nASV_1\t1.0\n")
    with pytest.raises(ValueError, match="Duplicate ASV 'ASV_1'"):
        merge_ko_predicted_tables(bac_ko, arc_dup, tmp_path / "dup_out.tsv.gz")


def test_dual_bac_arc_zero_archaea_graceful_skip(tmp_path: Path, monkeypatch):
    """When 0 archaeal sequences pass alignment in dual_bac_arc, skip archaea cleanly without crash."""
    from pgptracker.inference import backend_phylo16s

    src = _create_raw_source_tree(tmp_path / "src_dual", include_archaea=True)
    db_dir = tmp_path / "db_dual"
    build_external_database(out_dir=db_dir, from_dir=src)

    rep_seqs = tmp_path / "rep.fna"
    rep_seqs.write_text(">Q1\nACGTAC\n>Q2\nACGTTC\n", encoding="utf-8")

    monkeypatch.setattr(
        backend_phylo16s,
        "_detect_tool_version",
        lambda binary, v_args, **kw: {"path": f"/bin/{binary}", "version": "1.0", "mode": "path_first"},
    )

    def _fake_hmmalign(*, ref_msa, output_aligned_fasta, alignment_columns, allow_empty=False, **kw):
        if "arc_ref" in str(ref_msa):
            assert allow_empty is True
            output_aligned_fasta.write_text("", encoding="utf-8")
            return AlignmentChunkResult(
                aligned_query_fasta=output_aligned_fasta,
                n_input_asvs=2,
                n_aligned_kept=0,
                n_poor_align_excluded=2,
                kept_ids=(),
                poor_align_ids=("Q1", "Q2"),
                alignment_columns=alignment_columns,
                hmm_match_states=4,
                peak_tmp_disk_mb=0.1,
            )
        output_aligned_fasta.write_text(">Q1\nACGTAC\n>Q2\nACGTTC\n", encoding="utf-8")
        return AlignmentChunkResult(
            aligned_query_fasta=output_aligned_fasta,
            n_input_asvs=2,
            n_aligned_kept=2,
            n_poor_align_excluded=0,
            kept_ids=("Q1", "Q2"),
            poor_align_ids=(),
            alignment_columns=alignment_columns,
            hmm_match_states=5,
            peak_tmp_disk_mb=0.1,
        )

    def _fake_epa(*, output_tree, placement_summary_path, domain, **kw):
        assert domain == "bacteria"  # archaea must NOT invoke epa-ng when 0 kept
        output_tree.write_text("((B1:0.1,Q1:0.02):0.05,(B2:0.2,Q2:0.03):0.05);\n", encoding="utf-8")
        recs = (
            PlacementRecord("Q1", "placed", 0.99, 1, "bacteria"),
            PlacementRecord("Q2", "placed", 0.98, 2, "bacteria"),
        )
        return PlacementOutput(
            placed_tree_path=output_tree,
            placement_summary_path=placement_summary_path,
            records=recs,
            n_placed=2,
            n_unmatched=0,
            epa_seconds=0.01,
            gappa_seconds=0.01,
            peak_tmp_disk_mb=0.1,
        )

    monkeypatch.setattr(backend_phylo16s, "run_hmmalign_chunked", _fake_hmmalign)
    monkeypatch.setattr(backend_phylo16s, "run_epa_ng_and_graft", _fake_epa)

    out_dir = tmp_path / "inf_out"
    req = InferenceRequest(
        rep_seqs_path=rep_seqs,
        output_dir=out_dir,
        db_dir=db_dir,
        tmp_dir=tmp_path / "tmp",
        domain_mode="dual_bac_arc",
    )
    res = Phylo16SEpaNgPicBackend().run(req)

    assert res.metrics["domain_mode"] == "dual_bac_arc"
    assert res.metrics["n_bacteria_assigned"] == 2
    assert res.metrics["n_archaea_assigned"] == 0
    assert res.metrics["n_unassigned"] == 0
    assert res.marker_nsti_path.is_file()
    assert res.ko_predicted_path.is_file()

    prov = json.loads(res.provenance_path.read_text(encoding="utf-8"))
    assert prov["parameters"]["domain_mode"] == "dual_bac_arc"
    assert prov["inputs"]["domain_mode"] == "dual_bac_arc"
    assert prov["inputs"]["n_bacteria_assigned"] == 2
    assert prov["inputs"]["n_archaea_assigned"] == 0
    assert prov["inputs"]["n_unassigned"] == 0

    summary_lines = res.placement_summary_path.read_text(encoding="utf-8").splitlines()
    assert summary_lines[0].startswith("sequence\tstatus\tlwr\tedge_num\tdomain\talt_domain_nsti")


# ---------------------------------------------------------------------------
# 4. CLI --domain-mode wiring & sequential RAM guard multi-domain planning
# ---------------------------------------------------------------------------

def test_cli_domain_mode_wiring_process_infer_and_pipeline_st1(tmp_path: Path, mocker):
    from pgptracker.stage1_processing import pipeline_st1

    parser = create_parser()
    args_proc = parser.parse_args(
        [
            "process",
            "--rep-seqs", str(tmp_path / "rep.fna"),
            "--feature-table", str(tmp_path / "tab.biom"),
            "-o", str(tmp_path / "out"),
            "--domain-mode", "single_bacteria",
        ]
    )
    assert args_proc.domain_mode == "single_bacteria"

    args_inf = parser.parse_args(
        [
            "infer",
            "--rep-seqs", str(tmp_path / "rep.fna"),
            "-o", str(tmp_path / "out"),
            "--domain-mode", "dual_bac_arc",
        ]
    )
    assert args_inf.domain_mode == "dual_bac_arc"

    # Forwarded through pipeline_st1 -> InferenceRequest
    captured = {}

    class _CaptureBackend:
        def run(self, req):
            captured["req"] = req
            raise RuntimeError("stop")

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
    mocker.patch.object(pipeline_st1, "get_backend", return_value=_CaptureBackend())
    assert pipeline_st1.run_pipeline(args_proc) == 1
    assert captured["req"].domain_mode == "single_bacteria"


def test_plan_resources_uses_largest_domain_sequentially():
    plan_single = plan_resources(
        n_ref_tips=26868,
        alignment_columns=1578,
        active_columns=253,
        n_queries=2000,
        threads=4,
        epa_chunk_size=2000,
        hsp_chunk_size=256,
        ram_budget_gb=16.0,
        available_ram_gb=32.0,
    )
    plan_dual = plan_resources(
        n_ref_tips=26868,
        alignment_columns=1578,
        active_columns=253,
        n_queries=2000,
        threads=4,
        epa_chunk_size=2000,
        hsp_chunk_size=256,
        domain_specs=[
            DomainMemorySpec(n_ref_tips=26868, alignment_columns=1578, active_columns=253, n_queries=2000),
            DomainMemorySpec(n_ref_tips=1002, alignment_columns=1508, active_columns=253, n_queries=2000),
        ],
        ram_budget_gb=16.0,
        available_ram_gb=32.0,
    )
    assert plan_dual.estimated_peak_gb == pytest.approx(plan_single.estimated_peak_gb)


def test_dual_bac_arc_100pct_archaea_creates_placed_tree(tmp_path: Path, monkeypatch):
    """When 0 bacterial sequences pass alignment in dual_bac_arc, placed_seqs.tre is written from archaea."""
    from pgptracker.inference import backend_phylo16s

    src = _create_raw_source_tree(tmp_path / "src_dual_arc", include_archaea=True)
    db_dir = tmp_path / "db_dual_arc"
    build_external_database(out_dir=db_dir, from_dir=src)

    rep_seqs = tmp_path / "rep_arc.fna"
    rep_seqs.write_text(">Q1\nTGCAT\n>Q2\nTGCAA\n", encoding="utf-8")

    monkeypatch.setattr(
        backend_phylo16s,
        "_detect_tool_version",
        lambda binary, v_args, **kw: {"path": f"/bin/{binary}", "version": "1.0", "mode": "path_first"},
    )

    def _fake_hmmalign(*, ref_msa, output_aligned_fasta, alignment_columns, allow_empty=False, **kw):
        if "bac_ref" in str(ref_msa):
            output_aligned_fasta.write_text("", encoding="utf-8")
            return AlignmentChunkResult(
                aligned_query_fasta=output_aligned_fasta,
                n_input_asvs=2,
                n_aligned_kept=0,
                n_poor_align_excluded=2,
                kept_ids=(),
                poor_align_ids=("Q1", "Q2"),
                alignment_columns=alignment_columns,
                hmm_match_states=5,
                peak_tmp_disk_mb=0.1,
            )
        output_aligned_fasta.write_text(">Q1\nTGCAT\n>Q2\nTGCAA\n", encoding="utf-8")
        return AlignmentChunkResult(
            aligned_query_fasta=output_aligned_fasta,
            n_input_asvs=2,
            n_aligned_kept=2,
            n_poor_align_excluded=0,
            kept_ids=("Q1", "Q2"),
            poor_align_ids=(),
            alignment_columns=alignment_columns,
            hmm_match_states=4,
            peak_tmp_disk_mb=0.1,
        )

    def _fake_epa(*, output_tree, placement_summary_path, domain, **kw):
        assert domain == "archaea"
        output_tree.write_text("((A1:0.1,Q1:0.02):0.05,(A2:0.2,Q2:0.03):0.05);\n", encoding="utf-8")
        recs = (
            PlacementRecord("Q1", "placed", 0.99, 1, "archaea"),
            PlacementRecord("Q2", "placed", 0.98, 2, "archaea"),
        )
        return PlacementOutput(
            placed_tree_path=output_tree,
            placement_summary_path=placement_summary_path,
            records=recs,
            n_placed=2,
            n_unmatched=0,
            epa_seconds=0.01,
            gappa_seconds=0.01,
            peak_tmp_disk_mb=0.1,
        )

    monkeypatch.setattr(backend_phylo16s, "run_hmmalign_chunked", _fake_hmmalign)
    monkeypatch.setattr(backend_phylo16s, "run_epa_ng_and_graft", _fake_epa)

    out_dir = tmp_path / "inf_arc_only"
    res = Phylo16SEpaNgPicBackend().run(
        InferenceRequest(
            rep_seqs_path=rep_seqs,
            output_dir=out_dir,
            db_dir=db_dir,
            tmp_dir=tmp_path / "tmp_arc",
            domain_mode="dual_bac_arc",
        )
    )
    assert res.metrics["n_bacteria_assigned"] == 0
    assert res.metrics["n_archaea_assigned"] == 2
    assert res.placed_tree_path.is_file()
    assert "A1:" in res.placed_tree_path.read_text(encoding="utf-8")
    assert not (out_dir / "placed_seqs_archaea.tre").exists()


def test_download_file_verified_retries_and_cleans_partial_on_mismatch(tmp_path: Path, monkeypatch):
    import http.client
    import io
    import urllib.error
    from pgptracker.inference import db_builder

    payload = b"hello world"
    spec = UpstreamAssetSpec(
        domain="archaea",
        key="ref_model",
        upstream_rel_path="archaea/arc_ref/arc_ref.model",
        staged_rel_path="archaea/arc_ref/arc_ref.model",
        expected_bytes=len(payload),
        expected_sha256=__import__("hashlib").sha256(payload).hexdigest(),
    )

    # 1. Two transient errors followed by success
    calls = {"n": 0}

    class _FakeResp(io.BytesIO):
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    def _flaky_urlopen(req, timeout=120):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.URLError("transient reset")
        if calls["n"] == 2:
            raise http.client.IncompleteRead(b"partial")
        return _FakeResp(payload)

    monkeypatch.setattr(db_builder.urllib.request, "urlopen", _flaky_urlopen)
    monkeypatch.setattr(db_builder.time, "sleep", lambda _s: None)

    dst = tmp_path / "asset.model"
    db_builder._download_file_verified(spec, dst, max_attempts=3, backoff_seconds=0.0)
    assert calls["n"] == 3
    assert dst.read_bytes() == payload
    assert not dst.with_suffix(dst.suffix + ".part").exists()

    # 2. Checksum mismatch removes partial file and raises immediately without retry
    bad_calls = {"n": 0}
    def _bad_sha_urlopen(req, timeout=120):
        bad_calls["n"] += 1
        return _FakeResp(b"WRONG_BYTES")

    monkeypatch.setattr(db_builder.urllib.request, "urlopen", _bad_sha_urlopen)
    bad_dst = tmp_path / "bad.model"
    with pytest.raises(ManifestVerificationError, match="SHA-256 mismatch"):
        db_builder._download_file_verified(spec, bad_dst, max_attempts=3, backoff_seconds=0.0)
    assert bad_calls["n"] == 1
    assert not bad_dst.exists()
    assert not bad_dst.with_suffix(bad_dst.suffix + ".part").exists()
