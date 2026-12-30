"""
Unit and edge-case tests for chunked hmmalign Stockholm parsing/projection
and lean .jplace deterministic placement selection.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pgptracker.inference.epa_placement import (
    PlacementRecord,
    _slice_active_alignment_columns,
    parse_and_filter_jplace,
    write_placement_summary,
)
from pgptracker.inference.hmmalign_runner import (
    _resolve_ref_match_columns_from_stockholm,
    compute_ref_msa_column_fingerprints,
    parse_stockholm_queries_streaming,
    read_fasta_records,
    run_hmmalign_chunked,
)


# ---------------------------------------------------------------------------
# 1. FASTA validation & degenerate/short sequences
# ---------------------------------------------------------------------------

def test_read_fasta_records_duplicate_and_degenerate_iupac(tmp_path: Path):
    good = tmp_path / "good.fna"
    good.write_text(">ASV1 desc\nACGTNRYWS\n>ASV2\nACG\n", encoding="utf-8")
    recs = read_fasta_records(good)
    assert recs == [("ASV1", "ACGTNRYWS"), ("ASV2", "ACG")]

    dup = tmp_path / "dup.fna"
    dup.write_text(">ASV1\nACGT\n>ASV1\nTGCA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate sequence ID"):
        read_fasta_records(dup)

    empty_seq = tmp_path / "empty_seq.fna"
    empty_seq.write_text(">ASV1\n\n>ASV2\nACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty sequence"):
        read_fasta_records(empty_seq)

    bad_chars = tmp_path / "bad_chars.fna"
    bad_chars.write_text(">ASV1\nACGT123Z*\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid DNA/IUPAC character"):
        read_fasta_records(bad_chars)


def test_run_hmmalign_chunked_rejects_query_ref_id_collision(tmp_path: Path):
    ref_msa = tmp_path / "ref.fna"
    ref_msa.write_text(">R1\nACGT\n>R2\nTGCA\n", encoding="utf-8")
    ref_hmm = tmp_path / "ref.hmm"
    ref_hmm.write_text("HMMER3/f\n//\n", encoding="utf-8")
    query_fa = tmp_path / "query.fna"
    query_fa.write_text(">Q1\nACGT\n>R2\nTGCA\n", encoding="utf-8")

    with pytest.raises(ValueError, match="collide with reference MSA ID"):
        run_hmmalign_chunked(
            query_fasta=query_fa,
            ref_msa=ref_msa,
            ref_hmm=ref_hmm,
            output_aligned_fasta=tmp_path / "aligned.fna",
            tmp_dir=tmp_path / "tmp",
            alignment_columns=4,
        )


def test_stockholm_query_all_bases_in_insert_columns_excluded(tmp_path: Path, caplog):
    """A query whose bases fall solely in RF=='.' insert columns must be excluded (not passed all-gap to epa-ng)."""
    sto = tmp_path / "insert_only.sto"
    sto.write_text(
        "# STOCKHOLM 1.0\n\n"
        "R1        .ACGT.\n"
        "Q_good    .ACGT.\n"
        "Q_ins     a----t\n"
        "#=GC RF   .xxxx.\n"
        "//\n",
        encoding="utf-8",
    )
    import logging

    with caplog.at_level(logging.WARNING, logger="pgptracker.inference.hmmalign_runner"):
        kept, poor, _ = parse_stockholm_queries_streaming(
            stockholm_path=sto,
            query_raw_lengths={"Q_good": 4, "Q_ins": 2},
            alignment_columns=4,
            ref_match_cols=np.asarray([0, 1, 2, 3], dtype=np.int32),
            min_align=0.8,
        )

    assert list(kept.keys()) == ["Q_good"]
    assert kept["Q_good"] == "ACGT"
    assert poor == ["Q_ins"]
    assert any("0 non-gap bases in HMM match columns" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# 2. Streaming Stockholm #=GC RF projection & --min-align filtering
# ---------------------------------------------------------------------------

def test_stockholm_rf_projection_strips_insertions_and_filters_min_align(tmp_path: Path):
    """
    Reference MSA has 10 columns; HMM has 8 match states (ref columns 1,2,3,4,6,7,8,9;
    ref columns 0 and 5 are ref-only insert columns). Stockholm also contains 2
    query-only insertion columns (RF == '.') with lowercase bases in queries.

    Verify:
    - Reference column fingerprints map the 8 RF=='x' columns exactly to [1,2,3,4,6,7,8,9].
    - Query insertion columns are stripped; output sequences have exact length 10.
    - Degenerate IUPAC bases (N, R) are preserved uppercase; '.' becomes '-'.
    - Queries below --min-align 0.8 are excluded into poor_align_ids.
    """
    # 10-column reference MSA (ref cols 0 and 5 are ref-insert cols not in HMM match states)
    ref_msa = tmp_path / "ref.fna"
    ref_msa.write_text(
        ">R1\nA" "CGTA" "G" "CCAT\n"
        ">R2\n-" "CGTG" "-" "CCAA\n"
        ">R3\nT" "AGTA" "C" "GCAT\n",
        encoding="utf-8",
    )
    ref_ids, ref_hashes = compute_ref_msa_column_fingerprints(ref_msa, expected_columns=10)
    assert ref_ids == ["R1", "R2", "R3"]

    # Interleaved Stockholm (2 blocks of 6 cols = 12 total cols):
    # Stockholm col layout:
    #   col 0: ref insert (RF='.') -> ref col 0
    #   cols 1..4: match (RF='xxxx') -> ref cols 1..4
    #   col 5: query insert (RF='.') -> query-only
    #   col 6: ref insert (RF='.') -> ref col 5
    #   cols 7..10: match (RF='xxxx') -> ref cols 6..9
    #   col 11: query insert (RF='.') -> query-only
    sto = tmp_path / "chunk.sto"
    sto.write_text(
        "# STOCKHOLM 1.0\n\n"
        "R1        aCGTA.\n"
        "R2        .CGTG.\n"
        "R3        tAGTA.\n"
        "Q_good    .CGTAa\n"
        "Q_degen   .NgTA.\n"
        "Q_poor    .CG...\n"
        "#=GC RF   .xxxx.\n\n"
        "R1        gCCAT.\n"
        "R2        .CCAA.\n"
        "R3        cGCAT.\n"
        "Q_good    .CCATt\n"
        "Q_degen   .CRAT.\n"
        "Q_poor    ......\n"
        "#=GC RF   .xxxx.\n"
        "//\n",
        encoding="utf-8",
    )

    rf_x_idx = np.asarray([1, 2, 3, 4, 7, 8, 9, 10], dtype=np.int32)
    ref_match_cols = _resolve_ref_match_columns_from_stockholm(
        stockholm_path=sto,
        rf_x_indices=rf_x_idx,
        ref_ids_ordered=ref_ids,
        ref_col_hashes=ref_hashes,
    )
    assert ref_match_cols.tolist() == [1, 2, 3, 4, 6, 7, 8, 9]

    kept, poor, parsed_rf_x = parse_stockholm_queries_streaming(
        stockholm_path=sto,
        query_raw_lengths={
            "Q_good": 10,   # 10 aligned bases (8 match + 2 insert) -> 10/10 = 1.0 >= 0.8
            "Q_degen": 8,   # 8 aligned bases -> 8/8 = 1.0 >= 0.8
            "Q_poor": 10,   # only 2 aligned bases -> 2/10 = 0.2 < 0.8 -> excluded!
        },
        alignment_columns=10,
        ref_match_cols=ref_match_cols,
        min_align=0.8,
    )

    assert parsed_rf_x.tolist() == rf_x_idx.tolist()
    assert set(kept.keys()) == {"Q_good", "Q_degen"}
    assert poor == ["Q_poor"]
    # Exact 10-column projection with '-' at ref-insert columns 0 and 5, insertions stripped
    assert kept["Q_good"] == "-CGTA-CCAT"
    assert kept["Q_degen"] == "-NGTA-CRAT"
    assert all(len(s) == 10 for s in kept.values())


# ---------------------------------------------------------------------------
# 3. Lean .jplace parser: max likelihood, max edge_num tie-break, lex sort
# ---------------------------------------------------------------------------

def test_jplace_single_placement_tie_break_compact_and_lex_sort(tmp_path: Path):
    jplace_in = tmp_path / "epa_result.jplace"
    jplace_out = tmp_path / "epa_result_parsed.jplace"

    payload = {
        "tree": "(R1:0.1{0},R2:0.2{1}){2};",
        "placements": [
            {
                # Tie in likelihood (-120.5): edge_num 7 MUST beat edge_num 3
                "p": [
                    [3, -120.5, 0.45, 0.01, 0.02],
                    [7, -120.5, 0.45, 0.03, 0.04],
                    [1, -130.0, 0.10, 0.05, 0.06],
                ],
                "n": ["ASV_Z"],
            },
            {
                # Clear max likelihood (-90.0 > -95.0) even though edge_num is smaller
                "p": [
                    [9, -95.0, 0.20, 0.01, 0.01],
                    [2, -90.0, 0.80, 0.02, 0.02],
                ],
                "nm": [["ASV_A", 1]],
            },
        ],
        "metadata": {"invocation": "epa-ng"},
        "version": 3,
        "fields": [
            "edge_num",
            "likelihood",
            "like_weight_ratio",
            "distal_length",
            "pendant_length",
        ],
    }
    jplace_in.write_text(json.dumps(payload, indent=4), encoding="utf-8")

    records = parse_and_filter_jplace(jplace_in, jplace_out, domain="bacteria")
    # Sorted lexicographically: ASV_A then ASV_Z
    assert [r.sequence for r in records] == ["ASV_A", "ASV_Z"]
    assert records[0].edge_num == 2
    assert records[0].lwr == pytest.approx(0.80)
    assert records[1].edge_num == 7  # tie-break max edge_num
    assert records[1].lwr == pytest.approx(0.45)

    # Compact output JSON (no indent=4 newlines)
    raw_out = jplace_out.read_text(encoding="utf-8")
    assert "\n" not in raw_out
    parsed_out = json.loads(raw_out)
    assert [p["n"][0] for p in parsed_out["placements"]] == ["ASV_A", "ASV_Z"]
    assert all(len(p["p"]) == 1 for p in parsed_out["placements"])
    assert parsed_out["placements"][1]["p"][0][0] == 7


def test_jplace_duplicate_asv_rejected(tmp_path: Path):
    jplace_in = tmp_path / "dup.jplace"
    jplace_out = tmp_path / "out.jplace"
    payload = {
        "tree": "(R1:0.1{0},R2:0.2{1}){2};",
        "placements": [
            {"p": [[0, -10.0, 1.0, 0.01, 0.01]], "n": ["ASV1"]},
            {"p": [[1, -12.0, 1.0, 0.01, 0.01]], "n": ["ASV1"]},
        ],
        "metadata": {},
        "version": 3,
        "fields": ["edge_num", "likelihood", "like_weight_ratio", "distal_length", "pendant_length"],
    }
    jplace_in.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate ASV"):
        parse_and_filter_jplace(jplace_in, jplace_out)


def test_jplace_streaming_metadata_fields_trap_and_placements_before_fields(tmp_path: Path):
    """
    Ensure streaming .jplace parser ignores any '"fields"' string or key inside
    metadata, handles 'placements' appearing BEFORE 'fields' with custom column
    order, and rejects empty 'placements: []' with RuntimeError.
    """
    jplace_in = tmp_path / "tricky.jplace"
    jplace_out = tmp_path / "tricky_out.jplace"

    # Non-default column order: likelihood is col 0, edge_num is col 2, lwr is col 1
    # AND placements comes BEFORE metadata (which contains a decoy "fields" entry!) and top-level fields.
    raw = (
        '{"tree":"(R1:0.1{0},R2:0.2{1}){2};",'
        '"placements":['
        '{"p":[[-10.0,0.4,5],[-10.0,0.4,9],[-20.0,0.2,1]],"n":["ASV_B"]},'
        '{"p":[[-5.0,0.9,2],[-8.0,0.1,8]],"nm":[["ASV_A",1]]}'
        '],'
        '"metadata":{"invocation":"epa-ng","fields":["wrong_a","wrong_b"],"note":"\\"fields\\":[\\"decoy\\"]"},'
        '"version":3,'
        '"fields":["likelihood","like_weight_ratio","edge_num"]}'
    )
    jplace_in.write_text(raw, encoding="utf-8")

    recs = parse_and_filter_jplace(jplace_in, jplace_out, domain="bacteria")
    assert [r.sequence for r in recs] == ["ASV_A", "ASV_B"]
    assert recs[0].edge_num == 2
    assert recs[0].lwr == pytest.approx(0.9)
    assert recs[1].edge_num == 9  # tie at likelihood=-10.0 broken by max edge_num (9 > 5)
    assert recs[1].lwr == pytest.approx(0.4)

    parsed_out = json.loads(jplace_out.read_text(encoding="utf-8"))
    assert parsed_out["fields"] == ["likelihood", "like_weight_ratio", "edge_num"]
    assert parsed_out["metadata"]["fields"] == ["wrong_a", "wrong_b"]
    assert [p["n"][0] for p in parsed_out["placements"]] == ["ASV_A", "ASV_B"]

    # Empty placements array MUST fail loudly with RuntimeError
    empty_in = tmp_path / "empty.jplace"
    empty_in.write_text(
        json.dumps(
            {
                "tree": "(R1:0.1{0},R2:0.2{1}){2};",
                "placements": [],
                "metadata": {},
                "version": 3,
                "fields": ["edge_num", "likelihood", "like_weight_ratio"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="0 placements"):
        parse_and_filter_jplace(empty_in, tmp_path / "empty_out.jplace")


def test_jplace_streaming_chunk_boundary_numbers_and_objects(tmp_path: Path, monkeypatch):
    """Force tiny 16-byte stream chunks so numbers, keys, and objects straddle buffer boundaries."""
    from pgptracker.inference import epa_placement

    orig_init = epa_placement._StreamingJsonReader.__init__

    def _tiny_init(self, fh, chunk_size=262144):
        orig_init(self, fh, chunk_size=16)

    monkeypatch.setattr(epa_placement._StreamingJsonReader, "__init__", _tiny_init)

    jplace_in = tmp_path / "chunked.jplace"
    jplace_out = tmp_path / "chunked_out.jplace"
    payload = {
        "tree": "(R1:0.123456{0},R2:0.654321{1}){2};",
        "placements": [
            {"p": [[12345, -987654.32109, 0.999123, 0.001234, 0.005678]], "n": ["ASV_2"]},
            {"p": [[67890, -123456.78901, 0.500001, 0.012345, 0.067890]], "n": ["ASV_1"]},
        ],
        "metadata": {"invocation": "epa-ng --test", "nested": {"fields": ["fake"]}},
        "version": 3,
        "fields": ["edge_num", "likelihood", "like_weight_ratio", "distal_length", "pendant_length"],
    }
    jplace_in.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    recs = parse_and_filter_jplace(jplace_in, jplace_out, domain="bacteria")
    assert [r.sequence for r in recs] == ["ASV_1", "ASV_2"]
    assert recs[0].edge_num == 67890
    assert recs[0].lwr == pytest.approx(0.500001)
    assert recs[1].edge_num == 12345
    assert recs[1].lwr == pytest.approx(0.999123)


def test_write_placement_summary_all_statuses(tmp_path: Path):
    out = tmp_path / "placement_summary.tsv"
    recs = [
        PlacementRecord("ASV_C", "poor_align", None, None, "bacteria"),
        PlacementRecord("ASV_A", "placed", 0.995, 42, "bacteria"),
        PlacementRecord("ASV_B", "unmatched", None, None, "bacteria"),
    ]
    write_placement_summary(recs, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sequence\tstatus\tlwr\tedge_num\tdomain"
    assert lines[1] == "ASV_A\tplaced\t0.995\t42\tbacteria"
    assert lines[2] == "ASV_B\tunmatched\tNA\tNA\tbacteria"
    assert lines[3] == "ASV_C\tpoor_align\tNA\tNA\tbacteria"


def test_slice_active_alignment_columns_trims_only_all_gap_query_cols(tmp_path: Path):
    ref_fa = tmp_path / "ref.fna"
    q_fa = tmp_path / "q.fna"
    work = tmp_path / "work"
    work.mkdir()

    ref_fa.write_text(">R1\nACGTCCAT\n>R2\nTGCAGGTA\n", encoding="utf-8")
    q_fa.write_text(">Q1\n--GTC---\n>Q2\n---TCC--\n", encoding="utf-8")

    r_out, q_out, n_active, n_total = _slice_active_alignment_columns(ref_fa, q_fa, work)
    assert (n_active, n_total) == (4, 8)  # cols 2, 3, 4, 5
    assert r_out.read_text(encoding="utf-8") == ">R1\nGTCC\n>R2\nCAGG\n"
    assert q_out.read_text(encoding="utf-8") == ">Q1\nGTC-\n>Q2\n-TCC\n"

    # When all columns are active, returns original paths without rewriting
    q_full = tmp_path / "q_full.fna"
    q_full.write_text(">Q1\nACGTCCAT\n", encoding="utf-8")
    r_same, q_same, n_act2, n_tot2 = _slice_active_alignment_columns(ref_fa, q_full, work)
    assert (n_act2, n_tot2) == (8, 8)
    assert r_same == ref_fa and q_same == q_full


def test_epa_ng_and_gappa_failure_surfaces_stderr_and_cleans_tmp(tmp_path: Path, monkeypatch):
    """Verify epa-ng/gappa CalledProcessError surfaces captured stderr and cleans work_dir."""
    import subprocess
    from pgptracker.inference import epa_placement

    ref_tree = tmp_path / "ref.tre"
    ref_msa = tmp_path / "ref.fna"
    q_msa = tmp_path / "q.fna"
    ref_model = tmp_path / "ref.model"
    ref_tree.write_text("(R1:0.1,R2:0.2);\n", encoding="utf-8")
    ref_msa.write_text(">R1\nACGT\n>R2\nTGCA\n", encoding="utf-8")
    q_msa.write_text(">Q1\nACGT\n", encoding="utf-8")
    ref_model.write_text("GTR+G\n", encoding="utf-8")

    def _fail_epa(cmd, **kwargs):
        raise subprocess.CalledProcessError(
            2, cmd, output="", stderr="EPA-ng fatal: invalid model specification"
        )

    monkeypatch.setattr(epa_placement, "run_tool_command", _fail_epa)
    work_root = tmp_path / "tmp_work"
    work_root.mkdir()

    with pytest.raises(RuntimeError, match="EPA-ng fatal: invalid model specification"):
        epa_placement.run_epa_ng_and_graft(
            ref_tree=ref_tree,
            ref_msa=ref_msa,
            query_msa=q_msa,
            ref_model=ref_model,
            output_tree=tmp_path / "placed.tre",
            placement_summary_path=tmp_path / "summary.tsv",
            tmp_dir=work_root,
            all_aligned_query_ids=["Q1"],
        )

    assert not (work_root / "epa_placement_bacteria").exists()

