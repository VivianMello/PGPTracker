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

