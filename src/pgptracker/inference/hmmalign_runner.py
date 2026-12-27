"""
Chunked streaming ``hmmalign --trim --dna --mapali`` runner.

Aligns study sequences against the external reference HMM + MSA in bounded-RAM
chunks using disk-backed ``TMPDIR``. Parses Stockholm output in streaming mode,
verifies exact reference alignment column mapping via ``#=GC RF`` and column
fingerprints, strips insertion columns so every kept query matches the exact
``alignment_columns`` of ``ref_msa`` WITHOUT ever rewriting ``ref_msa`` in
Python, and filters sequences below ``--min-align``.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import logging
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from pgptracker.utils.env_manager import run_tool_command
from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)

# Valid IUPAC DNA characters plus gap symbols (case-insensitive)
_VALID_DNA_CHARS = frozenset("ACGTRYKMSWBDHVNUXacgtrykmswbdhvnux.-")


@dataclass(frozen=True)
class AlignmentChunkResult:
    """Summary of chunked hmmalign execution."""

    aligned_query_fasta: Path
    n_input_asvs: int
    n_aligned_kept: int
    n_poor_align_excluded: int
    kept_ids: Tuple[str, ...]
    poor_align_ids: Tuple[str, ...]
    alignment_columns: int
    hmm_match_states: int
    peak_tmp_disk_mb: float


def _validate_dna_sequence(seq_id: str, seq: str, fasta_path: Path) -> None:
    """Validate that a FASTA sequence is non-empty and uses valid IUPAC DNA/gap characters."""
    if not seq:
        raise ValueError(f"Empty sequence for FASTA header '{seq_id}'.")
    invalid = set(seq) - _VALID_DNA_CHARS
    if invalid:
        sample = "".join(sorted(invalid)[:10])
        raise ValueError(
            f"Invalid DNA/IUPAC character(s) {sample!r} in sequence '{seq_id}' of {fasta_path}."
        )


def read_fasta_records(fasta_path: Path) -> List[Tuple[str, str]]:
    """
    Read FASTA records (plain or ``.gz``) validating unique non-empty IDs,
    whitespace-free headers, and non-empty valid DNA/IUPAC sequences.
    """
    fasta_path = Path(fasta_path)
    if not fasta_path.is_file():
        raise FileNotFoundError(f"Input FASTA file not found: {fasta_path}")
    if fasta_path.stat().st_size == 0:
        raise ValueError(f"Input FASTA file is empty: {fasta_path}")

    opener = gzip.open if fasta_path.suffix.lower() == ".gz" else open
    records: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    cur_id: Optional[str] = None
    cur_chunks: List[str] = []

    with opener(fasta_path, "rt", encoding="utf-8") as fh:
        for line_num, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    seq = "".join(cur_chunks)
                    _validate_dna_sequence(cur_id, seq, fasta_path)
                    records.append((cur_id, seq))
                header = line[1:].strip()
                if not header:
                    raise ValueError(f"Empty FASTA header at line {line_num} in {fasta_path}")
                # Use first whitespace-delimited token as canonical sequence ID
                seq_id = header.split()[0]
                if seq_id in seen:
                    raise ValueError(
                        f"Duplicate sequence ID '{seq_id}' detected in input FASTA {fasta_path}."
                    )
                seen.add(seq_id)
                cur_id = seq_id
                cur_chunks = []
            else:
                if cur_id is None:
                    raise ValueError(
                        f"Malformed FASTA {fasta_path}: sequence data before header at line {line_num}."
                    )
                cur_chunks.append(line)

        if cur_id is not None:
            seq = "".join(cur_chunks)
            _validate_dna_sequence(cur_id, seq, fasta_path)
            records.append((cur_id, seq))

    if not records:
        raise ValueError(f"No sequences found in FASTA file: {fasta_path}")
    return records


def _normalize_ref_bytes(seq: str) -> np.ndarray:
    """Convert sequence string to uppercase ASCII uint8 array with '.' normalized to '-'."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    lower = (arr >= 97) & (arr <= 122)
    arr[lower] -= 32
    arr[arr == 46] = 45  # '.' -> '-'
    return arr


def compute_ref_msa_column_fingerprints(
    ref_msa_path: Path,
    expected_columns: int,
) -> Tuple[List[str], np.ndarray]:
    """
    Stream ``ref_msa_path`` once in O(alignment_columns) memory to verify exact
    column width and compute deterministic 64-bit column fingerprints across all
    reference sequences.
    """
    ref_msa_path = Path(ref_msa_path)
    opener = gzip.open if ref_msa_path.suffix.lower() == ".gz" else open

    col_hashes = np.full(expected_columns, np.uint64(1469598103934665603), dtype=np.uint64)
    prime = np.uint64(1099511628211)
    ref_ids: List[str] = []
    cur_id: Optional[str] = None
    cur_parts: List[str] = []

    def _consume(sid: str, seq_str: str) -> None:
        if len(seq_str) != expected_columns:
            raise RuntimeError(
                f"Reference MSA '{ref_msa_path}' sequence '{sid}' has length {len(seq_str)}, "
                f"expected manifest alignment_columns={expected_columns}."
            )
        arr = _normalize_ref_bytes(seq_str)
        # FNV-1a 64-bit vectorized column update
        np.bitwise_xor(col_hashes, arr.astype(np.uint64), out=col_hashes)
        with np.errstate(over="ignore"):
            np.multiply(col_hashes, prime, out=col_hashes)
        ref_ids.append(sid)

    with opener(ref_msa_path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    _consume(cur_id, "".join(cur_parts))
                cur_id = line[1:].strip().split()[0]
                cur_parts = []
            else:
                cur_parts.append(line)
        if cur_id is not None:
            _consume(cur_id, "".join(cur_parts))

    if not ref_ids:
        raise RuntimeError(f"Reference MSA is empty: {ref_msa_path}")

    return ref_ids, col_hashes


def _read_stockholm_rf_string(stockholm_path: Path) -> str:
    """Stream Stockholm file to extract the concatenated ``#=GC RF`` annotation."""
    rf_parts: List[str] = []
    saw_header = False
    saw_end = False

    with open(stockholm_path, "r", encoding="utf-8") as fh:
        for line_idx, raw in enumerate(fh):
            line = raw.rstrip("\r\n")
            if line_idx == 0:
                if "# STOCKHOLM" not in line:
                    raise RuntimeError(
                        f"Invalid Stockholm file '{stockholm_path}': missing '# STOCKHOLM' header."
                    )
                saw_header = True
                continue
            if not line:
                continue
            if line.startswith("//"):
                saw_end = True
                continue
            if line.startswith("#=GC "):
                parts = line.split()
                if len(parts) >= 3 and parts[1] == "RF":
                    rf_parts.append(parts[2])

    if not saw_header or not saw_end:
        raise RuntimeError(
            f"Truncated Stockholm file '{stockholm_path}': missing header or '//' terminator."
        )
    rf = "".join(rf_parts)
    if not rf:
        raise RuntimeError(
            f"Stockholm file '{stockholm_path}' did not contain '#=GC RF' match-column annotation."
        )
    return rf


def _resolve_ref_match_columns_from_stockholm(
    stockholm_path: Path,
    rf_x_indices: np.ndarray,
    ref_ids_ordered: Sequence[str],
    ref_col_hashes: np.ndarray,
    *,
    total_sto_cols: Optional[int] = None,
) -> np.ndarray:
    """
    Map the ``M`` ``#=GC RF == 'x'`` columns of ``stockholm_path`` monotonically
    to their exact 0-based column indices in ``ref_msa`` (length ``alignment_columns``)
    using streaming 64-bit column fingerprints (O(M) RAM, zero MSA rewriting).
    """
    n_ref_cols = int(ref_col_hashes.size)
    m = int(rf_x_indices.size)
    if m == n_ref_cols:
        return np.arange(n_ref_cols, dtype=np.int32)
    if m > n_ref_cols:
        raise RuntimeError(
            f"HMM match columns ({m}) exceed reference MSA alignment_columns ({n_ref_cols})."
        )

    if total_sto_cols is None:
        total_sto_cols = len(_read_stockholm_rf_string(stockholm_path))

    # Map global Stockholm column -> match column index [0..m-1], -1 for non-match
    sto_to_match = np.full(total_sto_cols, -1, dtype=np.int32)
    sto_to_match[rf_x_indices] = np.arange(m, dtype=np.int32)

    ref_id_to_order = {sid: idx for idx, sid in enumerate(ref_ids_ordered)}
    sto_col_hashes = np.full(m, np.uint64(1469598103934665603), dtype=np.uint64)
    prime = np.uint64(1099511628211)

    block_offset = 0
    seen_in_block = 0
    n_ref_expected = len(ref_ids_ordered)
    block_len = 0
    order_verified = True

    with open(stockholm_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("//"):
                if block_len > 0:
                    if seen_in_block != n_ref_expected:
                        order_verified = False
                        break
                    block_offset += block_len
                    block_len = 0
                    seen_in_block = 0
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            sid, seg = parts[0], parts[1]
            if block_len == 0:
                block_len = len(seg)
            ref_pos = ref_id_to_order.get(sid)
            if ref_pos is None:
                continue
            if ref_pos != seen_in_block:
                order_verified = False
                break
            seen_in_block += 1

            # Extract only match positions inside this block
            seg_map = sto_to_match[block_offset : block_offset + len(seg)]
            local_mask = seg_map >= 0
            if np.any(local_mask):
                arr = _normalize_ref_bytes(seg)[local_mask].astype(np.uint64)
                m_idx = seg_map[local_mask]
                sto_col_hashes[m_idx] ^= arr
                with np.errstate(over="ignore"):
                    sto_col_hashes[m_idx] *= prime

    if not order_verified:
        return _resolve_ref_match_columns_fallback(
            stockholm_path=stockholm_path,
            rf_x_indices=rf_x_indices,
            ref_ids_ordered=ref_ids_ordered,
            ref_col_hashes=ref_col_hashes,
        )

    # Match the M Stockholm RF=='x' column hashes monotonically into ref_col_hashes
    match_cols = np.empty(m, dtype=np.int32)
    j = 0
    for k in range(m):
        target = sto_col_hashes[k]
        while j < n_ref_cols and ref_col_hashes[j] != target:
            j += 1
        if j >= n_ref_cols:
            raise RuntimeError(
                f"Failed to align HMM match column {k}/{m} back to reference MSA "
                f"({n_ref_cols} columns). Ensure ref_hmm was built from ref_msa."
            )
        match_cols[k] = j
        j += 1

    return match_cols


def _resolve_ref_match_columns_fallback(
    stockholm_path: Path,
    rf_x_indices: np.ndarray,
    ref_ids_ordered: Sequence[str],
    ref_col_hashes: np.ndarray,
) -> np.ndarray:
    """Order-independent fallback using buffered subset of reference sequences."""
    sample_ids = list(ref_ids_ordered[:64])
    sample_set = set(sample_ids)
    seqs: Dict[str, List[str]] = {sid: [] for sid in sample_ids}

    with open(stockholm_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\r\n")
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0] in sample_set:
                seqs[parts[0]].append(parts[1])

    m = int(rf_x_indices.size)
    prime = np.uint64(1099511628211)
    sto_col_hashes = np.full(m, np.uint64(1469598103934665603), dtype=np.uint64)
    for sid in sample_ids:
        arr = _normalize_ref_bytes("".join(seqs[sid]))[rf_x_indices].astype(np.uint64)
        sto_col_hashes ^= arr
        with np.errstate(over="ignore"):
            sto_col_hashes *= prime

    # Match against ref_col_hashes only if full ref set was <= 64
    if len(ref_ids_ordered) <= 64:
        n_ref_cols = int(ref_col_hashes.size)
        match_cols = np.empty(m, dtype=np.int32)
        j = 0
        for k in range(m):
            target = sto_col_hashes[k]
            while j < n_ref_cols and ref_col_hashes[j] != target:
                j += 1
            if j >= n_ref_cols:
                raise RuntimeError("Failed to match HMM columns in fallback mode.")
            match_cols[k] = j
            j += 1
        return match_cols

    raise RuntimeError(
        "Reference sequences in hmmalign --mapali Stockholm output were not in ref_msa order."
    )


def _scan_stockholm_rf_and_queries(
    stockholm_path: Path,
    query_ids: Sequence[str],
) -> Tuple[str, Dict[str, List[str]]]:
    """
    Single-pass streaming scan of a Stockholm file collecting ``#=GC RF`` and
    only the requested query sequences (skipping all reference sequences).
    """
    query_id_set = set(query_ids)
    query_parts: Dict[str, List[str]] = {qid: [] for qid in query_ids}
    rf_parts: List[str] = []
    saw_header = False
    saw_end = False

    with open(stockholm_path, "r", encoding="utf-8") as fh:
        for line_idx, raw in enumerate(fh):
            line = raw.rstrip("\r\n")
            if line_idx == 0:
                if "# STOCKHOLM" not in line:
                    raise RuntimeError(
                        f"Invalid Stockholm file '{stockholm_path}': missing '# STOCKHOLM' header."
                    )
                saw_header = True
                continue
            if not line:
                continue
            if line.startswith("//"):
                saw_end = True
                continue
            if line.startswith("#=GC "):
                parts = line.split()
                if len(parts) >= 3 and parts[1] == "RF":
                    rf_parts.append(parts[2])
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0] in query_id_set:
                query_parts[parts[0]].append(parts[1])

    if not saw_header or not saw_end:
        raise RuntimeError(
            f"Truncated Stockholm file '{stockholm_path}': missing header or '//' terminator."
        )
    rf = "".join(rf_parts)
    if not rf:
        raise RuntimeError(
            f"Stockholm file '{stockholm_path}' did not contain '#=GC RF' match-column annotation."
        )
    return rf, query_parts


def _project_stockholm_queries(
    *,
    stockholm_path: Path,
    rf_str: str,
    rf_x_indices: np.ndarray,
    query_parts: Dict[str, List[str]],
    query_raw_lengths: Dict[str, int],
    alignment_columns: int,
    ref_match_cols: Optional[np.ndarray],
    min_align: float,
) -> Tuple[Dict[str, str], List[str]]:
    """Filter queries by ``min_align`` and project ``RF == 'x'`` onto ``ref_msa`` columns."""
    m = int(rf_x_indices.size)
    if m == 0:
        raise RuntimeError(f"No match columns ('x') found in #=GC RF of {stockholm_path}")

    if ref_match_cols is None:
        if m != alignment_columns:
            raise RuntimeError(
                f"Stockholm RF match-column count ({m}) != expected alignment_columns "
                f"({alignment_columns}) and no ref_match_cols map was provided."
            )
        target_cols = np.arange(alignment_columns, dtype=np.int32)
    else:
        if int(ref_match_cols.size) != m:
            raise RuntimeError(
                f"Stockholm RF match-column count ({m}) != ref_match_cols length ({ref_match_cols.size})."
            )
        target_cols = ref_match_cols

    kept: Dict[str, str] = {}
    poor: List[str] = []
    total_sto_len = len(rf_str)

    for qid, raw_len in query_raw_lengths.items():
        full_aln = "".join(query_parts[qid])
        if len(full_aln) != total_sto_len:
            raise RuntimeError(
                f"Aligned query '{qid}' in {stockholm_path} has length {len(full_aln)}, "
                f"expected Stockholm width {total_sto_len}."
            )
        # Count aligned non-gap bases across the trimmed Stockholm sequence
        aligned_bases = len(full_aln.replace("-", "").replace(".", ""))
        if raw_len == 0 or aligned_bases < raw_len * min_align:
            poor.append(qid)
            continue

        # Project RF=='x' match states onto the exact alignment_columns grid of ref_msa
        aln_bytes = _normalize_ref_bytes(full_aln)
        projected_match = aln_bytes[rf_x_indices]
        if not np.any(projected_match != 45):
            logger.warning(
                "Query '%s' has 0 non-gap bases in HMM match columns (RF=='x') after "
                "stripping insertions; excluding to avoid passing an all-gap sequence to epa-ng.",
                qid,
            )
            poor.append(qid)
            continue

        out_buf = np.full(alignment_columns, 45, dtype=np.uint8)  # '-'
        out_buf[target_cols] = projected_match
        aligned_fixed = out_buf.tobytes().decode("ascii")
        if len(aligned_fixed) != alignment_columns:
            raise RuntimeError(
                f"Projected alignment width mismatch for '{qid}': "
                f"{len(aligned_fixed)} != {alignment_columns}"
            )
        kept[qid] = aligned_fixed

    return kept, poor


def parse_stockholm_queries_streaming(
    stockholm_path: Path,
    query_raw_lengths: Dict[str, int],
    alignment_columns: int,
    ref_match_cols: Optional[np.ndarray] = None,
    min_align: float = 0.8,
) -> Tuple[Dict[str, str], List[str], np.ndarray]:
    """
    Stream a Stockholm alignment file in a single pass keeping ONLY query
    sequences (skipping all reference sequences), filtering by ``min_align``
    and non-empty HMM match-column projection, and projecting each kept query's
    ``#=GC RF == 'x'`` match columns onto the exact ``alignment_columns``
    coordinate grid of ``ref_msa``.

    Returns:
        ``(kept_aligned_seqs, poor_align_ids, rf_x_indices)``
    """
    rf_str, query_parts = _scan_stockholm_rf_and_queries(
        stockholm_path=stockholm_path,
        query_ids=list(query_raw_lengths.keys()),
    )
    rf_x_indices = np.asarray([i for i, ch in enumerate(rf_str) if ch == "x"], dtype=np.int32)
    kept, poor = _project_stockholm_queries(
        stockholm_path=stockholm_path,
        rf_str=rf_str,
        rf_x_indices=rf_x_indices,
        query_parts=query_parts,
        query_raw_lengths=query_raw_lengths,
        alignment_columns=alignment_columns,
        ref_match_cols=ref_match_cols,
        min_align=min_align,
    )
    return kept, poor, rf_x_indices


@profile_memory
def run_hmmalign_chunked(
    *,
    query_fasta: Path,
    ref_msa: Path,
    ref_hmm: Path,
    output_aligned_fasta: Path,
    tmp_dir: Path,
    alignment_columns: int,
    expected_hmm_match_states: Optional[int] = None,
    min_align: float = 0.8,
    chunk_size: int = 2000,
    conda_env: Optional[str] = None,
    records: Optional[Sequence[Tuple[str, str]]] = None,
) -> AlignmentChunkResult:
    """
    Run chunked ``hmmalign --trim --dna --mapali`` via PATH-first execution,
    streaming Stockholm outputs (2 passes on chunk 0, 1 pass on chunks 1+) and
    writing a single fixed-width aligned query FASTA whose sequences match
    ``ref_msa`` column count (``alignment_columns``).
    """
    query_records: Sequence[Tuple[str, str]] = (
        records if records is not None else read_fasta_records(query_fasta)
    )
    n_input = len(query_records)
    if n_input == 0:
        raise ValueError(f"No sequences provided for hmmalign: {query_fasta}")

    ref_ids_ordered, ref_col_hashes = compute_ref_msa_column_fingerprints(
        ref_msa_path=ref_msa,
        expected_columns=alignment_columns,
    )
    ref_id_set = set(ref_ids_ordered)
    collisions = [sid for sid, _ in query_records if sid in ref_id_set]
    if collisions:
        preview = ", ".join(collisions[:5])
        suffix = f" (+{len(collisions) - 5} more)" if len(collisions) > 5 else ""
        raise ValueError(
            f"Query sequence ID(s) collide with reference MSA ID(s): {preview}{suffix}. "
            "Rename colliding query IDs before running inference."
        )

    work_dir = Path(tmp_dir) / "hmmalign_chunks"
    work_dir.mkdir(parents=True, exist_ok=True)
    output_aligned_fasta = Path(output_aligned_fasta)
    output_aligned_fasta.parent.mkdir(parents=True, exist_ok=True)

    kept_ids: List[str] = []
    poor_ids: List[str] = []
    ref_match_cols: Optional[np.ndarray] = None
    observed_match_states = 0
    peak_tmp_mb = 0.0

    try:
        with open(output_aligned_fasta, "w", encoding="utf-8") as out_fa:
            for chunk_idx, start in enumerate(range(0, n_input, chunk_size)):
                chunk_records = query_records[start : start + chunk_size]
                chunk_in = work_dir / f"chunk_{chunk_idx:05d}.fna"
                chunk_sto = work_dir / f"chunk_{chunk_idx:05d}.sto"

                raw_lengths: Dict[str, int] = {}
                with open(chunk_in, "w", encoding="utf-8") as f_in:
                    for sid, seq in chunk_records:
                        ungapped_len = len(seq.replace("-", "").replace(".", ""))
                        raw_lengths[sid] = ungapped_len
                        f_in.write(f">{sid}\n{seq}\n")

                try:
                    cmd = [
                        "hmmalign",
                        "--trim",
                        "--dna",
                        "--mapali",
                        str(ref_msa),
                        "--informat",
                        "FASTA",
                        "-o",
                        str(chunk_sto),
                        str(ref_hmm),
                        str(chunk_in),
                    ]
                    try:
                        run_tool_command(
                            cmd,
                            capture_output=True,
                            check=True,
                            conda_env=conda_env,
                            tmp_dir=tmp_dir,
                        )
                    except subprocess.CalledProcessError as exc:
                        detail = (exc.stderr or exc.stdout or "(no stderr/stdout captured)").strip()
                        if len(detail) > 2000:
                            detail = "..." + detail[-2000:]
                        raise RuntimeError(
                            f"hmmalign failed on chunk {chunk_idx} with exit code {exc.returncode}: {detail}"
                        ) from exc

                    # Track peak chunk disk usage in tmp_dir before cleanup
                    cur_mb = (
                        (chunk_in.stat().st_size if chunk_in.exists() else 0)
                        + (chunk_sto.stat().st_size if chunk_sto.exists() else 0)
                    ) / (1024 ** 2)
                    if cur_mb > peak_tmp_mb:
                        peak_tmp_mb = cur_mb

                    # Pass 1: single scan extracting #=GC RF and chunk query sequences
                    rf_str, query_parts = _scan_stockholm_rf_and_queries(
                        stockholm_path=chunk_sto,
                        query_ids=list(raw_lengths.keys()),
                    )
                    rf_x_idx = np.asarray(
                        [i for i, ch in enumerate(rf_str) if ch == "x"],
                        dtype=np.int32,
                    )

                    # On first chunk only (Pass 2): map #=GC RF=='x' to ref_msa columns
                    if ref_match_cols is None:
                        observed_match_states = int(rf_x_idx.size)
                        if (
                            expected_hmm_match_states is not None
                            and observed_match_states != expected_hmm_match_states
                        ):
                            raise RuntimeError(
                                f"HMM match state count ({observed_match_states}) != "
                                f"manifest hmm_match_states ({expected_hmm_match_states})."
                            )
                        ref_match_cols = _resolve_ref_match_columns_from_stockholm(
                            stockholm_path=chunk_sto,
                            rf_x_indices=rf_x_idx,
                            ref_ids_ordered=ref_ids_ordered,
                            ref_col_hashes=ref_col_hashes,
                            total_sto_cols=len(rf_str),
                        )

                    kept_chunk, poor_chunk = _project_stockholm_queries(
                        stockholm_path=chunk_sto,
                        rf_str=rf_str,
                        rf_x_indices=rf_x_idx,
                        query_parts=query_parts,
                        query_raw_lengths=raw_lengths,
                        alignment_columns=alignment_columns,
                        ref_match_cols=ref_match_cols,
                        min_align=min_align,
                    )

                    for sid, _ in chunk_records:
                        if sid in kept_chunk:
                            out_fa.write(f">{sid}\n{kept_chunk[sid]}\n")
                            kept_ids.append(sid)
                    poor_ids.extend(poor_chunk)
                finally:
                    chunk_in.unlink(missing_ok=True)
                    chunk_sto.unlink(missing_ok=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    if poor_ids:
        preview = ", ".join(poor_ids[:10])
        suffix = f" (+{len(poor_ids) - 10} more)" if len(poor_ids) > 10 else ""
        logger.warning(
            "Excluded %d/%d sequences failing --min-align %.3f: %s%s",
            len(poor_ids),
            n_input,
            min_align,
            preview,
            suffix,
        )

    if not kept_ids:
        raise RuntimeError(
            f"All {n_input} input sequences aligned poorly to the reference HMM "
            f"(--min-align {min_align}). No sequences remain for phylogenetic placement."
        )

    return AlignmentChunkResult(
        aligned_query_fasta=output_aligned_fasta,
        n_input_asvs=n_input,
        n_aligned_kept=len(kept_ids),
        n_poor_align_excluded=len(poor_ids),
        kept_ids=tuple(kept_ids),
        poor_align_ids=tuple(poor_ids),
        alignment_columns=alignment_columns,
        hmm_match_states=observed_match_states,
        peak_tmp_disk_mb=round(peak_tmp_mb, 2),
    )
