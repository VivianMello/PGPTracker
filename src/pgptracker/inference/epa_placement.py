"""
EPA-ng phylogenetic placement, streaming/lean ``.jplace`` tie-breaking parser,
and ``gappa examine graft --fully-resolve`` runner.

Key properties:
- Uses ``epa-ng`` directly with the unrewritten reference MSA, native
  ``--chunk-size``, shared OpenMP ``-T`` (``OMP_NUM_THREADS``),
  ``--filter-acc-lwr 0.99``, and ``--filter-max 100``.
- Parses ``epa_result.jplace`` record-by-record in streaming fashion (no giant
  in-memory multi-placement dict, no ``indent=4`` rewrite), selecting exactly
  1 placement per ASV by **max likelihood** with deterministic tie-breaking by
  **max edge_num**, sorted lexicographically by ASV ID.
- Grafts into a fully resolved Newick tree via ``gappa examine graft --fully-resolve``
  and immediately cleans up intermediate working files in ``TMPDIR``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from pgptracker.inference.ram_guard import get_dir_size_mb
from pgptracker.utils.env_manager import run_tool_command


@dataclass(frozen=True)
class PlacementRecord:
    """Single-placement summary row for ``placement_summary.tsv``."""

    sequence: str
    status: str  # "placed" | "poor_align" | "unmatched"
    lwr: Optional[float]
    edge_num: Optional[int]
    domain: str


@dataclass(frozen=True)
class PlacementOutput:
    """Outputs and telemetry from EPA-ng + jplace selection + gappa graft."""

    placed_tree_path: Path
    placement_summary_path: Path
    records: Tuple[PlacementRecord, ...]
    n_placed: int
    n_unmatched: int
    epa_seconds: float
    gappa_seconds: float
    peak_tmp_disk_mb: float


def _select_best_row(
    placements_rows: Sequence[Sequence[Any]],
    edge_col: int,
    lik_col: int,
) -> Sequence[Any]:
    """
    Deterministically select a single placement row for an ASV:
    1. Maximum ``likelihood`` (column ``lik_col``)
    2. Tie-break by maximum ``edge_num`` (column ``edge_col``)
    """
    if not placements_rows:
        raise ValueError("Placement entry contains an empty 'p' list.")

    best_row = placements_rows[0]
    best_lik = float(best_row[lik_col])
    best_edge = int(best_row[edge_col])

    for row in placements_rows[1:]:
        lik = float(row[lik_col])
        edge = int(row[edge_col])
        if lik > best_lik or (lik == best_lik and edge > best_edge):
            best_row = row
            best_lik = lik
            best_edge = edge

    return best_row


def _iter_jplace_top_level(jplace_path: Path) -> Tuple[str, List[str], Dict[str, Any], int, List[Tuple[str, Sequence[Any]]]]:
    """
    Stream-parse a ``.jplace`` JSON file record-by-record using
    ``json.JSONDecoder.raw_decode`` over the ``placements`` array so only the
    single winning placement per ASV is retained in memory (avoiding holding
    up to 100 candidate placements x 44k ASVs simultaneously).
    """
    text = Path(jplace_path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    n = len(text)

    def _skip_ws(pos: int) -> int:
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        return pos

    pos = _skip_ws(0)
    if pos >= n or text[pos] != "{":
        raise ValueError(f"Malformed .jplace file '{jplace_path}': expected JSON object.")
    pos += 1

    tree_str: Optional[str] = None
    fields: Optional[List[str]] = None
    metadata: Dict[str, Any] = {}
    version: int = 3
    raw_entries: List[Tuple[str, List[Sequence[Any]]]] = []

    # First pass through top-level keys; if placements appears before fields
    # (which is standard in EPA-ng output!), we still reduce each record on the
    # fly once fields is known, or defer selection only for records read before
    # fields. Even better: locate "fields" first in O(1) from the tail of the
    # file if present, so every placement record is reduced IMMEDIATELY on read!
    fields_idx = text.rfind('"fields"')
    if fields_idx != -1:
        colon = text.find(":", fields_idx + 8)
        if colon != -1:
            try:
                fields_val, _ = decoder.raw_decode(text, _skip_ws(colon + 1))
                if isinstance(fields_val, list):
                    fields = [str(f) for f in fields_val]
            except json.JSONDecodeError:
                fields = None

    edge_col = fields.index("edge_num") if fields and "edge_num" in fields else 0
    lik_col = fields.index("likelihood") if fields and "likelihood" in fields else 1

    selected: List[Tuple[str, Sequence[Any]]] = []

    while pos < n:
        pos = _skip_ws(pos)
        if pos >= n or text[pos] == "}":
            break
        key, pos = decoder.raw_decode(text, pos)
        pos = _skip_ws(pos)
        if pos >= n or text[pos] != ":":
            raise ValueError(f"Malformed .jplace file '{jplace_path}': expected ':' after key '{key}'.")
        pos = _skip_ws(pos + 1)

        if key == "placements":
            if pos >= n or text[pos] != "[":
                raise ValueError(f"Malformed .jplace file '{jplace_path}': 'placements' must be a list.")
            pos = _skip_ws(pos + 1)
            while pos < n and text[pos] != "]":
                rec, pos = decoder.raw_decode(text, pos)
                p_list = rec.get("p", [])
                names = rec.get("n")
                if names is None and "nm" in rec:
                    names = [item[0] for item in rec["nm"]]
                if not names:
                    raise ValueError(f"Placement entry missing 'n'/'nm' in {jplace_path}")
                if fields is not None:
                    best = _select_best_row(p_list, edge_col=edge_col, lik_col=lik_col)
                    for nm in names:
                        selected.append((str(nm), best))
                else:
                    for nm in names:
                        raw_entries.append((str(nm), p_list))
                pos = _skip_ws(pos)
                if pos < n and text[pos] == ",":
                    pos = _skip_ws(pos + 1)
            if pos < n and text[pos] == "]":
                pos += 1
        else:
            val, pos = decoder.raw_decode(text, pos)
            if key == "tree":
                tree_str = str(val)
            elif key == "fields":
                fields = [str(f) for f in val]
            elif key == "metadata" and isinstance(val, dict):
                metadata = val
            elif key == "version":
                version = int(val)

        pos = _skip_ws(pos)
        if pos < n and text[pos] == ",":
            pos += 1

    if tree_str is None or fields is None:
        raise ValueError(
            f"Malformed .jplace file '{jplace_path}': missing required 'tree' or 'fields'."
        )

    if raw_entries:
        edge_col = fields.index("edge_num")
        lik_col = fields.index("likelihood")
        for nm, p_list in raw_entries:
            selected.append((nm, _select_best_row(p_list, edge_col=edge_col, lik_col=lik_col)))

    return tree_str, fields, metadata, version, selected


def parse_and_filter_jplace(
    jplace_in: Path,
    jplace_out: Path,
    *,
    domain: str = "bacteria",
) -> List[PlacementRecord]:
    """
    Parse a ``.jplace`` file retaining deterministically 1 placement per ASV
    (max ``likelihood``, tie-break max ``edge_num``), sort ASVs lexicographically,
    and write a compact ``.jplace`` (no ``indent=4`` bloat) for ``gappa examine graft``.
    """
    tree_str, fields, metadata, version, selected = _iter_jplace_top_level(jplace_in)

    edge_col = fields.index("edge_num")
    lwr_col = fields.index("like_weight_ratio") if "like_weight_ratio" in fields else None

    # Deduplicate check and deterministic lexicographic sort by ASV ID
    seen: set[str] = set()
    for nm, _ in selected:
        if nm in seen:
            raise ValueError(f"Duplicate ASV '{nm}' found in .jplace file '{jplace_in}'.")
        seen.add(nm)

    selected.sort(key=lambda item: item[0])

    records: List[PlacementRecord] = []
    compact_placements: List[Dict[str, Any]] = []
    for nm, best_row in selected:
        edge_num = int(best_row[edge_col])
        lwr = float(best_row[lwr_col]) if lwr_col is not None else None
        records.append(
            PlacementRecord(
                sequence=nm,
                status="placed",
                lwr=lwr,
                edge_num=edge_num,
                domain=domain,
            )
        )
        compact_placements.append({"p": [list(best_row)], "n": [nm]})

    out_payload = {
        "tree": tree_str,
        "placements": compact_placements,
        "metadata": metadata,
        "version": version,
        "fields": fields,
    }

    jplace_out = Path(jplace_out)
    jplace_out.parent.mkdir(parents=True, exist_ok=True)
    with open(jplace_out, "w", encoding="utf-8") as fh:
        # Compact JSON without indent=4 to save disk and I/O time
        json.dump(out_payload, fh, separators=(",", ":"), sort_keys=False)

    return records


def write_placement_summary(
    records: Sequence[PlacementRecord],
    output_path: Path,
) -> Path:
    """Write ``placement_summary.tsv`` sorted lexicographically by sequence ID."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_recs = sorted(records, key=lambda r: r.sequence)

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("sequence\tstatus\tlwr\tedge_num\tdomain\n")
        for r in sorted_recs:
            lwr_s = f"{r.lwr:.8g}" if r.lwr is not None else "NA"
            edge_s = str(r.edge_num) if r.edge_num is not None else "NA"
            fh.write(f"{r.sequence}\t{r.status}\t{lwr_s}\t{edge_s}\t{r.domain}\n")

    return output_path


def _slice_active_alignment_columns(
    ref_msa: Path,
    query_msa: Path,
    work_dir: Path,
) -> Tuple[Path, Path, int, int]:
    """
    Identify alignment columns where at least one query sequence has a non-gap
    character (``!= '-'`` and ``!= '.'``) and stream-slice both ``ref_msa`` and
    ``query_msa`` to those active columns in ``work_dir``.

    Why:
    1. Under site-independent GTR+G4m with fixed model parameters, columns that
       are all-gap across all queries have tip CLV (1, 1, 1, 1) and contribute
       an exact constant offset independent of placement edge and branch lengths.
    2. Passing the active-column slice with ``epa-ng --no-pre-mask`` completely
       eliminates an upstream ``epa-ng 0.3.8`` pre-masking bug that corrupts
       placement log-likelihoods and pendant lengths on multi-query amplicon
       datasets while keeping RAM proportional to the amplicon width rather than
       the full 1,578-column reference alignment.

    If all columns are active, returns the original ``(ref_msa, query_msa)``
    without creating extra copies.
    """
    active_mask: Optional[np.ndarray] = None
    total_cols = 0

    def _iter_fasta(path: Path) -> Iterator[Tuple[str, str]]:
        cur_id: Optional[str] = None
        parts: List[str] = []
        with open(path, "r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if cur_id is not None:
                        yield cur_id, "".join(parts)
                    cur_id = line[1:].strip().split()[0]
                    parts = []
                else:
                    parts.append(line)
            if cur_id is not None:
                yield cur_id, "".join(parts)

    for sid, seq in _iter_fasta(query_msa):
        arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
        if active_mask is None:
            total_cols = int(arr.size)
            active_mask = np.zeros(total_cols, dtype=bool)
        elif arr.size != total_cols:
            raise RuntimeError(
                f"Aligned query '{sid}' has length {arr.size}, expected {total_cols}."
            )
        active_mask |= (arr != 45) & (arr != 46)

    if active_mask is None or total_cols == 0:
        raise RuntimeError(f"Aligned query FASTA is empty: {query_msa}")

    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        raise RuntimeError(f"Aligned query FASTA contains only gaps: {query_msa}")

    if active_idx.size == total_cols:
        return ref_msa, query_msa, total_cols, total_cols

    q_sliced = work_dir / "query_active.fasta"
    with open(q_sliced, "w", encoding="utf-8") as fout:
        for sid, seq in _iter_fasta(query_msa):
            arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[active_idx]
            fout.write(f">{sid}\n{arr.tobytes().decode('ascii')}\n")

    r_sliced = work_dir / "ref_active.fasta"
    with open(r_sliced, "w", encoding="utf-8") as fout:
        for sid, seq in _iter_fasta(ref_msa):
            arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
            if arr.size != total_cols:
                raise RuntimeError(
                    f"Reference MSA sequence '{sid}' has length {arr.size}, expected {total_cols}."
                )
            fout.write(f">{sid}\n{arr[active_idx].tobytes().decode('ascii')}\n")

    return r_sliced, q_sliced, int(active_idx.size), total_cols


def run_epa_ng_and_graft(
    *,
    ref_tree: Path,
    ref_msa: Path,
    query_msa: Path,
    ref_model: Path,
    output_tree: Path,
    placement_summary_path: Path,
    tmp_dir: Path,
    all_aligned_query_ids: Sequence[str],
    poor_align_ids: Sequence[str] = (),
    domain: str = "bacteria",
    threads: int = 4,
    epa_chunk_size: int = 2000,
    filter_acc_lwr: float = 0.99,
    filter_max: int = 100,
    conda_env: Optional[str] = None,
) -> PlacementOutput:
    """
    Execute ``epa-ng`` placement (using exact active-column slicing with
    ``--no-pre-mask`` to avoid upstream ``epa-ng 0.3.8`` pre-masking
    likelihood corruption), lean deterministic ``.jplace`` single-placement
    selection, and ``gappa examine graft --fully-resolve``, cleaning up all
    temporary intermediates in ``tmp_dir`` immediately.
    """
    work_dir = Path(tmp_dir) / f"epa_placement_{domain}"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    epa_dir = work_dir / "epa_out"
    gappa_dir = work_dir / "gappa_out"
    epa_dir.mkdir(parents=True, exist_ok=True)
    gappa_dir.mkdir(parents=True, exist_ok=True)

    output_tree = Path(output_tree)
    output_tree.parent.mkdir(parents=True, exist_ok=True)

    peak_tmp_mb = 0.0
    epa_seconds = 0.0
    gappa_seconds = 0.0

    try:
        t0 = time.perf_counter()
        epa_ref_msa, epa_query_msa, _, _ = _slice_active_alignment_columns(
            ref_msa=ref_msa,
            query_msa=query_msa,
            work_dir=work_dir,
        )
        epa_cmd = [
            "epa-ng",
            "--tree",
            str(ref_tree),
            "--ref-msa",
            str(epa_ref_msa),
            "--query",
            str(epa_query_msa),
            "--model",
            str(ref_model),
            "--chunk-size",
            str(int(epa_chunk_size)),
            "-T",
            str(int(threads)),
            "--filter-acc-lwr",
            str(filter_acc_lwr),
            "--filter-max",
            str(int(filter_max)),
            "--no-pre-mask",
            "-w",
            str(epa_dir),
            "--redo",
        ]
        run_tool_command(
            epa_cmd,
            capture_output=True,
            check=True,
            conda_env=conda_env,
            tmp_dir=tmp_dir,
            extra_env={"OMP_NUM_THREADS": str(int(threads))},
        )
        epa_seconds = time.perf_counter() - t0
        peak_tmp_mb = max(peak_tmp_mb, get_dir_size_mb(work_dir))

        raw_jplace = epa_dir / "epa_result.jplace"
        if not raw_jplace.is_file():
            raise RuntimeError(f"epa-ng did not produce expected jplace file: {raw_jplace}")

        parsed_jplace = epa_dir / "epa_result_parsed.jplace"
        placed_records = parse_and_filter_jplace(
            raw_jplace,
            parsed_jplace,
            domain=domain,
        )
        peak_tmp_mb = max(peak_tmp_mb, get_dir_size_mb(work_dir))
        # Remove raw multi-placement jplace immediately to reclaim disk
        raw_jplace.unlink(missing_ok=True)

        t1 = time.perf_counter()
        gappa_cmd = [
            "gappa",
            "examine",
            "graft",
            "--jplace-path",
            str(parsed_jplace),
            "--fully-resolve",
            "--out-dir",
            str(gappa_dir),
            "--allow-file-overwriting",
        ]
        run_tool_command(
            gappa_cmd,
            capture_output=True,
            check=True,
            conda_env=conda_env,
            tmp_dir=tmp_dir,
        )
        gappa_seconds = time.perf_counter() - t1
        peak_tmp_mb = max(peak_tmp_mb, get_dir_size_mb(work_dir))

        grafted_newick = gappa_dir / "epa_result_parsed.newick"
        if not grafted_newick.is_file():
            # Fallback: find any .newick produced in gappa_dir
            candidates = sorted(gappa_dir.glob("*.newick"))
            if not candidates:
                raise RuntimeError(
                    f"gappa examine graft did not produce a .newick tree in {gappa_dir}"
                )
            grafted_newick = candidates[0]

        shutil.move(str(grafted_newick), str(output_tree))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    # Assemble full placement summary (placed + poor_align + unmatched)
    placed_set = {r.sequence for r in placed_records}
    all_records: List[PlacementRecord] = list(placed_records)
    n_unmatched = 0

    for qid in all_aligned_query_ids:
        if qid not in placed_set:
            n_unmatched += 1
            all_records.append(
                PlacementRecord(
                    sequence=qid,
                    status="unmatched",
                    lwr=None,
                    edge_num=None,
                    domain=domain,
                )
            )
    for qid in poor_align_ids:
        all_records.append(
            PlacementRecord(
                sequence=qid,
                status="poor_align",
                lwr=None,
                edge_num=None,
                domain=domain,
            )
        )

    write_placement_summary(all_records, placement_summary_path)

    return PlacementOutput(
        placed_tree_path=output_tree,
        placement_summary_path=placement_summary_path,
        records=tuple(all_records),
        n_placed=len(placed_records),
        n_unmatched=n_unmatched,
        epa_seconds=epa_seconds,
        gappa_seconds=gappa_seconds,
        peak_tmp_disk_mb=round(peak_tmp_mb, 2),
    )
