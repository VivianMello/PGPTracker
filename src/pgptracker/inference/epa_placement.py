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
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, TextIO, Tuple

import numpy as np

from pgptracker.inference.ram_guard import get_dir_size_mb
from pgptracker.utils.env_manager import format_subprocess_error, run_tool_command
from pgptracker.utils.profiling_tools.profiler import profile_memory


@dataclass(frozen=True)
class PlacementRecord:
    """Single-placement summary row for ``placement_summary.tsv``."""

    sequence: str
    status: str  # "placed" | "poor_align" | "unmatched"
    lwr: Optional[float]
    edge_num: Optional[int]
    domain: str
    alt_domain_nsti: Optional[float] = None
    bac_nsti: Optional[float] = None
    arc_nsti: Optional[float] = None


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
    raw_best_lik = float(best_row[lik_col])
    best_lik = raw_best_lik if np.isfinite(raw_best_lik) else -np.inf
    best_edge = int(best_row[edge_col])

    for row in placements_rows[1:]:
        raw_lik = float(row[lik_col])
        lik = raw_lik if np.isfinite(raw_lik) else -np.inf
        edge = int(row[edge_col])
        if lik > best_lik or (lik == best_lik and edge > best_edge):
            best_row = row
            best_lik = lik
            best_edge = edge

    return best_row


class _StreamingJsonReader:
    """Bounded-memory streaming JSON reader over an open text file handle."""

    def __init__(self, fh: TextIO, chunk_size: int = 262144) -> None:
        self._fh = fh
        self._chunk_size = chunk_size
        self._decoder = json.JSONDecoder()
        self._buf = ""
        self._pos = 0
        self._eof = False

    def _fill(self) -> bool:
        if self._eof:
            return False
        if self._pos > 0:
            self._buf = self._buf[self._pos :]
            self._pos = 0
        chunk = self._fh.read(self._chunk_size)
        if not chunk:
            self._eof = True
            return False
        self._buf += chunk
        return True

    def skip_ws(self) -> None:
        while True:
            n = len(self._buf)
            while self._pos < n and self._buf[self._pos] in " \t\r\n":
                self._pos += 1
            if self._pos < n:
                return
            if not self._fill():
                return

    def peek(self) -> str:
        self.skip_ws()
        if self._pos >= len(self._buf):
            return ""
        return self._buf[self._pos]

    def consume(self, expected: str, context: str) -> None:
        ch = self.peek()
        if ch != expected:
            raise ValueError(
                f"Malformed .jplace ({context}): expected '{expected}', got '{ch or 'EOF'}'."
            )
        self._pos += 1

    def decode_value(self) -> Any:
        self.skip_ws()
        if self._pos >= len(self._buf):
            raise ValueError("Unexpected EOF while decoding JSON value.")
        first_ch = self._buf[self._pos]
        is_delimited = first_ch in ('"', "{", "[")
        while True:
            try:
                val, end_pos = self._decoder.raw_decode(self._buf, self._pos)
            except json.JSONDecodeError:
                if not self._fill():
                    raise
                continue
            # For numbers/booleans/null, ensure we didn't stop at a chunk boundary
            # before the remainder of the token has been read.
            if not is_delimited and end_pos == len(self._buf) and not self._eof:
                if self._fill():
                    continue
            self._pos = end_pos
            if self._pos >= self._chunk_size:
                self._buf = self._buf[self._pos :]
                self._pos = 0
            return val

    def skip_value(self) -> None:
        """Skip any JSON value in O(1) memory without materializing containers."""
        ch = self.peek()
        if not ch:
            raise ValueError("Unexpected EOF while skipping JSON value.")
        if ch not in ("[", "{"):
            self.decode_value()
            return
        depth = 0
        in_string = False
        escape = False
        while True:
            n = len(self._buf)
            while self._pos < n:
                c = self._buf[self._pos]
                self._pos += 1
                if in_string:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_string = False
                else:
                    if c == '"':
                        in_string = True
                    elif c == "[" or c == "{":
                        depth += 1
                    elif c == "]" or c == "}":
                        depth -= 1
                        if depth == 0:
                            if self._pos >= self._chunk_size:
                                self._buf = self._buf[self._pos :]
                                self._pos = 0
                            return
            if not self._fill():
                raise ValueError("Unexpected EOF while skipping JSON container.")


def _stream_placements_array(
    reader: _StreamingJsonReader,
    jplace_path: Path,
    edge_col: int,
    lik_col: int,
) -> List[Tuple[str, Sequence[Any]]]:
    """Stream each element of the top-level ``placements`` array, keeping only the winner."""
    reader.consume("[", f"{jplace_path}: 'placements' must be a list")
    selected: List[Tuple[str, Sequence[Any]]] = []
    while True:
        ch = reader.peek()
        if ch == "]":
            reader.consume("]", str(jplace_path))
            break
        if not ch:
            raise ValueError(f"Malformed .jplace file '{jplace_path}': unterminated 'placements' array.")
        rec = reader.decode_value()
        if not isinstance(rec, dict):
            raise ValueError(f"Malformed .jplace file '{jplace_path}': placement entry must be an object.")
        p_list = rec.get("p", [])
        names = rec.get("n")
        if names is None and "nm" in rec:
            names = [item[0] for item in rec["nm"]]
        if not names:
            raise ValueError(f"Placement entry missing 'n'/'nm' in {jplace_path}")
        best = _select_best_row(p_list, edge_col=edge_col, lik_col=lik_col)
        for nm in names:
            selected.append((str(nm), best))
        if reader.peek() == ",":
            reader.consume(",", str(jplace_path))
    return selected


def _iter_jplace_top_level(
    jplace_path: Path,
) -> Tuple[str, List[str], Dict[str, Any], int, List[Tuple[str, Sequence[Any]]]]:
    """
    Bounded-memory streaming parser for ``.jplace`` JSON files.

    Reads directly from the file handle in fixed-size chunks without ever
    loading the full raw `.jplace` string into RAM. If ``fields`` appears after
    ``placements`` (standard EPA-ng layout), pass 1 skips the ``placements``
    array in O(1) memory to read ``tree``, ``metadata``, ``version``, and
    ``fields``, and pass 2 streams ``placements`` directly, reducing each ASV
    to its single best placement immediately on read.
    """
    jplace_path = Path(jplace_path)
    tree_str: Optional[str] = None
    fields: Optional[List[str]] = None
    metadata: Dict[str, Any] = {}
    version: int = 3
    selected: List[Tuple[str, Sequence[Any]]] = []
    deferred_placements = False

    with open(jplace_path, "r", encoding="utf-8") as fh:
        reader = _StreamingJsonReader(fh)
        reader.consume("{", f"{jplace_path}: expected JSON object")

        while True:
            ch = reader.peek()
            if ch == "}" or not ch:
                break
            key = reader.decode_value()
            if not isinstance(key, str):
                raise ValueError(f"Malformed .jplace file '{jplace_path}': expected string key.")
            reader.consume(":", f"{jplace_path}: after key '{key}'")

            if key == "placements":
                if fields is not None:
                    if "edge_num" not in fields or "likelihood" not in fields:
                        raise ValueError(
                            f"Malformed .jplace file '{jplace_path}': 'fields' must contain "
                            f"'edge_num' and 'likelihood', got {fields}."
                        )
                    selected = _stream_placements_array(
                        reader,
                        jplace_path,
                        edge_col=fields.index("edge_num"),
                        lik_col=fields.index("likelihood"),
                    )
                else:
                    deferred_placements = True
                    reader.skip_value()
            else:
                val = reader.decode_value()
                if key == "tree":
                    tree_str = str(val)
                elif key == "fields":
                    if not isinstance(val, list):
                        raise ValueError(
                            f"Malformed .jplace file '{jplace_path}': 'fields' must be a list."
                        )
                    fields = [str(f) for f in val]
                elif key == "metadata" and isinstance(val, dict):
                    metadata = val
                elif key == "version":
                    version = int(val)

            if reader.peek() == ",":
                reader.consume(",", str(jplace_path))

        if tree_str is None or fields is None:
            raise ValueError(
                f"Malformed .jplace file '{jplace_path}': missing required 'tree' or 'fields'."
            )
        if "edge_num" not in fields or "likelihood" not in fields:
            raise ValueError(
                f"Malformed .jplace file '{jplace_path}': 'fields' must contain "
                f"'edge_num' and 'likelihood', got {fields}."
            )

        if deferred_placements:
            edge_col = fields.index("edge_num")
            lik_col = fields.index("likelihood")
            fh.seek(0)
            reader2 = _StreamingJsonReader(fh)
            reader2.consume("{", f"{jplace_path}: expected JSON object (pass 2)")
            while True:
                ch = reader2.peek()
                if ch == "}" or not ch:
                    break
                key = reader2.decode_value()
                reader2.consume(":", f"{jplace_path}: after key '{key}' (pass 2)")
                if key == "placements":
                    selected = _stream_placements_array(
                        reader2,
                        jplace_path,
                        edge_col=edge_col,
                        lik_col=lik_col,
                    )
                    break
                reader2.skip_value()
                if reader2.peek() == ",":
                    reader2.consume(",", str(jplace_path))

    return tree_str, fields, metadata, version, selected


def parse_and_filter_jplace(
    jplace_in: Path,
    jplace_out: Path,
    *,
    domain: str = "bacteria",
    allow_empty: bool = False,
) -> List[PlacementRecord]:
    """
    Parse a ``.jplace`` file retaining deterministically 1 placement per ASV
    (max ``likelihood``, tie-break max ``edge_num``), sort ASVs lexicographically,
    and write a compact ``.jplace`` (no ``indent=4`` bloat) for ``gappa examine graft``.
    """
    tree_str, fields, metadata, version, selected = _iter_jplace_top_level(jplace_in)
    if not selected:
        if allow_empty:
            return []
        raise RuntimeError(
            f"epa-ng produced 0 placements in '{jplace_in}'; refusing to pass an empty "
            ".jplace file to gappa/HSP."
        )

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
    jplace_out = Path(jplace_out)
    jplace_out.parent.mkdir(parents=True, exist_ok=True)
    with open(jplace_out, "w", encoding="utf-8") as fh:
        # Stream compact JSON directly (no indent=4 bloat, no full compact_placements list)
        fh.write('{"tree":')
        json.dump(tree_str, fh, separators=(",", ":"))
        fh.write(',"placements":[')
        for idx, (nm, best_row) in enumerate(selected):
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
            if idx > 0:
                fh.write(",")
            json.dump({"p": [list(best_row)], "n": [nm]}, fh, separators=(",", ":"))
        fh.write('],"metadata":')
        json.dump(metadata, fh, separators=(",", ":"))
        fh.write(',"version":')
        json.dump(version, fh, separators=(",", ":"))
        fh.write(',"fields":')
        json.dump(fields, fh, separators=(",", ":"))
        fh.write("}")

    return records


def write_placement_summary(
    records: Sequence[PlacementRecord],
    output_path: Path,
    *,
    include_domain_nsti: bool = False,
) -> Path:
    """Write ``placement_summary.tsv`` sorted lexicographically by sequence ID."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_recs = sorted(records, key=lambda r: r.sequence)

    with open(output_path, "w", encoding="utf-8") as fh:
        if include_domain_nsti:
            fh.write(
                "sequence\tstatus\tlwr\tedge_num\tdomain\t"
                "alt_domain_nsti\tbac_nsti\tarc_nsti\n"
            )
        else:
            fh.write("sequence\tstatus\tlwr\tedge_num\tdomain\n")
        for r in sorted_recs:
            lwr_s = f"{r.lwr:.8g}" if r.lwr is not None else "NA"
            edge_s = str(r.edge_num) if r.edge_num is not None else "NA"
            if include_domain_nsti:
                alt_s = f"{r.alt_domain_nsti:.8g}" if r.alt_domain_nsti is not None else "NA"
                bac_s = f"{r.bac_nsti:.8g}" if r.bac_nsti is not None else "NA"
                arc_s = f"{r.arc_nsti:.8g}" if r.arc_nsti is not None else "NA"
                fh.write(
                    f"{r.sequence}\t{r.status}\t{lwr_s}\t{edge_s}\t{r.domain}\t"
                    f"{alt_s}\t{bac_s}\t{arc_s}\n"
                )
            else:
                fh.write(f"{r.sequence}\t{r.status}\t{lwr_s}\t{edge_s}\t{r.domain}\n")

    return output_path


def _iter_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    """Stream (seq_id, seq) records from a plain or gzipped FASTA file."""
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    cur_id: Optional[str] = None
    parts: List[str] = []
    with opener(path, "rt", encoding="utf-8") as fh:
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


@profile_memory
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
    allow_empty: bool = False,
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
        try:
            run_tool_command(
                epa_cmd,
                capture_output=True,
                check=True,
                conda_env=conda_env,
                tmp_dir=tmp_dir,
                extra_env={"OMP_NUM_THREADS": str(int(threads))},
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(format_subprocess_error("epa-ng", exc)) from exc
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
            allow_empty=allow_empty,
        )
        peak_tmp_mb = max(peak_tmp_mb, get_dir_size_mb(work_dir))
        # Remove raw multi-placement jplace immediately to reclaim disk
        raw_jplace.unlink(missing_ok=True)

        if placed_records:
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
            try:
                run_tool_command(
                    gappa_cmd,
                    capture_output=True,
                    check=True,
                    conda_env=conda_env,
                    tmp_dir=tmp_dir,
                )
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(format_subprocess_error("gappa examine graft", exc)) from exc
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
