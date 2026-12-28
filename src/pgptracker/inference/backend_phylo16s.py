"""
PICRUSt2-independent hybrid 16S functional inference backend (``phylo16s_epang_pic``).

Orchestrates:
1. External database manifest SHA-256 verification (``manifest.py``)
2. RAM budget & ``TMPDIR`` filesystem guardrails (``ram_guard.py``)
3. Chunked streaming ``hmmalign --trim --dna --mapali`` (``hmmalign_runner.py``)
4. Chunked ``epa-ng`` placement + lean ``.jplace`` selection + ``gappa examine graft``
   (``epa_placement.py``)
5. Clean-room 2-pass O(|V|) NSTI and vectorized ``float64`` weighted PIC
   (``tree_io.py`` + ``hsp_native.py``)
6. Sequential multi-domain Bacteria + Archaea selection and streaming table merge
7. Provenance emission (``provenance.json``)

Zero runtime dependency on R, ``r-castor``, ``sepp``, ``pplacer``, ``picrust2``,
``joblib``, or ``ete3``.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import gzip
import logging
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import uuid

from pgptracker.inference.base import (
    BackendCapabilities,
    InferenceRequest,
    InferenceResult,
)
from pgptracker.inference.epa_placement import (
    PlacementRecord,
    run_epa_ng_and_graft,
    write_placement_summary,
)
from pgptracker.inference.hmmalign_runner import read_fasta_records, run_hmmalign_chunked
from pgptracker.inference.hsp_native import run_ko_hsp_streaming, run_marker_and_nsti_hsp
from pgptracker.inference.manifest import (
    DatabaseManifest,
    ManifestVerificationError,
    load_manifest,
    verify_manifest,
)
from pgptracker.inference.provenance import build_provenance, write_provenance
from pgptracker.inference.ram_guard import (
    DomainMemorySpec,
    get_dir_size_mb,
    get_process_tree_rss_mb,
    get_swap_used_mb,
    plan_resources,
    resolve_tmp_dir,
)
from pgptracker.inference.tree_io import count_newick_tips, read_newick_file
from pgptracker.utils.env_manager import find_executable, run_tool_command
from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)

BACKEND_NAME = "phylo16s_epang_pic"
BACKEND_VERSION = "1.1.0"


@dataclass(frozen=True)
class DomainCandidate:
    """Per-ASV placement and NSTI metrics for a single reference domain."""

    sequence: str
    domain: str
    nsti: float
    lwr: Optional[float]
    edge_num: Optional[int]


def resolve_domain_mode(
    manifest: DatabaseManifest,
    requested_mode: Optional[str] = None,
) -> Tuple[str, Tuple[str, ...]]:
    """
    Resolve effective domain mode (``dual_bac_arc`` vs ``single_bacteria``)
    and ordered tuple of active domains based on CLI preference and manifest.
    """
    available = set(manifest.domains.keys())
    if "bacteria" not in available:
        raise ManifestVerificationError(
            f"Database manifest {manifest.manifest_path} does not contain required "
            f"'bacteria' domain (available: {sorted(available)})."
        )

    if requested_mode == "single_bacteria":
        logger.info("Domain mode explicitly set to 'single_bacteria'.")
        return "single_bacteria", ("bacteria",)

    if requested_mode == "dual_bac_arc":
        if "archaea" not in available:
            raise ManifestVerificationError(
                f"Requested --domain-mode dual_bac_arc, but manifest {manifest.manifest_path} "
                f"only defines domain(s): {sorted(available)}. Build a dual-domain database "
                "with 'pgptracker db build' or pass --domain-mode single_bacteria."
            )
        logger.info("Domain mode set to 'dual_bac_arc' (bacteria + archaea).")
        return "dual_bac_arc", ("bacteria", "archaea")

    if requested_mode is not None:
        raise ValueError(
            f"Unsupported domain_mode {requested_mode!r}; expected 'dual_bac_arc', "
            "'single_bacteria', or None."
        )

    if "archaea" in available:
        logger.info(
            "Manifest includes 'bacteria' and 'archaea'; defaulting to domain_mode='dual_bac_arc'."
        )
        return "dual_bac_arc", ("bacteria", "archaea")

    logger.info(
        "Manifest does not include 'archaea' domain; defaulting to domain_mode='single_bacteria'."
    )
    return "single_bacteria", ("bacteria",)


def select_asv_domains(
    all_input_ids: Sequence[str],
    bac_candidates: Dict[str, DomainCandidate],
    arc_candidates: Dict[str, DomainCandidate],
    bac_aligned_ids: Set[str],
    arc_aligned_ids: Set[str],
) -> Tuple[List[str], List[str], List[PlacementRecord]]:
    """
    Assign each input ASV to ``bacteria``, ``archaea``, or unassigned.

    Rules:
    - Placed in only one domain -> assign that domain.
    - Placed in both domains -> assign the domain with lower ``metadata_NSTI``.
      Deterministic tie-break: higher ``lwr``, then ``bacteria``.
    - Placed in neither domain -> ``unmatched`` if aligned in either domain,
      else ``poor_align``.
    """
    bac_assigned: List[str] = []
    arc_assigned: List[str] = []
    records: List[PlacementRecord] = []

    for qid in sorted(all_input_ids):
        b = bac_candidates.get(qid)
        a = arc_candidates.get(qid)

        if b is not None and a is None:
            bac_assigned.append(qid)
            records.append(
                PlacementRecord(
                    sequence=qid,
                    status="placed",
                    lwr=b.lwr,
                    edge_num=b.edge_num,
                    domain="bacteria",
                    alt_domain_nsti=None,
                    bac_nsti=b.nsti,
                    arc_nsti=None,
                )
            )
        elif a is not None and b is None:
            arc_assigned.append(qid)
            records.append(
                PlacementRecord(
                    sequence=qid,
                    status="placed",
                    lwr=a.lwr,
                    edge_num=a.edge_num,
                    domain="archaea",
                    alt_domain_nsti=None,
                    bac_nsti=None,
                    arc_nsti=a.nsti,
                )
            )
        elif b is not None and a is not None:
            if a.nsti < b.nsti:
                winner = "archaea"
            elif b.nsti < a.nsti:
                winner = "bacteria"
            else:
                b_lwr = b.lwr if b.lwr is not None else -1.0
                a_lwr = a.lwr if a.lwr is not None else -1.0
                winner = "archaea" if a_lwr > b_lwr else "bacteria"

            if winner == "bacteria":
                bac_assigned.append(qid)
                records.append(
                    PlacementRecord(
                        sequence=qid,
                        status="placed",
                        lwr=b.lwr,
                        edge_num=b.edge_num,
                        domain="bacteria",
                        alt_domain_nsti=a.nsti,
                        bac_nsti=b.nsti,
                        arc_nsti=a.nsti,
                    )
                )
            else:
                arc_assigned.append(qid)
                records.append(
                    PlacementRecord(
                        sequence=qid,
                        status="placed",
                        lwr=a.lwr,
                        edge_num=a.edge_num,
                        domain="archaea",
                        alt_domain_nsti=b.nsti,
                        bac_nsti=b.nsti,
                        arc_nsti=a.nsti,
                    )
                )
        else:
            status = (
                "unmatched"
                if (qid in bac_aligned_ids or qid in arc_aligned_ids)
                else "poor_align"
            )
            records.append(
                PlacementRecord(
                    sequence=qid,
                    status=status,
                    lwr=None,
                    edge_num=None,
                    domain="unassigned",
                    alt_domain_nsti=None,
                    bac_nsti=None,
                    arc_nsti=None,
                )
            )

    return bac_assigned, arc_assigned, records


def _open_text_maybe_gz(path: Path, mode: str, compresslevel: int = 6):
    if path.suffix.lower() == ".gz":
        if "w" in mode:
            return gzip.open(path, mode, encoding="utf-8", compresslevel=compresslevel)
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def merge_marker_nsti_tables(
    domain_tables: Sequence[Tuple[Path, Set[str]]],
    output_path: Path,
) -> int:
    """
    Merge assigned rows from per-domain ``marker_nsti_predicted.tsv.gz`` files
    into a single lexicographically sorted file, verifying zero duplicate ASVs.
    """
    header: Optional[str] = None
    rows_by_seq: Dict[str, str] = {}

    for tbl_path, keep_ids in domain_tables:
        if not keep_ids:
            continue
        with _open_text_maybe_gz(tbl_path, "rt") as fh:
            hdr = fh.readline().rstrip("\r\n")
            if not hdr:
                raise ValueError(f"Empty marker_nsti table: {tbl_path}")
            if header is None:
                header = hdr
            elif hdr != header:
                raise ValueError(
                    f"Marker table column mismatch between domains: '{header}' vs '{hdr}'"
                )
            for line in fh:
                if not line.strip():
                    continue
                seq_id = line.split("\t", 1)[0]
                if seq_id not in keep_ids:
                    continue
                if seq_id in rows_by_seq:
                    raise ValueError(
                        f"Duplicate ASV '{seq_id}' encountered while merging marker_nsti tables."
                    )
                rows_by_seq[seq_id] = line.rstrip("\r\n")

    if header is None or not rows_by_seq:
        raise RuntimeError("No assigned rows available to write marker_nsti_predicted.tsv.gz.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _open_text_maybe_gz(output_path, "wt") as out_fh:
        out_fh.write(header + "\n")
        for seq_id in sorted(rows_by_seq.keys()):
            out_fh.write(rows_by_seq[seq_id] + "\n")

    return len(rows_by_seq)


@profile_memory
def merge_ko_predicted_tables(
    bac_ko_path: Path,
    arc_ko_path: Path,
    output_path: Path,
    *,
    compresslevel: int = 6,
) -> Tuple[int, int]:
    """
    Bounded-RAM streaming 2-way merge of two lexicographically sorted domain
    ``KO_predicted.tsv.gz`` tables over the sorted union of ``ko:`` columns.

    Missing KOs in either domain are filled with ``0.0``. Verifies zero
    duplicate ASV IDs across and within both input files.

    Returns ``(n_merged_queries, n_union_ko_cols)``.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        _open_text_maybe_gz(bac_ko_path, "rt") as f_bac,
        _open_text_maybe_gz(arc_ko_path, "rt") as f_arc,
    ):
        bac_hdr = f_bac.readline().rstrip("\r\n").split("\t")
        arc_hdr = f_arc.readline().rstrip("\r\n").split("\t")
        if len(bac_hdr) < 2 or len(arc_hdr) < 2:
            raise ValueError("KO_predicted tables must contain 'sequence' and >=1 KO column.")

        bac_cols = bac_hdr[1:]
        arc_cols = arc_hdr[1:]
        union_cols = sorted(set(bac_cols) | set(arc_cols))

        bac_col_idx = {col: idx + 1 for idx, col in enumerate(bac_cols)}
        arc_col_idx = {col: idx + 1 for idx, col in enumerate(arc_cols)}
        bac_map = [bac_col_idx.get(col, -1) for col in union_cols]
        arc_map = [arc_col_idx.get(col, -1) for col in union_cols]

        def _next_row(fh, expected_len: int) -> Optional[Tuple[str, List[str]]]:
            for raw in fh:
                stripped = raw.rstrip("\r\n")
                if not stripped:
                    continue
                parts = stripped.split("\t")
                if len(parts) != expected_len:
                    raise ValueError(
                        f"Malformed KO row: expected {expected_len} columns, got {len(parts)}."
                    )
                return parts[0], parts
            return None

        bac_row = _next_row(f_bac, len(bac_hdr))
        arc_row = _next_row(f_arc, len(arc_hdr))
        prev_bac_id: Optional[str] = None
        prev_arc_id: Optional[str] = None
        seen_ids: Set[str] = set()
        n_rows = 0

        with _open_text_maybe_gz(output_path, "wt", compresslevel=compresslevel) as f_out:
            f_out.write("sequence\t" + "\t".join(union_cols) + "\n")

            while bac_row is not None or arc_row is not None:
                take_bac = False
                if bac_row is not None and arc_row is not None:
                    if bac_row[0] == arc_row[0]:
                        raise ValueError(
                            f"Duplicate ASV '{bac_row[0]}' found in both bacterial and archaeal "
                            "KO_predicted tables."
                        )
                    take_bac = bac_row[0] < arc_row[0]
                elif bac_row is not None:
                    take_bac = True

                if take_bac:
                    assert bac_row is not None
                    seq_id, parts = bac_row
                    if prev_bac_id is not None and seq_id <= prev_bac_id:
                        raise ValueError(
                            f"Bacterial KO table is not strictly sorted/unique at '{seq_id}'."
                        )
                    prev_bac_id = seq_id
                    if seq_id in seen_ids:
                        raise ValueError(f"Duplicate ASV '{seq_id}' in merged KO table.")
                    seen_ids.add(seq_id)
                    out_vals = [parts[i] if i >= 0 else "0.0" for i in bac_map]
                    f_out.write(seq_id + "\t" + "\t".join(out_vals) + "\n")
                    n_rows += 1
                    bac_row = _next_row(f_bac, len(bac_hdr))
                else:
                    assert arc_row is not None
                    seq_id, parts = arc_row
                    if prev_arc_id is not None and seq_id <= prev_arc_id:
                        raise ValueError(
                            f"Archaeal KO table is not strictly sorted/unique at '{seq_id}'."
                        )
                    prev_arc_id = seq_id
                    if seq_id in seen_ids:
                        raise ValueError(f"Duplicate ASV '{seq_id}' in merged KO table.")
                    seen_ids.add(seq_id)
                    out_vals = [parts[i] if i >= 0 else "0.0" for i in arc_map]
                    f_out.write(seq_id + "\t" + "\t".join(out_vals) + "\n")
                    n_rows += 1
                    arc_row = _next_row(f_arc, len(arc_hdr))

    return n_rows, len(union_cols)


def _detect_tool_version(
    binary: str,
    version_args: List[str],
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Resolve binary path via PATH-first discovery and capture its version string."""
    resolved_path, mode = find_executable(binary, conda_env=conda_env)
    ver_str = "unknown"
    try:
        res = run_tool_command(
            [binary, *version_args],
            capture_output=True,
            check=False,
            conda_env=conda_env,
            tmp_dir=tmp_dir,
        )
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        for line in combined.splitlines():
            clean = line.strip()
            if not clean:
                continue
            if binary == "hmmalign":
                if "HMMER" in clean:
                    ver_str = clean.lstrip("# ").strip()
                    break
            else:
                ver_str = clean
                break
    except Exception:
        ver_str = "unknown"
    return {"path": resolved_path, "version": ver_str, "mode": mode}


class Phylo16SEpaNgPicBackend:
    """Hybrid 16S phylogenetic placement + native Python/NumPy/SciPy weighted PIC backend."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=BACKEND_NAME,
            version=BACKEND_VERSION,
            modality="amplicon_16s",
            produces_tree=True,
            supports_multi_domain=True,
            description=(
                "Chunked hmmalign + EPA-ng + gappa graft + native O(|V|) NSTI & "
                "float64 weighted PIC (PICRUSt2-independent, zero R/SEPP/pplacer; "
                "supports single_bacteria and dual_bac_arc modes)."
            ),
        )

    @profile_memory
    def run(self, request: InferenceRequest) -> InferenceResult:
        t_total_start = time.perf_counter()
        swap_start_mb = get_swap_used_mb()
        peak_rss_mb = get_process_tree_rss_mb()
        peak_tmp_mb = 0.0
        warnings: List[str] = []

        # 1. Resolve TMPDIR and check filesystem (/proc/mounts tmpfs/ramfs check)
        tmp_res = resolve_tmp_dir(
            tmp_dir=request.tmp_dir,
            strict_tmp_disk=request.strict_tmp_disk,
        )
        warnings.extend(tmp_res.warnings)

        # 2. Load manifest, resolve domain mode, and SHA-256 verify active domains BEFORE binaries
        manifest = load_manifest(
            db_dir=request.db_dir,
            db_manifest_path=request.db_manifest_path,
        )
        effective_domain_mode, active_domains = resolve_domain_mode(
            manifest,
            requested_mode=request.domain_mode,
        )
        verified_db = verify_manifest(manifest, domains_to_verify=active_domains)

        # 3. Validate input sequences once and inspect reference tree tip counts
        input_records = read_fasta_records(request.rep_seqs_path)
        n_input_asvs = len(input_records)
        all_input_ids = [sid for sid, _ in input_records]
        max_input_len = max((len(seq) for _, seq in input_records), default=0)

        domain_mem_specs: List[DomainMemorySpec] = []
        max_ref_tips = 0
        max_align_cols = 0
        for dom_name in active_domains:
            dom = manifest.domains[dom_name]
            dom_tips = count_newick_tips(dom.ref_tree.resolved_path)
            dom_cols = dom.alignment_columns or manifest.alignment_columns
            est_active = min(max_input_len, dom_cols) if max_input_len > 0 else dom_cols
            domain_mem_specs.append(
                DomainMemorySpec(
                    n_ref_tips=dom_tips,
                    alignment_columns=dom_cols,
                    active_columns=est_active,
                    n_queries=n_input_asvs,
                )
            )
            max_ref_tips = max(max_ref_tips, dom_tips)
            max_align_cols = max(max_align_cols, dom_cols)

        # 4. RAM budget guardrail across active domains (sequential max peak)
        res_plan = plan_resources(
            n_ref_tips=max_ref_tips,
            alignment_columns=max_align_cols,
            active_columns=min(max_input_len, max_align_cols) if max_input_len > 0 else max_align_cols,
            n_queries=n_input_asvs,
            threads=request.threads,
            epa_chunk_size=request.epa_chunk_size,
            hsp_chunk_size=request.hsp_chunk_size,
            domain_specs=domain_mem_specs,
            ram_budget_gb=request.ram_budget_gb,
        )
        warnings.extend(res_plan.warnings)

        # 5. PATH-first binary discovery & version capture
        tools_meta: Dict[str, Dict[str, str]] = {}
        exec_modes = set()
        for binary, v_args in (
            ("hmmalign", ["-h"]),
            ("epa-ng", ["--version"]),
            ("gappa", ["--version"]),
        ):
            info = _detect_tool_version(
                binary,
                v_args,
                conda_env=request.conda_env,
                tmp_dir=tmp_res.path,
            )
            exec_modes.add(info["mode"])
            tools_meta[binary] = {"path": info["path"], "version": info["version"]}

        execution_mode = "path_first" if exec_modes == {"path_first"} else "conda_fallback"

        # Prepare output directory and isolated run temp directory inside TMPDIR
        output_dir = Path(request.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_tmp = tmp_res.path / f"pgptracker_inf_{uuid.uuid4().hex[:10]}"
        run_tmp.mkdir(parents=True, exist_ok=True)

        placed_tree_path = output_dir / "placed_seqs.tre"
        placement_summary_path = output_dir / "placement_summary.tsv"
        marker_nsti_path = output_dir / "marker_nsti_predicted.tsv.gz"
        ko_predicted_path = output_dir / "KO_predicted.tsv.gz"
        provenance_path = output_dir / "provenance.json"

        wall_by_step: Dict[str, float] = {
            "hmmalign": 0.0,
            "epa_ng": 0.0,
            "gappa": 0.0,
            "nsti": 0.0,
            "hsp_pic": 0.0,
        }

        try:
            if effective_domain_mode == "single_bacteria":
                dom = manifest.domains["bacteria"]
                dom_align_cols = dom.alignment_columns or manifest.alignment_columns
                dom_hmm_states = (
                    dom.hmm_match_states
                    if dom.hmm_match_states is not None
                    else manifest.hmm_match_states
                )

                # 6. Chunked hmmalign --trim --dna --mapali
                t_hmm = time.perf_counter()
                aligned_query_fasta = run_tmp / "aligned_queries.fasta"
                aln_res = run_hmmalign_chunked(
                    query_fasta=request.rep_seqs_path,
                    ref_msa=dom.ref_msa.resolved_path,
                    ref_hmm=dom.ref_hmm.resolved_path,
                    output_aligned_fasta=aligned_query_fasta,
                    tmp_dir=run_tmp,
                    alignment_columns=dom_align_cols,
                    expected_hmm_match_states=dom_hmm_states,
                    min_align=request.min_align,
                    chunk_size=res_plan.epa_chunk_size,
                    conda_env=request.conda_env,
                    records=input_records,
                )
                del input_records
                wall_by_step["hmmalign"] = time.perf_counter() - t_hmm
                peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                peak_tmp_mb = max(peak_tmp_mb, aln_res.peak_tmp_disk_mb, get_dir_size_mb(run_tmp))

                # 7. EPA-ng placement + lean jplace selection + gappa graft
                place_res = run_epa_ng_and_graft(
                    ref_tree=dom.ref_tree.resolved_path,
                    ref_msa=dom.ref_msa.resolved_path,
                    query_msa=aligned_query_fasta,
                    ref_model=dom.ref_model.resolved_path,
                    output_tree=placed_tree_path,
                    placement_summary_path=placement_summary_path,
                    tmp_dir=run_tmp,
                    all_aligned_query_ids=aln_res.kept_ids,
                    poor_align_ids=aln_res.poor_align_ids,
                    domain="bacteria",
                    threads=res_plan.threads,
                    epa_chunk_size=res_plan.epa_chunk_size,
                    filter_acc_lwr=request.filter_acc_lwr,
                    filter_max=request.filter_max,
                    conda_env=request.conda_env,
                )
                wall_by_step["epa_ng"] = place_res.epa_seconds
                wall_by_step["gappa"] = place_res.gappa_seconds
                peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                peak_tmp_mb = max(peak_tmp_mb, place_res.peak_tmp_disk_mb, get_dir_size_mb(run_tmp))
                aligned_query_fasta.unlink(missing_ok=True)

                # 8. Native 2-pass NSTI + 16S marker PIC
                t_nsti = time.perf_counter()
                placed_tree = read_newick_file(placed_tree_path)
                _, nsti_res = run_marker_and_nsti_hsp(
                    tree=placed_tree,
                    marker_trait_path=dom.marker_traits.resolved_path,
                    output_path=marker_nsti_path,
                    min_edge_length=request.min_edge_length,
                )
                wall_by_step["nsti"] = time.perf_counter() - t_nsti
                peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                n_nsti_excluded = int((nsti_res.nsti > request.max_nsti).sum())

                # 9. Native chunked 2-pass weighted PIC for KOs (streaming .tsv.gz)
                t_hsp = time.perf_counter()
                _, n_ko_queries, n_ko_traits, hsp_tmp_mb = run_ko_hsp_streaming(
                    tree=placed_tree,
                    ko_trait_path=dom.ko_traits.resolved_path,
                    output_path=ko_predicted_path,
                    tmp_dir=run_tmp,
                    hsp_chunk_size=res_plan.hsp_chunk_size,
                    min_edge_length=request.min_edge_length,
                    query_labels=nsti_res.query_labels,
                )
                del placed_tree
                gc.collect()
                wall_by_step["hsp_pic"] = time.perf_counter() - t_hsp
                peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                peak_tmp_mb = max(peak_tmp_mb, hsp_tmp_mb, get_dir_size_mb(run_tmp))

                n_aligned_kept = aln_res.n_aligned_kept
                n_poor_align_excluded = aln_res.n_poor_align_excluded
                n_bacteria_assigned = place_res.n_placed
                n_archaea_assigned = 0
                n_unmatched = place_res.n_unmatched
                n_unassigned = n_input_asvs - n_bacteria_assigned
            else:
                # Dual-domain sequential Bacteria + Archaea inference
                domain_aligned_sets: Dict[str, Set[str]] = {"bacteria": set(), "archaea": set()}
                domain_candidates: Dict[str, Dict[str, DomainCandidate]] = {
                    "bacteria": {},
                    "archaea": {},
                }
                domain_tree_paths: Dict[str, Optional[Path]] = {"bacteria": None, "archaea": None}
                domain_marker_paths: Dict[str, Optional[Path]] = {"bacteria": None, "archaea": None}

                # Phase A: sequential alignment, placement, graft, and NSTI + 16S per domain
                for dom_name in active_domains:
                    dom = manifest.domains[dom_name]
                    dom_align_cols = dom.alignment_columns or manifest.alignment_columns
                    dom_hmm_states = dom.hmm_match_states

                    t_hmm = time.perf_counter()
                    aligned_query_fasta = run_tmp / f"aligned_queries_{dom_name}.fasta"
                    aln_res = run_hmmalign_chunked(
                        query_fasta=request.rep_seqs_path,
                        ref_msa=dom.ref_msa.resolved_path,
                        ref_hmm=dom.ref_hmm.resolved_path,
                        output_aligned_fasta=aligned_query_fasta,
                        tmp_dir=run_tmp,
                        alignment_columns=dom_align_cols,
                        expected_hmm_match_states=dom_hmm_states,
                        min_align=request.min_align,
                        chunk_size=res_plan.epa_chunk_size,
                        conda_env=request.conda_env,
                        records=input_records,
                        allow_empty=True,
                    )
                    wall_by_step["hmmalign"] += time.perf_counter() - t_hmm
                    peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                    peak_tmp_mb = max(peak_tmp_mb, aln_res.peak_tmp_disk_mb, get_dir_size_mb(run_tmp))
                    domain_aligned_sets[dom_name] = set(aln_res.kept_ids)

                    if aln_res.n_aligned_kept == 0:
                        logger.info(
                            "Domain '%s': 0/%d queries passed --min-align %.3f; skipping placement and HSP.",
                            dom_name,
                            n_input_asvs,
                            request.min_align,
                        )
                        aligned_query_fasta.unlink(missing_ok=True)
                        continue

                    dom_tree_path = run_tmp / f"placed_seqs_{dom_name}.tre"
                    dom_summary_path = run_tmp / f"placement_summary_{dom_name}.tsv"
                    place_res = run_epa_ng_and_graft(
                        ref_tree=dom.ref_tree.resolved_path,
                        ref_msa=dom.ref_msa.resolved_path,
                        query_msa=aligned_query_fasta,
                        ref_model=dom.ref_model.resolved_path,
                        output_tree=dom_tree_path,
                        placement_summary_path=dom_summary_path,
                        tmp_dir=run_tmp,
                        all_aligned_query_ids=aln_res.kept_ids,
                        poor_align_ids=aln_res.poor_align_ids,
                        domain=dom_name,
                        threads=res_plan.threads,
                        epa_chunk_size=res_plan.epa_chunk_size,
                        filter_acc_lwr=request.filter_acc_lwr,
                        filter_max=request.filter_max,
                        conda_env=request.conda_env,
                        allow_empty=True,
                    )
                    wall_by_step["epa_ng"] += place_res.epa_seconds
                    wall_by_step["gappa"] += place_res.gappa_seconds
                    peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                    peak_tmp_mb = max(peak_tmp_mb, place_res.peak_tmp_disk_mb, get_dir_size_mb(run_tmp))
                    aligned_query_fasta.unlink(missing_ok=True)
                    dom_summary_path.unlink(missing_ok=True)

                    if place_res.n_placed == 0:
                        logger.info(
                            "Domain '%s': 0 placements returned by epa-ng; skipping NSTI and HSP.",
                            dom_name,
                        )
                        dom_tree_path.unlink(missing_ok=True)
                        continue

                    placed_meta = {
                        r.sequence: r for r in place_res.records if r.status == "placed"
                    }
                    t_nsti = time.perf_counter()
                    placed_tree = read_newick_file(dom_tree_path)
                    dom_marker_path = run_tmp / f"marker_nsti_{dom_name}.tsv.gz"
                    _, nsti_res = run_marker_and_nsti_hsp(
                        tree=placed_tree,
                        marker_trait_path=dom.marker_traits.resolved_path,
                        output_path=dom_marker_path,
                        min_edge_length=request.min_edge_length,
                    )
                    del placed_tree
                    gc.collect()
                    wall_by_step["nsti"] += time.perf_counter() - t_nsti
                    peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())

                    dom_cands: Dict[str, DomainCandidate] = {}
                    for qid, nsti_val in zip(nsti_res.query_labels, nsti_res.nsti):
                        rec = placed_meta.get(qid)
                        dom_cands[qid] = DomainCandidate(
                            sequence=qid,
                            domain=dom_name,
                            nsti=float(nsti_val),
                            lwr=rec.lwr if rec is not None else None,
                            edge_num=rec.edge_num if rec is not None else None,
                        )
                    domain_candidates[dom_name] = dom_cands
                    domain_tree_paths[dom_name] = dom_tree_path
                    domain_marker_paths[dom_name] = dom_marker_path

                del input_records
                gc.collect()

                # Phase B: Per-ASV domain selection
                bac_assigned, arc_assigned, combined_records = select_asv_domains(
                    all_input_ids=all_input_ids,
                    bac_candidates=domain_candidates["bacteria"],
                    arc_candidates=domain_candidates["archaea"],
                    bac_aligned_ids=domain_aligned_sets["bacteria"],
                    arc_aligned_ids=domain_aligned_sets["archaea"],
                )
                n_bacteria_assigned = len(bac_assigned)
                n_archaea_assigned = len(arc_assigned)
                n_total_assigned = n_bacteria_assigned + n_archaea_assigned
                if n_total_assigned == 0:
                    raise RuntimeError(
                        f"All {n_input_asvs} input sequences failed alignment or placement across "
                        "both bacteria and archaea domains."
                    )

                write_placement_summary(
                    combined_records,
                    placement_summary_path,
                    include_domain_nsti=True,
                )

                any_aligned = domain_aligned_sets["bacteria"] | domain_aligned_sets["archaea"]
                n_aligned_kept = len(any_aligned)
                n_poor_align_excluded = sum(
                    1 for r in combined_records if r.status == "poor_align"
                )
                n_unmatched = sum(
                    1 for r in combined_records if r.status == "unmatched"
                )
                n_unassigned = n_input_asvs - n_total_assigned

                n_nsti_excluded = sum(
                    1 for qid in bac_assigned if domain_candidates["bacteria"][qid].nsti > request.max_nsti
                ) + sum(
                    1 for qid in arc_assigned if domain_candidates["archaea"][qid].nsti > request.max_nsti
                )

                # Merge marker_nsti_predicted.tsv.gz for assigned ASVs
                marker_merge_inputs: List[Tuple[Path, Set[str]]] = []
                if bac_assigned and domain_marker_paths["bacteria"] is not None:
                    marker_merge_inputs.append((domain_marker_paths["bacteria"], set(bac_assigned)))
                if arc_assigned and domain_marker_paths["archaea"] is not None:
                    marker_merge_inputs.append((domain_marker_paths["archaea"], set(arc_assigned)))
                merge_marker_nsti_tables(marker_merge_inputs, marker_nsti_path)

                # Export grafted tree(s)
                has_bac_tree = domain_tree_paths["bacteria"] is not None and bool(bac_assigned)
                has_arc_tree = domain_tree_paths["archaea"] is not None and bool(arc_assigned)
                if has_bac_tree:
                    shutil.copy2(domain_tree_paths["bacteria"], placed_tree_path)
                    if has_arc_tree:
                        shutil.copy2(
                            domain_tree_paths["archaea"],
                            output_dir / "placed_seqs_archaea.tre",
                        )
                elif has_arc_tree:
                    shutil.copy2(domain_tree_paths["archaea"], placed_tree_path)

                # Phase C: Sequential KO HSP only for domains with >= 1 assigned ASV
                assigned_by_dom = {
                    "bacteria": bac_assigned,
                    "archaea": arc_assigned,
                }
                active_ko_domains = [d for d in active_domains if assigned_by_dom[d]]
                for d in active_domains:
                    if not assigned_by_dom[d]:
                        logger.info(
                            "Domain '%s': 0 assigned queries after domain selection; skipping KO HSP.",
                            d,
                        )

                t_hsp = time.perf_counter()
                if len(active_ko_domains) == 1:
                    only_dom = active_ko_domains[0]
                    only_tree_path = domain_tree_paths[only_dom]
                    assert only_tree_path is not None
                    placed_tree = read_newick_file(only_tree_path)
                    _, n_ko_queries, n_ko_traits, hsp_tmp_mb = run_ko_hsp_streaming(
                        tree=placed_tree,
                        ko_trait_path=manifest.domains[only_dom].ko_traits.resolved_path,
                        output_path=ko_predicted_path,
                        tmp_dir=run_tmp,
                        hsp_chunk_size=res_plan.hsp_chunk_size,
                        min_edge_length=request.min_edge_length,
                        query_labels=assigned_by_dom[only_dom],
                    )
                    del placed_tree
                    gc.collect()
                    peak_tmp_mb = max(peak_tmp_mb, hsp_tmp_mb, get_dir_size_mb(run_tmp))
                else:
                    dom_ko_paths: Dict[str, Path] = {}
                    for dom_name in active_ko_domains:
                        dom_tree_path = domain_tree_paths[dom_name]
                        assert dom_tree_path is not None
                        dom_ko_out = run_tmp / f"KO_predicted_{dom_name}.tsv.gz"
                        placed_tree = read_newick_file(dom_tree_path)
                        _, _, _, hsp_tmp_mb = run_ko_hsp_streaming(
                            tree=placed_tree,
                            ko_trait_path=manifest.domains[dom_name].ko_traits.resolved_path,
                            output_path=dom_ko_out,
                            tmp_dir=run_tmp,
                            hsp_chunk_size=res_plan.hsp_chunk_size,
                            min_edge_length=request.min_edge_length,
                            query_labels=assigned_by_dom[dom_name],
                        )
                        del placed_tree
                        gc.collect()
                        peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                        peak_tmp_mb = max(peak_tmp_mb, hsp_tmp_mb, get_dir_size_mb(run_tmp))
                        dom_ko_paths[dom_name] = dom_ko_out

                    n_ko_queries, n_ko_traits = merge_ko_predicted_tables(
                        bac_ko_path=dom_ko_paths["bacteria"],
                        arc_ko_path=dom_ko_paths["archaea"],
                        output_path=ko_predicted_path,
                    )
                    for p in dom_ko_paths.values():
                        p.unlink(missing_ok=True)

                wall_by_step["hsp_pic"] = time.perf_counter() - t_hsp
                peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
                peak_tmp_mb = max(peak_tmp_mb, get_dir_size_mb(run_tmp))
        finally:
            shutil.rmtree(run_tmp, ignore_errors=True)

        wall_total = time.perf_counter() - t_total_start
        swap_delta_mb = max(0.0, get_swap_used_mb() - swap_start_mb)

        # 10. Emit provenance.json
        prov = build_provenance(
            backend_name=BACKEND_NAME,
            backend_version=BACKEND_VERSION,
            execution_mode=execution_mode,
            tools=tools_meta,
            database_id=manifest.database_id,
            database_version=manifest.database_version,
            manifest_sha256=manifest.manifest_sha256,
            verified_files_sha256=verified_db.verified_files_sha256,
            parameters={
                "domain_mode": effective_domain_mode,
                "seed": int(request.seed),
                "threads": int(res_plan.threads),
                "epa_chunk_size": int(res_plan.epa_chunk_size),
                "hsp_chunk_size": int(res_plan.hsp_chunk_size),
                "min_align": float(request.min_align),
                "max_nsti": float(request.max_nsti),
                "min_edge_length": float(request.min_edge_length),
                "hsp_method": "pic_weighted",
                "filter_acc_lwr": float(request.filter_acc_lwr),
                "filter_max": int(request.filter_max),
                "ram_budget_gb": float(res_plan.ram_budget_gb),
                "tmp_dir": str(tmp_res.path),
                "tmp_fs_type": tmp_res.fs_type,
            },
            rep_seqs_path=request.rep_seqs_path,
            feature_table_path=request.feature_table_path,
            n_input_asvs=n_input_asvs,
            n_aligned_kept=n_aligned_kept,
            n_poor_align_excluded=n_poor_align_excluded,
            n_nsti_excluded=n_nsti_excluded,
            wall_seconds_total=wall_total,
            wall_seconds_by_step=wall_by_step,
            peak_rss_mb=peak_rss_mb,
            peak_tmp_disk_mb=peak_tmp_mb,
            swap_used_delta_mb=swap_delta_mb,
            warnings=warnings,
            domain_mode=effective_domain_mode,
            n_bacteria_assigned=n_bacteria_assigned,
            n_archaea_assigned=n_archaea_assigned,
            n_unassigned=n_unassigned,
        )
        write_provenance(prov, provenance_path)

        return InferenceResult(
            backend_name=BACKEND_NAME,
            backend_version=BACKEND_VERSION,
            placed_tree_path=placed_tree_path,
            placement_summary_path=placement_summary_path,
            marker_nsti_path=marker_nsti_path,
            ko_predicted_path=ko_predicted_path,
            provenance_path=provenance_path,
            warnings=warnings,
            metrics={
                "domain_mode": effective_domain_mode,
                "n_input_asvs": n_input_asvs,
                "n_aligned_kept": n_aligned_kept,
                "n_poor_align_excluded": n_poor_align_excluded,
                "n_placed": n_bacteria_assigned + n_archaea_assigned,
                "n_bacteria_assigned": n_bacteria_assigned,
                "n_archaea_assigned": n_archaea_assigned,
                "n_unassigned": n_unassigned,
                "n_unmatched": n_unmatched,
                "n_nsti_excluded": n_nsti_excluded,
                "n_ko_queries": n_ko_queries,
                "n_ko_traits": n_ko_traits,
                "wall_seconds_total": round(wall_total, 4),
                "wall_seconds_by_step": wall_by_step,
                "peak_rss_mb": round(peak_rss_mb, 2),
                "peak_tmp_disk_mb": round(peak_tmp_mb, 2),
                "swap_used_delta_mb": round(swap_delta_mb, 2),
            },
        )
