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
6. Provenance emission (``provenance.json``)

Zero runtime dependency on R, ``r-castor``, ``sepp``, ``pplacer``, ``picrust2``,
``joblib``, or ``ete3``.
"""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional
import uuid

from pgptracker.inference.base import (
    BackendCapabilities,
    InferenceRequest,
    InferenceResult,
)
from pgptracker.inference.epa_placement import run_epa_ng_and_graft
from pgptracker.inference.hmmalign_runner import read_fasta_records, run_hmmalign_chunked
from pgptracker.inference.hsp_native import run_ko_hsp_streaming, run_marker_and_nsti_hsp
from pgptracker.inference.manifest import load_and_verify_database
from pgptracker.inference.provenance import build_provenance, write_provenance
from pgptracker.inference.ram_guard import (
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
BACKEND_VERSION = "1.0.0"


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
                "float64 weighted PIC (PICRUSt2-independent, zero R/SEPP/pplacer)."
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

        # 2. Load and SHA-256 verify external database manifest BEFORE running any binaries
        verified_db = load_and_verify_database(
            db_dir=request.db_dir,
            db_manifest_path=request.db_manifest_path,
            domains=("bacteria",),
        )
        manifest = verified_db.manifest
        dom = manifest.domains["bacteria"]

        # 3. Validate input sequences once and count reference tree tips without full FlatTree build
        input_records = read_fasta_records(request.rep_seqs_path)
        n_input_asvs = len(input_records)
        n_ref_tips = count_newick_tips(dom.ref_tree.resolved_path)
        dom_align_cols = dom.alignment_columns or manifest.alignment_columns
        est_active_cols = (
            min(max(len(seq) for _, seq in input_records), dom_align_cols)
            if input_records
            else dom_align_cols
        )

        # 4. RAM budget guardrail (auto-downscale chunk sizes / threads or fail fast)
        res_plan = plan_resources(
            n_ref_tips=n_ref_tips,
            alignment_columns=dom_align_cols,
            active_columns=est_active_cols,
            n_queries=n_input_asvs,
            threads=request.threads,
            epa_chunk_size=request.epa_chunk_size,
            hsp_chunk_size=request.hsp_chunk_size,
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
            # 6. Chunked hmmalign --trim --dna --mapali
            t_hmm = time.perf_counter()
            aligned_query_fasta = run_tmp / "aligned_queries.fasta"
            aln_res = run_hmmalign_chunked(
                query_fasta=request.rep_seqs_path,
                ref_msa=dom.ref_msa.resolved_path,
                ref_hmm=dom.ref_hmm.resolved_path,
                output_aligned_fasta=aligned_query_fasta,
                tmp_dir=run_tmp,
                alignment_columns=dom.alignment_columns or manifest.alignment_columns,
                expected_hmm_match_states=manifest.hmm_match_states,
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

            # Clean aligned query fasta immediately after placement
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
            wall_by_step["hsp_pic"] = time.perf_counter() - t_hsp
            peak_rss_mb = max(peak_rss_mb, get_process_tree_rss_mb())
            peak_tmp_mb = max(peak_tmp_mb, hsp_tmp_mb, get_dir_size_mb(run_tmp))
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
            n_aligned_kept=aln_res.n_aligned_kept,
            n_poor_align_excluded=aln_res.n_poor_align_excluded,
            n_nsti_excluded=n_nsti_excluded,
            wall_seconds_total=wall_total,
            wall_seconds_by_step=wall_by_step,
            peak_rss_mb=peak_rss_mb,
            peak_tmp_disk_mb=peak_tmp_mb,
            swap_used_delta_mb=swap_delta_mb,
            warnings=warnings,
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
                "n_input_asvs": n_input_asvs,
                "n_aligned_kept": aln_res.n_aligned_kept,
                "n_poor_align_excluded": aln_res.n_poor_align_excluded,
                "n_placed": place_res.n_placed,
                "n_unmatched": place_res.n_unmatched,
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
