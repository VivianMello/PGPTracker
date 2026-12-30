"""
Deterministic public dataset fetcher, auditor, and formatter for PGPTracker.

Supports ENA/NCBI BioProject discovery + auditing (default ``--dry-run``),
verified HTTPS FASTQ downloads (``--download``), QIIME 2 Manifest v2 and
nf-core samplesheet generation, and local FASTQ directory scanning (``--local-dir``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import requests

from pgptracker.fetch.auditor import audit_bioproject
from pgptracker.fetch.ena_client import fetch_ena_runs, validate_bioproject_accession
from pgptracker.fetch.formatter import (
    build_local_dir_manifest,
    download_fastq_file,
    filter_runs,
    write_manifests_and_samplesheets,
    write_provenance,
    write_sra_fallback_script,
)
from pgptracker.fetch.ncbi_client import NCBIClient, resolve_ncbi_api_key


def run_fetch(
    *,
    bioproject: Optional[str] = None,
    local_dir: Optional[str] = None,
    output_dir: Path,
    download: bool = False,
    assay: str = "all",
    layout: str = "all",
    max_samples: Optional[int] = None,
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
    api_key: Optional[str] = None,
    skip_md5: bool = False,
    no_cache: bool = False,
    session: Optional[requests.Session] = None,
    workers: int = 4,
) -> Dict[str, Any]:
    """
    Orchestrate ``pgptracker fetch`` for either a public BioProject or a local FASTQ directory.
    """
    if workers < 1:
        raise ValueError(f"--workers must be >= 1, got {workers}.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if bool(bioproject) == bool(local_dir):
        raise ValueError("Specify exactly one of --bioproject or --local-dir.")

    if local_dir:
        return build_local_dir_manifest(Path(local_dir), output_dir)

    acc = validate_bioproject_accession(bioproject or "")
    cache_dir = output_dir / ".fetch_cache"
    resolved_key = resolve_ncbi_api_key(api_key)

    ena_runs = fetch_ena_runs(
        acc,
        cache_dir=cache_dir,
        no_cache=no_cache,
        session=session,
    )

    ncbi_client = NCBIClient(
        api_key=resolved_key,
        cache_dir=cache_dir,
        no_cache=no_cache,
        session=session,
    )
    sample_accs = [r.get("sample_accession", "") for r in ena_runs if r.get("sample_accession")]
    ncbi_meta = ncbi_client.fetch_project_metadata(acc, sample_accessions=sample_accs)

    audit_result = audit_bioproject(acc, ena_runs, ncbi_meta, output_dir)
    report = audit_result["report"]
    enriched_runs = audit_result["enriched_runs"]

    selected_runs = filter_runs(
        enriched_runs,
        assay=assay,
        layout=layout,
        max_samples=max_samples,
        include_regex=include_regex,
        exclude_regex=exclude_regex,
    )

    fastq_dir = output_dir / "fastq"
    downloaded_records: List[Dict[str, Any]] = []

    if download:
        tasks: List[Tuple[int, int, Dict[str, Any], Dict[str, Any]]] = []
        for run_idx, run in enumerate(selected_runs):
            if run.get("needs_sra_tools_fallback"):
                continue
            for fq_idx, fq in enumerate(run.get("fastq_files") or []):
                tasks.append((run_idx, fq_idx, run, fq))

        ena_http_fallback = threading.Event()

        def _download_one(
            item: Tuple[int, int, Dict[str, Any], Dict[str, Any]],
            worker_session: Optional[requests.Session],
        ) -> Tuple[int, int, Dict[str, Any]]:
            run_idx, fq_idx, run, fq = item
            dest = fastq_dir / fq["filename"]
            rec = download_fastq_file(
                url=fq["url"],
                dest_path=dest,
                expected_md5=fq.get("md5", ""),
                skip_md5=skip_md5,
                session=worker_session,
                prefer_http_fallback=ena_http_fallback.is_set(),
            )
            if rec.get("fallback_used"):
                ena_http_fallback.set()
            rec["run_accession"] = run["run_accession"]
            return run_idx, fq_idx, rec

        ordered_results: List[Tuple[int, int, Dict[str, Any]]] = []
        if workers > 1 and session is None and len(tasks) > 1:
            def _worker(item: Tuple[int, int, Dict[str, Any], Dict[str, Any]]) -> Tuple[int, int, Dict[str, Any]]:
                with requests.Session() as w_session:
                    return _download_one(item, w_session)

            with ThreadPoolExecutor(max_workers=workers) as executor:
                ordered_results = list(executor.map(_worker, tasks))
        else:
            for item in tasks:
                ordered_results.append(_download_one(item, session))

        ordered_results.sort(key=lambda t: (t[0], t[1]))
        downloaded_records = [rec for _, _, rec in ordered_results]

    sheets = write_manifests_and_samplesheets(selected_runs, output_dir, fastq_dir)

    fallback_runs = [r["run_accession"] for r in selected_runs if r.get("needs_sra_tools_fallback")]
    fallback_script = write_sra_fallback_script(fallback_runs, output_dir)

    cli_opts = {
        "bioproject": acc,
        "download": download,
        "dry_run": not download,
        "assay": assay,
        "layout": layout,
        "max_samples": max_samples,
        "include_regex": include_regex,
        "exclude_regex": exclude_regex,
        "skip_md5": skip_md5,
        "no_cache": no_cache,
        "workers": workers,
        "api_key": resolved_key,
    }
    prov_path = write_provenance(
        output_dir,
        mode="download" if download else "dry_run",
        source=acc,
        cli_options=cli_opts,
        api_key_provided=bool(resolved_key),
        secret_values=[resolved_key] if resolved_key else [],
        downloaded_files=downloaded_records,
        audit_summary={
            "total_runs": report["total_runs"],
            "selected_runs": len(selected_runs),
            "assay_counts": report["assay_counts"],
            "layout_counts": report["layout_counts"],
            "estimated_gb": report["estimated_gb"],
            "sisgen_review_required": report["sisgen_review_required"],
        },
    )

    return {
        "accession": acc,
        "report": report,
        "selected_runs": selected_runs,
        "downloaded_files": downloaded_records,
        "sheets": sheets,
        "sra_fallback_script": fallback_script,
        "provenance": prov_path,
    }
