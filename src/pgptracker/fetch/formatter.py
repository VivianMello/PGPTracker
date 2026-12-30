"""
Downloader, filter, samplesheet formatter, and local FASTQ helper for PGPTracker fetch.

Streams ENA HTTPS FASTQ downloads with resume/skip of verified files, verifies MD5
via ``pgptracker.utils.validator.compute_file_md5``, records SHA-256 digests, and
emits QIIME 2 Manifest v2, nf-core/ampliseq and nf-core/mag samplesheets,
provenance.json (with any API key redacted), and sra_fallback_commands.sh.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests
from tqdm import tqdm

from pgptracker.fetch.auditor import ASSAY_16S, ASSAY_OTHER_AMPLICON, ASSAY_WGS
from pgptracker.utils.validator import compute_file_md5, compute_file_sha256

logger = logging.getLogger(__name__)
_ENA_FTP_HOST = "ftp.sra.ebi.ac.uk"

_SENSITIVE_KEYS = {"api_key", "ncbi_api_key", "token", "secret", "password"}

_PAIRED_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(?P<sample>.+?)_R(?P<read>[12])_001\.(?:fastq|fq)\.gz$", re.IGNORECASE), "illumina"),
    (re.compile(r"^(?P<sample>.+?)_R(?P<read>[12])\.(?:fastq|fq)\.gz$", re.IGNORECASE), "short_r"),
    (re.compile(r"^(?P<sample>.+?)_(?P<read>[12])\.(?:fastq|fq)\.gz$", re.IGNORECASE), "ena"),
]
_SINGLE_PATTERN = re.compile(r"^(?P<sample>.+?)\.(?:fastq|fq)\.gz$", re.IGNORECASE)


def redact_secrets(obj: Any, secret_values: Sequence[str] = ()) -> Any:
    """Recursively redact sensitive keys and explicit secret strings before serialization."""
    secrets = [s for s in secret_values if s]
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in _SENSITIVE_KEYS:
                cleaned[k] = "[REDACTED]" if v else None
            else:
                cleaned[k] = redact_secrets(v, secrets)
        return cleaned
    if isinstance(obj, list):
        return [redact_secrets(item, secrets) for item in obj]
    if isinstance(obj, str):
        out = obj
        for sec in secrets:
            out = out.replace(sec, "[REDACTED]")
        return out
    return obj


def filter_runs(
    runs: Sequence[Dict[str, Any]],
    assay: str = "all",
    layout: str = "all",
    max_samples: Optional[int] = None,
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter audited runs by assay, layout, include/exclude regex, and max_samples."""
    if max_samples is not None:
        if max_samples < 0:
            raise ValueError(f"max_samples must be non-negative, got {max_samples}")
        if max_samples == 0:
            return []

    inc_re = re.compile(include_regex, re.IGNORECASE) if include_regex else None
    exc_re = re.compile(exclude_regex, re.IGNORECASE) if exclude_regex else None

    selected: List[Dict[str, Any]] = []
    skipped_silent_amplicon: List[str] = []
    for run in runs:
        if assay == "16S" and run.get("assay_class") != ASSAY_16S:
            if (
                run.get("assay_class") == ASSAY_OTHER_AMPLICON
                and not (run.get("region_hints") or [])
                and (
                    (run.get("library_strategy") or "").upper() == "AMPLICON"
                    or (run.get("library_selection") or "").upper() == "PCR"
                )
            ):
                skipped_silent_amplicon.append(str(run.get("run_accession") or ""))
            continue
        if assay == "WGS" and run.get("assay_class") != ASSAY_WGS:
            continue

        run_layout = (run.get("library_layout") or "").upper()
        if layout in ("PAIRED", "SINGLE") and run_layout != layout:
            continue

        searchable = " ".join(
            [
                str(run.get("run_accession") or ""),
                str(run.get("sample_accession") or ""),
                str(run.get("experiment_accession") or ""),
                str(run.get("scientific_name") or ""),
                str(run.get("experiment_title") or ""),
                " ".join(str(v) for v in (run.get("biosample_attrs") or {}).values()),
            ]
        )
        if inc_re and not inc_re.search(searchable):
            continue
        if exc_re and exc_re.search(searchable):
            continue

        selected.append(run)
        if max_samples is not None and len(selected) >= max_samples:
            break

    if skipped_silent_amplicon:
        logger.warning(
            "assay='16S' excluded %d AMPLICON/PCR run(s) lacking marker metadata "
            "(examples: %s). Use --assay all with --include-regex if these are 16S runs.",
            len(skipped_silent_amplicon),
            ", ".join(skipped_silent_amplicon[:10]),
        )

    return selected


def _ena_http_fallback_url(url: str) -> Optional[str]:
    """Return the HTTP fallback URL for an ENA HTTPS URL, or ``None`` otherwise."""
    parts = urlsplit(url)
    if parts.scheme.lower() == "https" and (parts.hostname or "").lower() == _ENA_FTP_HOST:
        return urlunsplit(("http", parts.netloc, parts.path, parts.query, parts.fragment))
    return None


def download_fastq_file(
    url: str,
    dest_path: Path,
    expected_md5: str = "",
    skip_md5: bool = False,
    session: Optional[requests.Session] = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    base_backoff: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    allow_http_fallback: bool = True,
    prefer_http_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Stream-download a single FASTQ file with resume/skip of verified files.

    Falls back explicitly from ``https://ftp.sra.ebi.ac.uk/...`` to
    ``http://ftp.sra.ebi.ac.uk/...`` only on connection errors (e.g., port 443
    refused), retries transient transfer errors/truncation/MD5 mismatches up to
    ``max_retries`` attempts with exponential backoff and ``.part`` resume/restart,
    verifies MD5 via ``compute_file_md5`` (unless ``skip_md5=True``), and always
    records the actual URL, protocol, and SHA-256 for provenance.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    expected = (expected_md5 or "").strip().lower()
    req_protocol = urlsplit(url).scheme.lower()

    if not skip_md5 and not expected:
        logger.warning(
            "Missing expected_md5 for %s; integrity cannot be verified against ENA checksum.",
            dest_path.name,
        )

    # Skip already-present verified files
    if dest_path.exists() and dest_path.stat().st_size > 0:
        if skip_md5 or not expected:
            actual_md5 = "" if skip_md5 else compute_file_md5(dest_path)
            return {
                "path": str(dest_path.resolve()),
                "url": url,
                "requested_url": url,
                "protocol": req_protocol,
                "fallback_used": False,
                "fallback_reason": None,
                "attempts": 0,
                "status": "skipped_existing",
                "bytes": dest_path.stat().st_size,
                "md5": actual_md5,
                "md5_verified": False if skip_md5 else bool(expected),
                "sha256": compute_file_sha256(dest_path),
            }
        actual_md5 = compute_file_md5(dest_path)
        if actual_md5 == expected:
            return {
                "path": str(dest_path.resolve()),
                "url": url,
                "requested_url": url,
                "protocol": req_protocol,
                "fallback_used": False,
                "fallback_reason": None,
                "attempts": 0,
                "status": "skipped_verified",
                "bytes": dest_path.stat().st_size,
                "md5": actual_md5,
                "md5_verified": True,
                "sha256": compute_file_sha256(dest_path),
            }
        # Corrupted existing file: remove and re-download
        dest_path.unlink(missing_ok=True)

    client = session or requests.Session()
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    current_url = url
    fallback_used = False
    fallback_reason: Optional[str] = None
    if prefer_http_fallback and allow_http_fallback:
        fb_url = _ena_http_fallback_url(url)
        if fb_url is not None:
            current_url = fb_url
            fallback_used = True
            fallback_reason = "sticky_ena_http_fallback"
    last_exc: Optional[Exception] = None
    total_attempts = max(1, int(max_retries))
    attempts_used = 0
    actual_md5 = ""
    md5_verified = False

    attempt_idx = 0
    retried_416 = False
    while attempt_idx < total_attempts:
        attempts_used += 1
        existing_part_size = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={existing_part_size}-"} if existing_part_size > 0 else {}

        try:
            with client.get(current_url, stream=True, headers=headers, timeout=timeout) as resp:
                if resp.status_code == 416 and existing_part_size > 0:
                    logger.warning(
                        "HTTP 416 Range Not Satisfiable for %s (stale .part size=%d bytes); "
                        "removing .part and restarting from byte 0.",
                        dest_path.name,
                        existing_part_size,
                    )
                    part_path.unlink(missing_ok=True)
                    if not retried_416:
                        retried_416 = True
                        continue
                    attempt_idx += 1
                    continue
                resp.raise_for_status()
                is_resume = resp.status_code == 206 and existing_part_size > 0
                mode = "ab" if is_resume else "wb"
                total_size = int(resp.headers.get("content-length") or 0) + (
                    existing_part_size if is_resume else 0
                )

                pbar = tqdm(
                    total=total_size or None,
                    initial=existing_part_size if is_resume else 0,
                    unit="iB",
                    unit_scale=True,
                    desc=dest_path.name,
                    disable=True,
                )
                with open(part_path, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=64 * 1024):
                        if chunk:
                            fh.write(chunk)
                            pbar.update(len(chunk))
                pbar.close()

            part_path.replace(dest_path)

            actual_md5 = "" if skip_md5 else compute_file_md5(dest_path)
            md5_verified = False
            if not skip_md5 and expected:
                if actual_md5 != expected:
                    dest_path.unlink(missing_ok=True)
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"MD5 mismatch for {dest_path.name}: expected {expected}, got {actual_md5}"
                    )
                md5_verified = True

            return {
                "path": str(dest_path.resolve()),
                "url": current_url,
                "requested_url": url,
                "protocol": urlsplit(current_url).scheme.lower(),
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
                "attempts": attempts_used,
                "status": "downloaded",
                "bytes": dest_path.stat().st_size,
                "md5": actual_md5,
                "md5_verified": md5_verified,
                "sha256": compute_file_sha256(dest_path),
            }

        except requests.exceptions.ConnectionError as exc:
            last_exc = exc
            if allow_http_fallback and not fallback_used:
                fb_url = _ena_http_fallback_url(current_url)
                if fb_url is not None:
                    fallback_used = True
                    fallback_reason = str(exc)
                    logger.warning(
                        "HTTPS connection failed for %s (%s); falling back explicitly to HTTP: %s",
                        current_url,
                        exc,
                        fb_url,
                    )
                    current_url = fb_url
                    # Switch immediately to HTTP fallback without consuming retry budget if possible
                    continue
            attempt_idx += 1
            if attempt_idx < total_attempts:
                delay = base_backoff * (2 ** (attempt_idx - 1))
                logger.warning(
                    "Connection error downloading %s (attempt %d/%d): %s; retrying in %.1fs",
                    current_url,
                    attempt_idx,
                    total_attempts,
                    exc,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise

        except (requests.RequestException, IncompleteRead) as exc:
            last_exc = exc
            attempt_idx += 1
            if attempt_idx < total_attempts:
                delay = base_backoff * (2 ** (attempt_idx - 1))
                logger.warning(
                    "Transient transfer error downloading %s (attempt %d/%d): %s; retrying in %.1fs",
                    current_url,
                    attempt_idx,
                    total_attempts,
                    exc,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise

        except ValueError as exc:
            last_exc = exc
            part_path.unlink(missing_ok=True)
            dest_path.unlink(missing_ok=True)
            attempt_idx += 1
            if attempt_idx < total_attempts:
                delay = base_backoff * (2 ** (attempt_idx - 1))
                logger.warning(
                    "Checksum mismatch for %s (attempt %d/%d): %s; restarting download in %.1fs",
                    dest_path.name,
                    attempt_idx,
                    total_attempts,
                    exc,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Download failed for {dest_path.name} from {current_url}")


def _resolve_run_read_paths(
    run: Dict[str, Any],
    fastq_dir: Path,
) -> Tuple[str, str]:
    """Return ``(forward_path, reverse_path)`` for a run under ``fastq_dir``."""
    r1 = run.get("r1")
    r2 = run.get("r2")
    single = run.get("single")
    files = run.get("fastq_files") or []

    if r1:
        fwd = str((fastq_dir / r1["filename"]).resolve())
        rev = str((fastq_dir / r2["filename"]).resolve()) if r2 else ""
        return fwd, rev
    if single:
        return str((fastq_dir / single["filename"]).resolve()), ""
    if files:
        fwd = str((fastq_dir / files[0]["filename"]).resolve())
        rev = str((fastq_dir / files[1]["filename"]).resolve()) if len(files) >= 2 else ""
        return fwd, rev
    return "", ""


def write_manifests_and_samplesheets(
    runs: Sequence[Dict[str, Any]],
    output_dir: Path,
    fastq_dir: Path,
) -> Dict[str, Path]:
    """
    Emit ``pgptracker_manifest.tsv``, ``nf_ampliseq_samplesheet.csv``, and
    ``nf_mag_samplesheet.csv`` for the selected runs.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine if all selected runs are single-end (otherwise use paired-end Manifest v2)
    layouts = {(r.get("library_layout") or "").upper() for r in runs}
    is_single_only = layouts == {"SINGLE"}

    manifest_path = output_dir / "pgptracker_manifest.tsv"
    ampliseq_path = output_dir / "nf_ampliseq_samplesheet.csv"
    mag_path = output_dir / "nf_mag_samplesheet.csv"

    with open(manifest_path, "w", encoding="utf-8", newline="") as fh_m, \
         open(ampliseq_path, "w", encoding="utf-8", newline="") as fh_a, \
         open(mag_path, "w", encoding="utf-8", newline="") as fh_g:

        m_writer = csv.writer(fh_m, delimiter="\t", lineterminator="\n")
        if is_single_only:
            m_writer.writerow(["sample-id", "absolute-filepath"])
        else:
            m_writer.writerow(["sample-id", "forward-absolute-filepath", "reverse-absolute-filepath"])

        a_writer = csv.writer(fh_a, lineterminator="\n")
        a_writer.writerow(["sampleID", "forwardReads", "reverseReads", "run"])

        g_writer = csv.writer(fh_g, lineterminator="\n")
        g_writer.writerow(["sample", "group", "short_reads_1", "short_reads_2", "long_reads"])

        for run in runs:
            sample_id = run.get("run_accession", "")
            fwd, rev = _resolve_run_read_paths(run, fastq_dir)
            if not fwd:
                continue

            if is_single_only:
                m_writer.writerow([sample_id, fwd])
            else:
                m_writer.writerow([sample_id, fwd, rev])

            a_writer.writerow([sample_id, fwd, rev, run.get("experiment_accession") or "run1"])
            g_writer.writerow([sample_id, "0", fwd, rev, ""])

    return {
        "manifest": manifest_path,
        "nf_ampliseq": ampliseq_path,
        "nf_mag": mag_path,
    }


def write_sra_fallback_script(
    fallback_runs: Sequence[str],
    output_dir: Path,
) -> Optional[Path]:
    """
    Write ``sra_fallback_commands.sh`` ONLY when one or more runs lack direct ENA FASTQ.
    """
    if not fallback_runs:
        return None
    script_path = Path(output_dir) / "sra_fallback_commands.sh"
    lines = [
        "#!/usr/bin/env bash",
        "# Generated by PGPTracker fetch for runs missing direct ENA fastq_ftp links.",
        "# Requires sra-tools (prefetch, fasterq-dump) installed in your environment.",
        "set -euo pipefail",
        'mkdir -p fastq',
        "",
    ]
    for acc in fallback_runs:
        lines.extend(
            [
                f"prefetch {acc}",
                f"fasterq-dump --split-files --outdir fastq {acc}",
                f"gzip -f fastq/{acc}*.fastq",
                "",
            ]
        )
    script_path.write_text("\n".join(lines), encoding="utf-8")
    return script_path


def write_provenance(
    output_dir: Path,
    *,
    mode: str,
    source: str,
    cli_options: Dict[str, Any],
    api_key_provided: bool = False,
    secret_values: Sequence[str] = (),
    downloaded_files: Optional[List[Dict[str, Any]]] = None,
    audit_summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write ``provenance.json`` with strict redaction of any API keys."""
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool": "pgptracker fetch",
        "mode": mode,
        "source": source,
        "api_key_provided": bool(api_key_provided),
        "options": cli_options,
        "downloaded_files": downloaded_files or [],
        "audit_summary": audit_summary or {},
    }
    safe_payload = redact_secrets(payload, secret_values=secret_values)
    prov_path = Path(output_dir) / "provenance.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(json.dumps(safe_payload, indent=2), encoding="utf-8")
    return prov_path


def build_local_dir_manifest(
    local_dir: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """
    Scan a local directory of ``.fastq.gz`` / ``.fq.gz`` files and emit
    ``pgptracker_manifest.tsv`` (QIIME 2 Manifest v2), ``metadata_template.tsv``,
    and ``provenance.json``.
    """
    local_dir = Path(local_dir)
    if not local_dir.exists() or not local_dir.is_dir():
        raise FileNotFoundError(f"Local FASTQ directory not found: {local_dir}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fastq_files = sorted(
        p for p in local_dir.iterdir()
        if p.is_file() and (p.name.lower().endswith(".fastq.gz") or p.name.lower().endswith(".fq.gz"))
    )
    if not fastq_files:
        raise ValueError(f"No .fastq.gz or .fq.gz files found in {local_dir}")

    paired: Dict[str, Dict[str, Path]] = {}
    singles: Dict[str, Path] = {}

    for fpath in fastq_files:
        matched = False
        for pattern, _ in _PAIRED_PATTERNS:
            m = pattern.match(fpath.name)
            if m:
                sample_id = m.group("sample")
                read_num = m.group("read")
                paired.setdefault(sample_id, {})[f"R{read_num}"] = fpath.resolve()
                matched = True
                break
        if not matched:
            m_single = _SINGLE_PATTERN.match(fpath.name)
            if m_single:
                singles[m_single.group("sample")] = fpath.resolve()

    is_paired = bool(paired)
    manifest_path = output_dir / "pgptracker_manifest.tsv"
    template_path = output_dir / "metadata_template.tsv"

    sample_ids: List[str] = []
    with open(manifest_path, "w", encoding="utf-8", newline="") as fh_m:
        writer = csv.writer(fh_m, delimiter="\t", lineterminator="\n")
        if is_paired:
            writer.writerow(["sample-id", "forward-absolute-filepath", "reverse-absolute-filepath"])
            for sid in sorted(paired):
                r1 = paired[sid].get("R1")
                r2 = paired[sid].get("R2")
                writer.writerow([sid, str(r1) if r1 else "", str(r2) if r2 else ""])
                sample_ids.append(sid)
            for sid in sorted(singles):
                if sid in paired:
                    logger.warning(
                        "Skipping extra unpaired FASTQ '%s' for paired sample '%s' in local manifest.",
                        singles[sid],
                        sid,
                    )
                    continue
                writer.writerow([sid, str(singles[sid]), ""])
                sample_ids.append(sid)
        else:
            writer.writerow(["sample-id", "absolute-filepath"])
            for sid in sorted(singles):
                writer.writerow([sid, str(singles[sid])])
                sample_ids.append(sid)

    with open(template_path, "w", encoding="utf-8", newline="") as fh_t:
        t_writer = csv.writer(fh_t, delimiter="\t", lineterminator="\n")
        t_writer.writerow(["#SampleID", "Group", "Notes"])
        for sid in sample_ids:
            t_writer.writerow([sid, "TODO", ""])

    prov_path = write_provenance(
        output_dir,
        mode="local_dir",
        source=str(local_dir.resolve()),
        cli_options={"local_dir": str(local_dir)},
    )

    return {
        "sample_count": len(sample_ids),
        "is_paired": is_paired,
        "manifest": manifest_path,
        "metadata_template": template_path,
        "provenance": prov_path,
    }
