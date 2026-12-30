"""
ENA Portal API client for PGPTracker fetch.

Queries the ENA Portal filereport endpoint for BioProject/Study accessions
(PRJNA*, PRJDB*, PRJEB*, ERP*, SRP*) and parses semicolon-delimited FASTQ
entries (including PAIRED and anomalous 3-file runs) into HTTPS URLs.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

ENA_FILEREPORT_URL = "https://www.ebi.ac.uk/ena/portal/api/filereport"

ENA_FIELDS: List[str] = [
    "run_accession",
    "sample_accession",
    "experiment_accession",
    "library_strategy",
    "library_source",
    "library_selection",
    "library_layout",
    "read_count",
    "base_count",
    "fastq_ftp",
    "fastq_md5",
    "fastq_bytes",
    "instrument_model",
    "scientific_name",
    "experiment_title",
    "library_name",
    "sample_title",
    "sample_alias",
    "study_title",
]

VALID_ACCESSION_RE = re.compile(r"^(PRJNA|PRJDB|PRJEB|ERP|SRP)\d+$", re.IGNORECASE)


def validate_bioproject_accession(accession: str) -> str:
    """Validate and normalize a supported ENA/INSDC BioProject or Study accession."""
    cleaned = accession.strip().upper()
    if not VALID_ACCESSION_RE.match(cleaned):
        raise ValueError(
            f"Unsupported accession '{accession}'. Expected PRJNA*, PRJDB*, PRJEB*, ERP*, or SRP*."
        )
    return cleaned


def ftp_to_https(ftp_path: str) -> str:
    """Convert an ENA FTP path (with or without scheme) to an HTTPS URL."""
    path = ftp_path.strip()
    if not path:
        return ""
    if path.startswith("https://"):
        return path
    if path.startswith("http://"):
        return "https://" + path[len("http://"):]
    if path.startswith("ftp://"):
        return "https://" + path[len("ftp://"):]
    return "https://" + path.lstrip("/")


def _infer_fastq_role(filename: str, idx: int, total: int, layout: str) -> str:
    """Infer whether a FASTQ file is R1, R2, single, or unpaired/extra."""
    lower = filename.lower()
    if re.search(r"(_1|_r1|_r1_001)\.(fastq|fq)(\.gz)?$", lower):
        return "R1"
    if re.search(r"(_2|_r2|_r2_001)\.(fastq|fq)(\.gz)?$", lower):
        return "R2"
    if layout == "SINGLE" and total == 1:
        return "single"
    if layout == "PAIRED" and total == 2:
        return "R1" if idx == 0 else "R2"
    return "unpaired"


def parse_fastq_entries(
    fastq_ftp: str,
    fastq_md5: str = "",
    fastq_bytes: str = "",
    library_layout: str = "",
) -> List[Dict[str, Any]]:
    """
    Split semicolon-delimited ENA fastq_ftp, fastq_md5, and fastq_bytes fields.

    Handles SINGLE (1 file), PAIRED (2 files), and anomalous 3-file paired runs
    (e.g., ``SRR_1.fastq.gz;SRR_2.fastq.gz;SRR.fastq.gz``) cleanly.
    """
    ftp_items = [p.strip() for p in (fastq_ftp or "").split(";") if p.strip()]
    if not ftp_items:
        return []

    md5_items = [m.strip().lower() for m in (fastq_md5 or "").split(";")]
    byte_items = [b.strip() for b in (fastq_bytes or "").split(";")]
    layout = (library_layout or "").strip().upper()

    entries: List[Dict[str, Any]] = []
    total = len(ftp_items)
    for idx, ftp_path in enumerate(ftp_items):
        url = ftp_to_https(ftp_path)
        filename = Path(ftp_path).name
        md5 = md5_items[idx] if idx < len(md5_items) and md5_items[idx] else ""
        size_bytes = 0
        if idx < len(byte_items) and byte_items[idx]:
            try:
                size_bytes = int(byte_items[idx])
            except ValueError:
                size_bytes = 0
        entries.append(
            {
                "ftp_path": ftp_path,
                "url": url,
                "filename": filename,
                "md5": md5,
                "bytes": size_bytes,
                "role": _infer_fastq_role(filename, idx, total, layout),
            }
        )
    return entries


def parse_ena_filereport_tsv(tsv_text: str) -> List[Dict[str, Any]]:
    """Parse ENA filereport TSV text into structured run dictionaries."""
    lines = [line for line in tsv_text.splitlines() if line.strip()]
    if len(lines) < 2:
        return []

    headers = lines[0].split("\t")
    runs: List[Dict[str, Any]] = []
    for line in lines[1:]:
        values = line.split("\t")
        raw = {
            headers[i]: (values[i].strip() if i < len(values) else "")
            for i in range(len(headers))
        }
        layout = raw.get("library_layout", "").upper()
        fastq_files = parse_fastq_entries(
            raw.get("fastq_ftp", ""),
            raw.get("fastq_md5", ""),
            raw.get("fastq_bytes", ""),
            layout,
        )
        r1 = next((f for f in fastq_files if f["role"] == "R1"), None)
        r2 = next((f for f in fastq_files if f["role"] == "R2"), None)
        single = next((f for f in fastq_files if f["role"] == "single"), None)
        unpaired = [f for f in fastq_files if f["role"] == "unpaired"]

        total_bytes = sum(f["bytes"] for f in fastq_files)
        try:
            read_count = int(raw.get("read_count") or 0)
        except ValueError:
            read_count = 0
        try:
            base_count = int(raw.get("base_count") or 0)
        except ValueError:
            base_count = 0

        run_record: Dict[str, Any] = {
            **raw,
            "library_strategy": raw.get("library_strategy", "").upper(),
            "library_source": raw.get("library_source", "").upper(),
            "library_selection": raw.get("library_selection", "").upper(),
            "library_layout": layout,
            "read_count": read_count,
            "base_count": base_count,
            "fastq_files": fastq_files,
            "r1": r1,
            "r2": r2,
            "single": single,
            "extra_fastq_files": unpaired,
            "fastq_count": len(fastq_files),
            "total_fastq_bytes": total_bytes,
            "has_anomalous_fastq_count": layout == "PAIRED" and len(fastq_files) not in (0, 2),
            "needs_sra_tools_fallback": len(fastq_files) == 0,
        }
        runs.append(run_record)
    return runs


def fetch_ena_runs(
    accession: str,
    cache_dir: Optional[Path] = None,
    no_cache: bool = False,
    session: Optional[requests.Session] = None,
    max_retries: int = 4,
    base_backoff: float = 1.0,
    timeout: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> List[Dict[str, Any]]:
    """
    Query the ENA Portal filereport API for a BioProject/Study accession.

    Uses JSON cache under ``cache_dir`` unless ``no_cache=True``, and retries
    HTTP 429 / 5xx responses with exponential backoff.
    """
    acc = validate_bioproject_accession(accession)
    cache_file = cache_dir / f"ena_{acc}.json" if cache_dir else None

    if cache_file and not no_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    http = session or requests.Session()
    params = {
        "accession": acc,
        "result": "read_run",
        "fields": ",".join(ENA_FIELDS),
        "format": "tsv",
    }

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = http.get(ENA_FILEREPORT_URL, params=params, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                if attempt < max_retries:
                    sleep_fn(base_backoff * (2 ** attempt))
                    continue
            resp.raise_for_status()
            runs = parse_ena_filereport_tsv(resp.text)
            if cache_file and not no_cache:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(runs, indent=2), encoding="utf-8")
            return runs
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_fn(base_backoff * (2 ** attempt))
                continue
            raise

    if last_exc:
        raise last_exc
    return []
