"""
QIIME 2 Denoising Wrapper for PGPTracker.

Wraps q2-cutadapt, q2-dada2, q2-deblur, and q2-vsearch using PATH-first
execution via env_manager with optional conda environment fallback.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple
import uuid

from pgptracker.utils.env_manager import (
    ENV_MAP,
    check_conda_available,
    check_environment_exists,
    run_tool_command,
)

VALID_DENOISERS = ("dada2", "deblur")
VALID_LAYOUTS = ("paired", "single")

PAIRED_HEADER = [
    "sample-id",
    "forward-absolute-filepath",
    "reverse-absolute-filepath",
]
SINGLE_HEADER = [
    "sample-id",
    "absolute-filepath",
]

_FASTQ_EXT_RE = re.compile(r"\.(?:fastq|fq)(?:\.gz)?$", re.IGNORECASE)
_PAIRED_SUFFIX_RE = re.compile(
    r"^(?P<sample>.+?)(?:_R(?P<r_read>[12])(?:_001)?|_(?P<n_read>[12]))\.(?:fastq|fq)(?:\.gz)?$",
    re.IGNORECASE,
)

# Cache for dynamic --help inspection keyed by (subcommand, effective_conda_env)
_DADA2_BASE_TRANSITION_CACHE: Dict[Tuple[str, Optional[str]], bool] = {}


@dataclass
class DenoiseResult:
    """Outputs and metadata produced by denoise_reads."""

    denoiser: str
    layout: str
    table_qza: Path
    rep_seqs_qza: Path
    stats_qza: Path
    stats_tsv: Path
    retention_summary_tsv: Path
    provenance_json: Path
    base_transition_stats_qza: Optional[Path] = None
    commands_executed: List[List[str]] = field(default_factory=list)


def clear_help_cache() -> None:
    """Clear cached QIIME 2 --help inspection results."""
    _DADA2_BASE_TRANSITION_CACHE.clear()


def _resolve_qiime_conda_env(conda_env: Optional[str]) -> Optional[str]:
    """
    Resolve execution mode for qiime:
    1. PATH-first if 'qiime' is available on PATH.
    2. Explicit --conda-env if provided.
    3. Configured ENV_MAP['qiime'] if conda and that environment exist.
    """
    if shutil.which("qiime"):
        return None
    if conda_env:
        return conda_env
    default_env = ENV_MAP["qiime"]
    if check_conda_available() and check_environment_exists(default_env):
        return default_env
    return None


def _run_qiime_command(
    cmd: List[str],
    *,
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
    capture_output: bool = True,
    check: bool = True,
):
    """Execute a QIIME 2 command via env_manager with TMPDIR propagation."""
    effective_env = _resolve_qiime_conda_env(conda_env)
    return run_tool_command(
        cmd,
        conda_env=effective_env,
        tmp_dir=tmp_dir,
        capture_output=capture_output,
        check=check,
    )


def validate_manifest(
    manifest_path: Path,
    expected_layout: Optional[str] = None,
) -> Tuple[str, int]:
    """
    Validate a QIIME 2 Phred33V2 manifest TSV file.

    Checks:
    - File exists and is non-empty.
    - LF line endings only (rejects CRLF/CR).
    - Valid paired or single header matching expected_layout if provided.
    - No mixed layouts (every row must have exact column count and non-empty paths).
    - Unique sample IDs and existing FASTQ file paths.

    Returns:
        Tuple of (detected_layout, sample_count).
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    raw_bytes = manifest_path.read_bytes()
    if not raw_bytes.strip():
        raise ValueError(f"Manifest file is empty: {manifest_path}")
    if b"\r" in raw_bytes:
        raise ValueError(
            f"Manifest '{manifest_path}' contains CR/CRLF line endings. "
            "Convert the manifest to Unix LF line endings before running denoise."
        )

    lines = [line for line in raw_bytes.decode("utf-8").split("\n") if line.strip()]
    if len(lines) < 2:
        raise ValueError(
            f"Manifest '{manifest_path}' must contain a header row and at least one sample row."
        )

    header = lines[0].split("\t")
    if header == PAIRED_HEADER:
        detected_layout = "paired"
        expected_cols = 3
    elif header == SINGLE_HEADER:
        detected_layout = "single"
        expected_cols = 2
    else:
        raise ValueError(
            f"Invalid QIIME 2 manifest header in '{manifest_path}': {header}. "
            f"Expected {PAIRED_HEADER} for paired-end or {SINGLE_HEADER} for single-end."
        )

    if expected_layout is not None:
        norm_expected = expected_layout.strip().lower()
        if norm_expected not in VALID_LAYOUTS:
            raise ValueError(
                f"Invalid layout '{expected_layout}'. Choose from {VALID_LAYOUTS}."
            )
        if norm_expected != detected_layout:
            raise ValueError(
                f"Manifest layout mismatch: manifest '{manifest_path}' is '{detected_layout}', "
                f"but --layout '{norm_expected}' was requested."
            )

    seen_samples = set()
    sample_count = 0

    for line_num, line in enumerate(lines[1:], start=2):
        parts = line.split("\t")
        if len(parts) != expected_cols:
            raise ValueError(
                f"Mixed or malformed layout at line {line_num} of '{manifest_path}': "
                f"expected {expected_cols} tab-separated columns for '{detected_layout}' layout, "
                f"got {len(parts)}."
            )

        sample_id = parts[0].strip()
        if not sample_id:
            raise ValueError(f"Empty sample-id at line {line_num} of '{manifest_path}'.")
        if sample_id in seen_samples:
            raise ValueError(
                f"Duplicate sample-id '{sample_id}' at line {line_num} of '{manifest_path}'."
            )
        seen_samples.add(sample_id)

        for col_idx, path_str in enumerate(parts[1:], start=1):
            clean_path = path_str.strip()
            if not clean_path:
                raise ValueError(
                    f"Missing FASTQ path (mixed/incomplete layout) for sample '{sample_id}' "
                    f"at line {line_num}, column {col_idx + 1} of '{manifest_path}'."
                )
            fastq_path = Path(clean_path)
            if not fastq_path.is_file():
                raise FileNotFoundError(
                    f"FASTQ file listed in manifest not found for sample '{sample_id}': {fastq_path}"
                )

        sample_count += 1

    return detected_layout, sample_count


def build_manifest_from_dir(
    input_dir: Path,
    layout: Optional[str],
    out_manifest: Path,
) -> Tuple[Path, str, int]:
    """
    Scan a directory of FASTQ files and write a validated QIIME 2 Phred33V2 manifest.
    """
    input_dir = Path(input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input FASTQ directory not found: {input_dir}")

    fastq_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and _FASTQ_EXT_RE.search(p.name)
    )
    if not fastq_files:
        raise ValueError(f"No FASTQ files (.fastq/.fq/.fastq.gz/.fq.gz) found in {input_dir}")

    resolved_layout = layout.strip().lower() if layout else None
    if resolved_layout is not None and resolved_layout not in VALID_LAYOUTS:
        raise ValueError(f"Invalid layout '{layout}'. Choose from {VALID_LAYOUTS}.")

    if resolved_layout is None:
        matched_paired = [p for p in fastq_files if _PAIRED_SUFFIX_RE.match(p.name)]
        resolved_layout = "paired" if len(matched_paired) == len(fastq_files) else "single"

    out_manifest = Path(out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    rows: List[str] = []
    if resolved_layout == "paired":
        pairs: Dict[str, Dict[str, Path]] = {}
        unmatched: List[str] = []
        for fpath in fastq_files:
            m = _PAIRED_SUFFIX_RE.match(fpath.name)
            if not m:
                unmatched.append(fpath.name)
                continue
            sample_id = m.group("sample")
            read_num = m.group("r_read") or m.group("n_read")
            pairs.setdefault(sample_id, {})
            if read_num in pairs[sample_id]:
                raise ValueError(
                    f"Duplicate R{read_num} file detected for sample '{sample_id}' in {input_dir}."
                )
            pairs[sample_id][read_num] = fpath.resolve()

        if unmatched:
            raise ValueError(
                f"Cannot build paired manifest from {input_dir}: unmatched FASTQ filename(s): "
                f"{', '.join(unmatched[:5])}"
            )
        incomplete = [s for s, d in pairs.items() if "1" not in d or "2" not in d]
        if incomplete:
            raise ValueError(
                f"Incomplete paired-end FASTQ set in {input_dir} for sample(s): "
                f"{', '.join(sorted(incomplete)[:5])}"
            )

        rows.append("\t".join(PAIRED_HEADER))
        for sample_id in sorted(pairs):
            rows.append(
                f"{sample_id}\t{pairs[sample_id]['1']}\t{pairs[sample_id]['2']}"
            )
    else:
        rows.append("\t".join(SINGLE_HEADER))
        seen = set()
        for fpath in fastq_files:
            sample_id = _FASTQ_EXT_RE.sub("", fpath.name)
            if sample_id in seen:
                raise ValueError(
                    f"Duplicate sample ID '{sample_id}' inferred from {input_dir}."
                )
            seen.add(sample_id)
            rows.append(f"{sample_id}\t{fpath.resolve()}")

    out_manifest.write_bytes(("\n".join(rows) + "\n").encode("utf-8"))
    detected_layout, sample_count = validate_manifest(out_manifest, expected_layout=resolved_layout)
    return out_manifest, detected_layout, sample_count


def detect_dada2_base_transition_stats(
    subcommand: str,
    *,
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
) -> bool:
    """
    Detect whether 'qiime dada2 <subcommand>' supports/requires
    '--o-base-transition-stats' (introduced in QIIME 2 2025.x) by parsing --help once.
    """
    effective_env = _resolve_qiime_conda_env(conda_env)
    cache_key = (subcommand, effective_env)
    if cache_key in _DADA2_BASE_TRANSITION_CACHE:
        return _DADA2_BASE_TRANSITION_CACHE[cache_key]

    res = _run_qiime_command(
        ["qiime", "dada2", subcommand, "--help"],
        conda_env=conda_env,
        tmp_dir=tmp_dir,
        capture_output=True,
        check=True,
    )
    help_text = f"{res.stdout or ''}\n{res.stderr or ''}"
    supported = "--o-base-transition-stats" in help_text
    _DADA2_BASE_TRANSITION_CACHE[cache_key] = supported
    return supported


def _collect_tool_versions(
    *,
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Best-effort collection of QIIME 2 version string for provenance."""
    versions: Dict[str, str] = {}
    try:
        res = _run_qiime_command(
            ["qiime", "--version"],
            conda_env=conda_env,
            tmp_dir=tmp_dir,
            capture_output=True,
            check=False,
        )
        text = (res.stdout or "").strip()
        if text:
            versions["qiime"] = text.splitlines()[0].strip()
    except Exception:
        pass
    return versions


def _safe_int(val: Any) -> int:
    try:
        return int(round(float(str(val).strip())))
    except (ValueError, TypeError):
        return 0


def _pct(num: int, denom: int) -> str:
    if denom <= 0:
        return "0.00"
    return f"{(100.0 * num / denom):.2f}"


def parse_dada2_stats(stats_tsv: Path, layout: str) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Parse exported QIIME 2 DADA2 stats.tsv into standardized retention rows plus TOTAL.
    """
    columns = [
        "sample_id",
        "input",
        "filtered",
        "pct_filtered",
        "denoised",
        "merged",
        "pct_merged",
        "non_chimeric",
        "pct_non_chimeric",
    ]
    rows: List[Dict[str, str]] = []
    tot_in = 0
    tot_filt = 0
    tot_den = 0
    tot_mrg = 0
    tot_nc = 0

    with open(stats_tsv, "r", encoding="utf-8") as fh:
        lines = [ln.rstrip("\r\n") for ln in fh if ln.strip()]

    header_idx = None
    for idx, line in enumerate(lines):
        if not line.startswith("#"):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError(f"Empty or comment-only DADA2 stats file: {stats_tsv}")

    headers = lines[header_idx].split("\t")
    for line in lines[header_idx + 1:]:
        if line.startswith("#"):
            continue
        vals = line.split("\t")
        record = dict(zip(headers, vals))
        sample_id = record.get("sample-id", record.get("id", "")).strip()
        if not sample_id:
            continue

        n_in = _safe_int(record.get("input", 0))
        n_filt = _safe_int(record.get("filtered", 0))
        n_den = _safe_int(record.get("denoised", 0))
        n_nc = _safe_int(record.get("non-chimeric", 0))

        tot_in += n_in
        tot_filt += n_filt
        tot_den += n_den
        tot_nc += n_nc

        if layout == "paired" and "merged" in record:
            n_mrg = _safe_int(record.get("merged", 0))
            tot_mrg += n_mrg
            merged_str = str(n_mrg)
            pct_merged_str = _pct(n_mrg, n_in)
        else:
            merged_str = "NA"
            pct_merged_str = "NA"

        rows.append({
            "sample_id": sample_id,
            "input": str(n_in),
            "filtered": str(n_filt),
            "pct_filtered": _pct(n_filt, n_in),
            "denoised": str(n_den),
            "merged": merged_str,
            "pct_merged": pct_merged_str,
            "non_chimeric": str(n_nc),
            "pct_non_chimeric": _pct(n_nc, n_in),
        })

    rows.append({
        "sample_id": "TOTAL",
        "input": str(tot_in),
        "filtered": str(tot_filt),
        "pct_filtered": _pct(tot_filt, tot_in),
        "denoised": str(tot_den),
        "merged": str(tot_mrg) if layout == "paired" else "NA",
        "pct_merged": _pct(tot_mrg, tot_in) if layout == "paired" else "NA",
        "non_chimeric": str(tot_nc),
        "pct_non_chimeric": _pct(tot_nc, tot_in),
    })
    return columns, rows


def parse_deblur_stats(stats_file: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    """
    Parse exported QIIME 2 Deblur stats.csv (or stats.tsv) into standardized retention rows plus TOTAL.
    """
    columns = [
        "sample_id",
        "reads_raw",
        "reads_derep",
        "reads_deblur",
        "reads_chimeric",
        "reads_hit_reference",
        "pct_hit_reference",
    ]
    rows: List[Dict[str, str]] = []
    tot_raw = 0
    tot_derep = 0
    tot_deblur = 0
    tot_chim = 0
    tot_hit = 0

    delimiter = "\t" if stats_file.suffix.lower() == ".tsv" else ","
    with open(stats_file, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        for record in reader:
            sample_id = (record.get("sample-id") or record.get("id") or "").strip()
            if not sample_id or sample_id.startswith("#"):
                continue

            n_raw = _safe_int(record.get("reads-raw", 0))
            n_derep = _safe_int(record.get("reads-derep", 0))
            n_deblur = _safe_int(record.get("reads-deblur", 0))
            n_chim = _safe_int(record.get("reads-chimeric", 0))
            n_hit = _safe_int(record.get("reads-hit-reference", 0))

            tot_raw += n_raw
            tot_derep += n_derep
            tot_deblur += n_deblur
            tot_chim += n_chim
            tot_hit += n_hit

            rows.append({
                "sample_id": sample_id,
                "reads_raw": str(n_raw),
                "reads_derep": str(n_derep),
                "reads_deblur": str(n_deblur),
                "reads_chimeric": str(n_chim),
                "reads_hit_reference": str(n_hit),
                "pct_hit_reference": _pct(n_hit, n_raw),
            })

    rows.append({
        "sample_id": "TOTAL",
        "reads_raw": str(tot_raw),
        "reads_derep": str(tot_derep),
        "reads_deblur": str(tot_deblur),
        "reads_chimeric": str(tot_chim),
        "reads_hit_reference": str(tot_hit),
        "pct_hit_reference": _pct(tot_hit, tot_raw),
    })
    return columns, rows


def _write_retention_tsv(path: Path, columns: List[str], rows: List[Dict[str, str]]) -> None:
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(row.get(col, "") for col in columns))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_cutadapt_cmd(
    *,
    layout: str,
    input_qza: Path,
    output_qza: Path,
    threads: int,
    primer_f: Optional[str],
    primer_r: Optional[str],
    adapter_f: Optional[str],
    adapter_r: Optional[str],
    discard_untrimmed: bool,
) -> List[str]:
    """Build the q2-cutadapt trim-paired or trim-single command."""
    if layout == "paired":
        cmd = [
            "qiime", "cutadapt", "trim-paired",
            "--i-demultiplexed-sequences", str(input_qza),
            "--p-cores", str(threads),
            "--o-trimmed-sequences", str(output_qza),
        ]
        for flag, val in (
            ("--p-front-f", primer_f),
            ("--p-front-r", primer_r),
            ("--p-adapter-f", adapter_f),
            ("--p-adapter-r", adapter_r),
        ):
            if val:
                cmd.extend([flag, val])
    else:
        cmd = [
            "qiime", "cutadapt", "trim-single",
            "--i-demultiplexed-sequences", str(input_qza),
            "--p-cores", str(threads),
            "--o-trimmed-sequences", str(output_qza),
        ]
        for flag, val in (("--p-front", primer_f), ("--p-adapter", adapter_f)):
            if val:
                cmd.extend([flag, val])
    if discard_untrimmed:
        cmd.append("--p-discard-untrimmed")
    return cmd


def _build_dada2_cmd(
    *,
    layout: str,
    input_qza: Path,
    table_qza: Path,
    rep_seqs_qza: Path,
    stats_qza: Path,
    base_transition_qza: Optional[Path],
    trunc_len_f: int,
    trunc_len_r: Optional[int],
    trim_left_f: int,
    trim_left_r: int,
    max_ee_f: float,
    max_ee_r: float,
    n_reads_learn: int,
    threads: int,
) -> List[str]:
    """Build the q2-dada2 denoise-paired or denoise-single command."""
    if layout == "paired":
        cmd = [
            "qiime", "dada2", "denoise-paired",
            "--i-demultiplexed-seqs", str(input_qza),
            "--p-trunc-len-f", str(trunc_len_f),
            "--p-trunc-len-r", str(trunc_len_r),
            "--p-trim-left-f", str(trim_left_f),
            "--p-trim-left-r", str(trim_left_r),
            "--p-max-ee-f", str(max_ee_f),
            "--p-max-ee-r", str(max_ee_r),
        ]
    else:
        cmd = [
            "qiime", "dada2", "denoise-single",
            "--i-demultiplexed-seqs", str(input_qza),
            "--p-trunc-len", str(trunc_len_f),
            "--p-trim-left", str(trim_left_f),
            "--p-max-ee", str(max_ee_f),
        ]
    cmd.extend([
        "--p-n-reads-learn", str(n_reads_learn),
        "--p-n-threads", str(threads),
        "--o-table", str(table_qza),
        "--o-representative-sequences", str(rep_seqs_qza),
        "--o-denoising-stats", str(stats_qza),
    ])
    if base_transition_qza is not None:
        cmd.extend(["--o-base-transition-stats", str(base_transition_qza)])
    return cmd


def _export_and_parse_stats(
    *,
    denoiser_norm: str,
    layout: str,
    stats_qza: Path,
    work_tmp_dir: Path,
    output_dir: Path,
    conda_env: Optional[str],
    commands_executed: List[List[str]],
) -> Tuple[Path, Path]:
    """Export denoising stats artifact and write standardized TSV summaries."""
    exported_stats_dir = work_tmp_dir / "exported_stats"
    exported_stats_dir.mkdir(parents=True, exist_ok=True)
    cmd_export = [
        "qiime", "tools", "export",
        "--input-path", str(stats_qza),
        "--output-path", str(exported_stats_dir),
    ]
    commands_executed.append(cmd_export)
    _run_qiime_command(cmd_export, conda_env=conda_env, tmp_dir=work_tmp_dir)

    if denoiser_norm == "dada2":
        raw_stats = exported_stats_dir / "stats.tsv"
        if not raw_stats.is_file():
            raise FileNotFoundError(f"Expected exported DADA2 stats file not found: {raw_stats}")
        cols, rows = parse_dada2_stats(raw_stats, layout=layout)
    else:
        raw_stats = exported_stats_dir / "stats.csv"
        if not raw_stats.is_file():
            raw_stats = exported_stats_dir / "stats.tsv"
            if not raw_stats.is_file():
                raise FileNotFoundError(
                    f"Expected exported Deblur stats file not found in {exported_stats_dir}"
                )
        cols, rows = parse_deblur_stats(raw_stats)

    stats_tsv = output_dir / "denoising-stats.tsv"
    retention_summary_tsv = output_dir / "retention_summary.tsv"
    _write_retention_tsv(stats_tsv, cols, rows)
    _write_retention_tsv(retention_summary_tsv, cols, rows)
    return stats_tsv, retention_summary_tsv


def denoise_reads(
    *,
    denoiser: str,
    output_dir: Path,
    manifest: Optional[Path] = None,
    input_dir: Optional[Path] = None,
    layout: Optional[str] = None,
    primer_f: Optional[str] = None,
    primer_r: Optional[str] = None,
    adapter_f: Optional[str] = None,
    adapter_r: Optional[str] = None,
    discard_untrimmed: bool = False,
    trunc_len_f: Optional[int] = None,
    trunc_len_r: Optional[int] = None,
    trim_left_f: int = 0,
    trim_left_r: int = 0,
    max_ee_f: float = 2.0,
    max_ee_r: float = 2.0,
    n_reads_learn: int = 1000000,
    trim_length: Optional[int] = None,
    min_reads: int = 10,
    min_size: int = 2,
    threads: int = 1,
    tmp_dir: Optional[Path] = None,
    conda_env: Optional[str] = None,
) -> DenoiseResult:
    """
    Import FASTQ reads into QIIME 2, optionally trim primers with q2-cutadapt,
    denoise with q2-dada2 or q2-deblur (with q2-vsearch merge-pairs for paired
    Deblur), export standardized retention stats, and record provenance.
    """
    denoiser_norm = (denoiser or "").strip().lower()
    if denoiser_norm not in VALID_DENOISERS:
        raise ValueError(f"Unsupported denoiser '{denoiser}'. Choose from {VALID_DENOISERS}.")
    if bool(manifest) == bool(input_dir):
        raise ValueError("Provide exactly one of --manifest or --input-dir.")
    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}.")

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if tmp_dir is not None:
        base_tmp_dir = Path(tmp_dir).expanduser().resolve()
    elif os.environ.get("TMPDIR"):
        base_tmp_dir = Path(os.environ["TMPDIR"]).expanduser().resolve()
    else:
        base_tmp_dir = output_dir / ".denoise_tmp"
    base_tmp_dir.mkdir(parents=True, exist_ok=True)
    work_tmp_dir = base_tmp_dir / f"pgptracker_denoise_{uuid.uuid4().hex[:10]}"
    work_tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Validate or build manifest
        if manifest is not None:
            manifest_path = Path(manifest).expanduser().resolve()
            resolved_layout, sample_count = validate_manifest(manifest_path, expected_layout=layout)
        else:
            assert input_dir is not None
            manifest_path, resolved_layout, sample_count = build_manifest_from_dir(
                Path(input_dir), layout=layout, out_manifest=work_tmp_dir / "pgptracker_manifest.tsv",
            )

        # 2. Validate primer/adapter and explicit truncation parameters
        if resolved_layout == "single" and (primer_r or adapter_r):
            raise ValueError("--primer-r and --adapter-r are only valid for paired-end layout.")
        if denoiser_norm == "dada2":
            if trunc_len_f is None or trunc_len_f < 0:
                raise ValueError("DADA2 requires an explicit --trunc-len-f >= 0 (no hidden default).")
            if resolved_layout == "paired" and (trunc_len_r is None or trunc_len_r < 0):
                raise ValueError("Paired-end DADA2 requires an explicit --trunc-len-r >= 0 (no hidden default).")
        elif trim_length is None or trim_length <= 0:
            raise ValueError("Deblur requires an explicit positive --trim-length > 0 (no hidden default).")

        commands_executed: List[List[str]] = []

        # 3. Import manifest into QIIME 2 artifact
        demux_qza = work_tmp_dir / "demux.qza"
        is_paired = resolved_layout == "paired"
        cmd_import = [
            "qiime", "tools", "import",
            "--type", "SampleData[PairedEndSequencesWithQuality]" if is_paired else "SampleData[SequencesWithQuality]",
            "--input-path", str(manifest_path),
            "--output-path", str(demux_qza),
            "--input-format", "PairedEndFastqManifestPhred33V2" if is_paired else "SingleEndFastqManifestPhred33V2",
        ]
        commands_executed.append(cmd_import)
        _run_qiime_command(cmd_import, conda_env=conda_env, tmp_dir=work_tmp_dir)
        current_qza = demux_qza

        # 4. Optional primer/adapter trimming via q2-cutadapt
        cutadapt_used = bool(primer_f or primer_r or adapter_f or adapter_r)
        if cutadapt_used:
            trimmed_qza = work_tmp_dir / "trimmed.qza"
            cmd_cut = _build_cutadapt_cmd(
                layout=resolved_layout, input_qza=current_qza, output_qza=trimmed_qza,
                threads=threads, primer_f=primer_f, primer_r=primer_r,
                adapter_f=adapter_f, adapter_r=adapter_r, discard_untrimmed=discard_untrimmed,
            )
            commands_executed.append(cmd_cut)
            _run_qiime_command(cmd_cut, conda_env=conda_env, tmp_dir=work_tmp_dir)
            current_qza = trimmed_qza

        # 5. Denoise
        table_qza = output_dir / "table.qza"
        rep_seqs_qza = output_dir / "rep-seqs.qza"
        stats_qza = output_dir / "denoising-stats.qza"
        base_transition_qza: Optional[Path] = None
        base_transition_detected = False

        if denoiser_norm == "dada2":
            subcmd = "denoise-paired" if is_paired else "denoise-single"
            base_transition_detected = detect_dada2_base_transition_stats(
                subcmd, conda_env=conda_env, tmp_dir=work_tmp_dir,
            )
            if base_transition_detected:
                base_transition_qza = output_dir / "base-transition-stats.qza"
            cmd_denoise = _build_dada2_cmd(
                layout=resolved_layout, input_qza=current_qza, table_qza=table_qza,
                rep_seqs_qza=rep_seqs_qza, stats_qza=stats_qza,
                base_transition_qza=base_transition_qza,
                trunc_len_f=int(trunc_len_f), trunc_len_r=trunc_len_r,
                trim_left_f=trim_left_f, trim_left_r=trim_left_r,
                max_ee_f=max_ee_f, max_ee_r=max_ee_r,
                n_reads_learn=n_reads_learn, threads=threads,
            )
            commands_executed.append(cmd_denoise)
            _run_qiime_command(cmd_denoise, conda_env=conda_env, tmp_dir=work_tmp_dir)
        else:
            if is_paired:
                merged_qza = work_tmp_dir / "merged.qza"
                cmd_merge = [
                    "qiime", "vsearch", "merge-pairs",
                    "--i-demultiplexed-seqs", str(current_qza),
                    "--p-threads", str(threads),
                    "--o-merged-sequences", str(merged_qza),
                    "--o-unmerged-sequences", str(work_tmp_dir / "unmerged.qza"),
                ]
                commands_executed.append(cmd_merge)
                _run_qiime_command(cmd_merge, conda_env=conda_env, tmp_dir=work_tmp_dir)
                current_qza = merged_qza

            cmd_denoise = [
                "qiime", "deblur", "denoise-16S",
                "--i-demultiplexed-seqs", str(current_qza),
                "--p-trim-length", str(trim_length),
                "--p-left-trim-len", str(trim_left_f),
                "--p-min-reads", str(min_reads),
                "--p-min-size", str(min_size),
                "--p-sample-stats",
                "--p-jobs-to-start", str(threads),
                "--o-table", str(table_qza),
                "--o-representative-sequences", str(rep_seqs_qza),
                "--o-stats", str(stats_qza),
            ]
            commands_executed.append(cmd_denoise)
            _run_qiime_command(cmd_denoise, conda_env=conda_env, tmp_dir=work_tmp_dir)

        # 6. Export denoising stats and write standardized retention summaries
        stats_tsv, retention_summary_tsv = _export_and_parse_stats(
            denoiser_norm=denoiser_norm, layout=resolved_layout, stats_qza=stats_qza,
            work_tmp_dir=work_tmp_dir, output_dir=output_dir,
            conda_env=conda_env, commands_executed=commands_executed,
        )

        # 7. Write provenance JSON
        provenance_json = output_dir / "denoise_provenance.json"
        provenance_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "denoiser": denoiser_norm,
            "layout": resolved_layout,
            "sample_count": sample_count,
            "manifest": str(manifest_path) if manifest is not None else None,
            "input_dir": str(Path(input_dir).expanduser().resolve()) if input_dir else None,
            "cutadapt_used": cutadapt_used,
            "base_transition_stats_detected": base_transition_detected,
            "parameters": {
                "primer_f": primer_f, "primer_r": primer_r,
                "adapter_f": adapter_f, "adapter_r": adapter_r,
                "discard_untrimmed": discard_untrimmed,
                "trunc_len_f": trunc_len_f, "trunc_len_r": trunc_len_r,
                "trim_left_f": trim_left_f, "trim_left_r": trim_left_r,
                "max_ee_f": max_ee_f, "max_ee_r": max_ee_r,
                "n_reads_learn": n_reads_learn, "trim_length": trim_length,
                "min_reads": min_reads, "min_size": min_size,
                "threads": threads, "tmp_dir": str(base_tmp_dir), "conda_env": conda_env,
            },
            "tool_versions": _collect_tool_versions(conda_env=conda_env, tmp_dir=work_tmp_dir),
            "outputs": {
                "table_qza": str(table_qza), "rep_seqs_qza": str(rep_seqs_qza),
                "stats_qza": str(stats_qza), "stats_tsv": str(stats_tsv),
                "retention_summary_tsv": str(retention_summary_tsv),
                "base_transition_stats_qza": str(base_transition_qza) if base_transition_qza else None,
            },
            "commands_executed": commands_executed,
        }
        provenance_json.write_text(json.dumps(provenance_payload, indent=2) + "\n", encoding="utf-8")

        return DenoiseResult(
            denoiser=denoiser_norm, layout=resolved_layout,
            table_qza=table_qza, rep_seqs_qza=rep_seqs_qza,
            stats_qza=stats_qza, stats_tsv=stats_tsv,
            retention_summary_tsv=retention_summary_tsv,
            provenance_json=provenance_json,
            base_transition_stats_qza=base_transition_qza,
            commands_executed=commands_executed,
        )
    finally:
        shutil.rmtree(work_tmp_dir, ignore_errors=True)
