"""
Structured provenance emission and validation for functional inference runs.

Emits ``provenance.json`` recording software/git/tool versions, verified
external database SHA-256 digests, execution parameters, input counts/hashes,
and runtime resource telemetry (wall-clock, RSS, temp disk, swap delta).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional

from pgptracker.inference.manifest import compute_file_sha256

PROVENANCE_SCHEMA_VERSION = "1.0"


def detect_pgptracker_version() -> str:
    """Return installed pgptracker package version, or 'dev'."""
    try:
        return pkg_version("pgptracker")
    except PackageNotFoundError:
        return "dev"


def detect_git_commit(repo_hint: Optional[Path] = None) -> str:
    """Dynamically detect active short git commit hash (or 'unknown')."""
    search_dir = repo_hint or Path(__file__).resolve().parents[3]
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(search_dir),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def build_provenance(
    *,
    backend_name: str,
    backend_version: str,
    execution_mode: str,
    tools: Dict[str, Dict[str, str]],
    database_id: str,
    database_version: str,
    manifest_sha256: str,
    verified_files_sha256: Dict[str, str],
    parameters: Dict[str, Any],
    rep_seqs_path: Path,
    feature_table_path: Optional[Path],
    n_input_asvs: int,
    n_aligned_kept: int,
    n_poor_align_excluded: int,
    n_nsti_excluded: int,
    wall_seconds_total: float,
    wall_seconds_by_step: Dict[str, float],
    peak_rss_mb: float,
    peak_tmp_disk_mb: float,
    swap_used_delta_mb: float,
    warnings: Optional[List[str]] = None,
    domain_mode: Optional[str] = None,
    n_bacteria_assigned: Optional[int] = None,
    n_archaea_assigned: Optional[int] = None,
    n_unassigned: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble the canonical ``provenance.json`` dictionary."""
    rep_sha = compute_file_sha256(rep_seqs_path) if rep_seqs_path.is_file() else ""
    table_sha = (
        compute_file_sha256(feature_table_path)
        if feature_table_path is not None and feature_table_path.is_file()
        else None
    )

    inputs_section: Dict[str, Any] = {
        "rep_seqs_sha256": rep_sha,
        "feature_table_sha256": table_sha,
        "n_input_asvs": int(n_input_asvs),
        "n_aligned_kept": int(n_aligned_kept),
        "n_poor_align_excluded": int(n_poor_align_excluded),
        "n_nsti_excluded": int(n_nsti_excluded),
    }
    if domain_mode is not None:
        inputs_section["domain_mode"] = str(domain_mode)
    if n_bacteria_assigned is not None:
        inputs_section["n_bacteria_assigned"] = int(n_bacteria_assigned)
    if n_archaea_assigned is not None:
        inputs_section["n_archaea_assigned"] = int(n_archaea_assigned)
    if n_unassigned is not None:
        inputs_section["n_unassigned"] = int(n_unassigned)

    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "pgptracker_version": detect_pgptracker_version(),
        "git_commit": detect_git_commit(),
        "backend": {
            "name": backend_name,
            "version": backend_version,
            "execution_mode": execution_mode,
            "tools": tools,
        },
        "database": {
            "database_id": database_id,
            "database_version": database_version,
            "manifest_sha256": manifest_sha256,
            "verified_files_sha256": dict(sorted(verified_files_sha256.items())),
        },
        "parameters": dict(parameters),
        "inputs": inputs_section,
        "runtime_telemetry": {
            "wall_seconds_total": round(float(wall_seconds_total), 4),
            "wall_seconds_by_step": {
                k: round(float(v), 4) for k, v in wall_seconds_by_step.items()
            },
            "peak_rss_mb": round(float(peak_rss_mb), 2),
            "peak_tmp_disk_mb": round(float(peak_tmp_disk_mb), 2),
            "swap_used_delta_mb": round(float(swap_used_delta_mb), 2),
        },
        "warnings": list(warnings or []),
    }


def write_provenance(provenance: Dict[str, Any], output_path: Path) -> Path:
    """Write ``provenance.json`` atomically with deterministic formatting."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(output_path)
    return output_path


def validate_provenance(provenance: Dict[str, Any]) -> None:
    """Validate that a provenance dictionary conforms to required schema keys."""
    required_top = (
        "schema_version",
        "pgptracker_version",
        "git_commit",
        "backend",
        "database",
        "parameters",
        "inputs",
        "runtime_telemetry",
        "warnings",
    )
    missing = [k for k in required_top if k not in provenance]
    if missing:
        raise ValueError(f"Provenance missing required top-level key(s): {', '.join(missing)}")

    for k in ("name", "version", "execution_mode", "tools"):
        if k not in provenance["backend"]:
            raise ValueError(f"Provenance backend section missing '{k}'")

    for k in ("database_id", "database_version", "manifest_sha256", "verified_files_sha256"):
        if k not in provenance["database"]:
            raise ValueError(f"Provenance database section missing '{k}'")

    for k in (
        "seed",
        "threads",
        "epa_chunk_size",
        "hsp_chunk_size",
        "min_align",
        "max_nsti",
        "min_edge_length",
        "hsp_method",
        "filter_acc_lwr",
        "filter_max",
        "ram_budget_gb",
        "tmp_dir",
        "tmp_fs_type",
    ):
        if k not in provenance["parameters"]:
            raise ValueError(f"Provenance parameters section missing '{k}'")

    for k in (
        "wall_seconds_total",
        "wall_seconds_by_step",
        "peak_rss_mb",
        "peak_tmp_disk_mb",
        "swap_used_delta_mb",
    ):
        if k not in provenance["runtime_telemetry"]:
            raise ValueError(f"Provenance runtime_telemetry section missing '{k}'")
