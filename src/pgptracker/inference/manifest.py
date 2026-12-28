"""
External database manifest loader and SHA-256 verifier.

Reference databases (phylogenies, MSAs, profile HMMs, GTR models, and trait
tables) live strictly outside the PGPTracker repository and package. This
module validates ``db_manifest.json`` and verifies every referenced file's
SHA-256 digest and byte size before any external binary is invoked.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple


MANIFEST_FILENAME = "db_manifest.json"
DEFAULT_DB_ENV_VAR = "PGPTRACKER_DB_DIR"
DEFAULT_EXTERNAL_DB_DIR = Path.home() / "pgptracker_dbs" / "bac_16s_ko_ext_v1"
DEFAULT_DUAL_EXTERNAL_DB_DIR = Path.home() / "pgptracker_dbs" / "bac_arc_16s_ko_ext_v1"
SUPPORTED_MANIFEST_SCHEMA_VERSIONS = {"1.0"}
REQUIRED_DOMAIN_FILE_KEYS = (
    "ref_msa",
    "ref_tree",
    "ref_hmm",
    "ref_model",
    "marker_traits",
    "ko_traits",
)


class ManifestError(RuntimeError):
    """Base error for missing or malformed database manifests."""


class ManifestVerificationError(ManifestError):
    """Raised when SHA-256 digest or byte size verification fails."""


@dataclass(frozen=True)
class DatabaseFileSpec:
    """Single reference file entry inside a domain specification."""

    key: str
    relative_path: str
    resolved_path: Path
    expected_sha256: str
    expected_bytes: int


@dataclass(frozen=True)
class DomainDatabaseSpec:
    """Reference files for a single phylogenetic domain (e.g., bacteria or archaea)."""

    domain: str
    ref_msa: DatabaseFileSpec
    ref_tree: DatabaseFileSpec
    ref_hmm: DatabaseFileSpec
    ref_model: DatabaseFileSpec
    marker_traits: DatabaseFileSpec
    ko_traits: DatabaseFileSpec
    alignment_columns: Optional[int] = None
    hmm_match_states: Optional[int] = None

    def all_files(self) -> Tuple[DatabaseFileSpec, ...]:
        return (
            self.ref_msa,
            self.ref_tree,
            self.ref_hmm,
            self.ref_model,
            self.marker_traits,
            self.ko_traits,
        )


@dataclass(frozen=True)
class DatabaseManifest:
    """Parsed external database manifest."""

    schema_version: str
    database_id: str
    database_version: str
    domain_mode: str
    source_description: str
    license_notice: str
    alignment_columns: int
    hmm_match_states: Optional[int]
    manifest_path: Path
    db_root: Path
    manifest_sha256: str
    domains: Dict[str, DomainDatabaseSpec]


@dataclass(frozen=True)
class VerifiedDatabase:
    """Verified database manifest along with observed SHA-256 hashes per asset."""

    manifest: DatabaseManifest
    verified_files_sha256: Dict[str, str]


@dataclass(frozen=True)
class FileVerificationIssue:
    """Single mismatch or missing-asset finding returned by ``verify_database_report``."""

    asset_key: str
    path: Path
    reason: str


@dataclass(frozen=True)
class DatabaseVerificationReport:
    """Full per-asset verification outcome for ``pgptracker db verify``."""

    manifest: DatabaseManifest
    verified_files_sha256: Dict[str, str]
    issues: Tuple[FileVerificationIssue, ...]

    @property
    def ok(self) -> bool:
        return len(self.issues) == 0


def compute_file_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file using streaming I/O."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def resolve_manifest_path(
    db_dir: Optional[Path] = None,
    db_manifest_path: Optional[Path] = None,
) -> Path:
    """
    Resolve the path to ``db_manifest.json`` from explicit CLI args,
    ``$PGPTRACKER_DB_DIR``, or the default external directory.
    """
    if db_manifest_path is not None:
        p = Path(db_manifest_path).expanduser().resolve()
        if p.is_dir():
            p = p / MANIFEST_FILENAME
        if not p.is_file():
            raise ManifestError(f"Database manifest not found: {p}")
        return p

    if db_dir is not None:
        d = Path(db_dir).expanduser().resolve()
        p = d if d.is_file() else d / MANIFEST_FILENAME
        if not p.is_file():
            raise ManifestError(
                f"Database manifest '{MANIFEST_FILENAME}' not found under --db-dir: {d}"
            )
        return p

    env_val = os.environ.get(DEFAULT_DB_ENV_VAR)
    if env_val:
        d = Path(env_val).expanduser().resolve()
        p = d if d.is_file() else d / MANIFEST_FILENAME
        if not p.is_file():
            raise ManifestError(
                f"Database manifest '{MANIFEST_FILENAME}' not found under "
                f"${DEFAULT_DB_ENV_VAR}={env_val}"
            )
        return p

    for candidate_dir in (DEFAULT_DUAL_EXTERNAL_DB_DIR, DEFAULT_EXTERNAL_DB_DIR):
        candidate_manifest = candidate_dir / MANIFEST_FILENAME
        if candidate_manifest.is_file():
            return candidate_manifest.resolve()

    raise ManifestError(
        "External reference database manifest not configured. "
        f"Provide --db-dir <path>, set ${DEFAULT_DB_ENV_VAR}, or build an external "
        f"database with 'pgptracker db build --out-dir {DEFAULT_DUAL_EXTERNAL_DB_DIR}'."
    )


def _resolve_asset_path(db_root: Path, rel_path: str) -> Path:
    """Resolve an asset path safely relative to db_root (or explicit absolute path)."""
    candidate = Path(rel_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    resolved = (db_root / candidate).resolve()
    # Guard against accidental traversal outside db_root for relative paths
    try:
        resolved.relative_to(db_root.resolve())
    except ValueError as exc:
        raise ManifestError(
            f"Relative database path '{rel_path}' escapes database root '{db_root}'."
        ) from exc
    return resolved


def load_manifest(
    db_dir: Optional[Path] = None,
    db_manifest_path: Optional[Path] = None,
) -> DatabaseManifest:
    """Parse and validate schema structure of ``db_manifest.json``."""
    manifest_path = resolve_manifest_path(db_dir=db_dir, db_manifest_path=db_manifest_path)
    db_root = manifest_path.parent.resolve()
    manifest_sha256 = compute_file_sha256(manifest_path)

    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Malformed JSON in database manifest {manifest_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ManifestError(f"Database manifest must be a JSON object: {manifest_path}")

    required_top = (
        "schema_version",
        "database_id",
        "database_version",
        "domain_mode",
        "license_notice",
        "domains",
    )
    missing_top = [k for k in required_top if k not in raw]
    if missing_top:
        raise ManifestError(
            f"Database manifest {manifest_path} missing required field(s): {', '.join(missing_top)}"
        )

    schema_version = str(raw["schema_version"])
    if schema_version not in SUPPORTED_MANIFEST_SCHEMA_VERSIONS:
        raise ManifestError(
            f"Unsupported db_manifest schema_version '{schema_version}' "
            f"(supported: {sorted(SUPPORTED_MANIFEST_SCHEMA_VERSIONS)})."
        )

    top_alignment_columns: Optional[int] = None
    if raw.get("alignment_columns") is not None:
        top_alignment_columns = int(raw["alignment_columns"])
        if top_alignment_columns <= 0:
            raise ManifestError(f"alignment_columns must be > 0, got {top_alignment_columns}")

    hmm_match_states = raw.get("hmm_match_states")
    if hmm_match_states is not None:
        hmm_match_states = int(hmm_match_states)
        if hmm_match_states <= 0:
            raise ManifestError(f"hmm_match_states must be > 0, got {hmm_match_states}")

    domains_raw = raw["domains"]
    if not isinstance(domains_raw, dict) or not domains_raw:
        raise ManifestError("Database manifest 'domains' must be a non-empty mapping.")

    single_domain_manifest = len(domains_raw) == 1
    parsed_domains: Dict[str, DomainDatabaseSpec] = {}
    for dom_name, dom_obj in domains_raw.items():
        if not isinstance(dom_obj, dict):
            raise ManifestError(f"Domain entry '{dom_name}' must be a JSON object.")
        missing_keys = [k for k in REQUIRED_DOMAIN_FILE_KEYS if k not in dom_obj]
        if missing_keys:
            raise ManifestError(
                f"Domain '{dom_name}' in {manifest_path} missing required file(s): "
                f"{', '.join(missing_keys)}"
            )
        specs: Dict[str, DatabaseFileSpec] = {}
        for key in REQUIRED_DOMAIN_FILE_KEYS:
            entry = dom_obj[key]
            if not isinstance(entry, dict):
                raise ManifestError(f"Entry '{dom_name}.{key}' must be a JSON object.")
            for field_name in ("path", "sha256", "bytes"):
                if field_name not in entry:
                    raise ManifestError(
                        f"Entry '{dom_name}.{key}' missing required field '{field_name}'."
                    )
            sha_hex = str(entry["sha256"]).strip().lower()
            if len(sha_hex) != 64 or any(c not in "0123456789abcdef" for c in sha_hex):
                raise ManifestError(
                    f"Entry '{dom_name}.{key}' has invalid SHA-256 hex digest: '{sha_hex}'"
                )
            byte_len = int(entry["bytes"])
            if byte_len <= 0:
                raise ManifestError(
                    f"Entry '{dom_name}.{key}' must specify positive 'bytes', got {byte_len}"
                )
            rel_path = str(entry["path"])
            specs[key] = DatabaseFileSpec(
                key=key,
                relative_path=rel_path,
                resolved_path=_resolve_asset_path(db_root, rel_path),
                expected_sha256=sha_hex,
                expected_bytes=byte_len,
            )

        dom_align_raw = dom_obj.get("alignment_columns")
        if dom_align_raw is not None:
            dom_align_cols = int(dom_align_raw)
            if dom_align_cols <= 0:
                raise ManifestError(
                    f"Domain '{dom_name}' alignment_columns must be > 0, got {dom_align_cols}"
                )
        elif top_alignment_columns is not None:
            dom_align_cols = top_alignment_columns
        else:
            raise ManifestError(
                f"Domain '{dom_name}' in {manifest_path} missing 'alignment_columns' "
                "and no top-level 'alignment_columns' was provided."
            )

        dom_hmm_raw = dom_obj.get("hmm_match_states")
        if dom_hmm_raw is not None:
            dom_hmm_states: Optional[int] = int(dom_hmm_raw)
            if dom_hmm_states <= 0:
                raise ManifestError(
                    f"Domain '{dom_name}' hmm_match_states must be > 0, got {dom_hmm_states}"
                )
        elif single_domain_manifest:
            dom_hmm_states = hmm_match_states
        else:
            dom_hmm_states = None

        parsed_domains[dom_name] = DomainDatabaseSpec(
            domain=dom_name,
            ref_msa=specs["ref_msa"],
            ref_tree=specs["ref_tree"],
            ref_hmm=specs["ref_hmm"],
            ref_model=specs["ref_model"],
            marker_traits=specs["marker_traits"],
            ko_traits=specs["ko_traits"],
            alignment_columns=dom_align_cols,
            hmm_match_states=dom_hmm_states,
        )

    alignment_columns = (
        top_alignment_columns
        if top_alignment_columns is not None
        else max(d.alignment_columns or 0 for d in parsed_domains.values())
    )

    return DatabaseManifest(
        schema_version=schema_version,
        database_id=str(raw["database_id"]),
        database_version=str(raw["database_version"]),
        domain_mode=str(raw["domain_mode"]),
        source_description=str(raw.get("source_description", "")),
        license_notice=str(raw["license_notice"]),
        alignment_columns=alignment_columns,
        hmm_match_states=hmm_match_states,
        manifest_path=manifest_path,
        db_root=db_root,
        manifest_sha256=manifest_sha256,
        domains=parsed_domains,
    )


def verify_manifest(
    manifest: DatabaseManifest,
    domains_to_verify: Optional[Tuple[str, ...]] = None,
) -> VerifiedDatabase:
    """
    Verify existence, byte size, and SHA-256 digest of every database asset.
    Fails fast with ``ManifestVerificationError`` before any binary is launched.
    """
    selected = domains_to_verify or tuple(manifest.domains.keys())
    verified_hashes: Dict[str, str] = {}

    for dom_name in selected:
        if dom_name not in manifest.domains:
            raise ManifestVerificationError(
                f"Requested domain '{dom_name}' not present in manifest "
                f"{manifest.manifest_path} (available: {sorted(manifest.domains.keys())})."
            )
        dom_spec = manifest.domains[dom_name]
        for fspec in dom_spec.all_files():
            full_key = f"{dom_name}.{fspec.key}"
            path = fspec.resolved_path
            if not path.is_file():
                raise ManifestVerificationError(
                    f"Database asset '{full_key}' is missing: {path}"
                )
            actual_bytes = path.stat().st_size
            if actual_bytes != fspec.expected_bytes:
                raise ManifestVerificationError(
                    f"Byte size mismatch for '{full_key}' ({path}): "
                    f"expected {fspec.expected_bytes}, got {actual_bytes}"
                )
            actual_sha = compute_file_sha256(path)
            if actual_sha != fspec.expected_sha256:
                raise ManifestVerificationError(
                    f"SHA-256 mismatch for '{full_key}' ({path}): "
                    f"expected {fspec.expected_sha256}, got {actual_sha}"
                )
            verified_hashes[full_key] = actual_sha

    return VerifiedDatabase(
        manifest=manifest,
        verified_files_sha256=verified_hashes,
    )


def verify_database_report(
    manifest: DatabaseManifest,
    domains_to_verify: Optional[Tuple[str, ...]] = None,
) -> DatabaseVerificationReport:
    """
    Check every database asset for presence, byte size, and SHA-256 digest,
    returning all mismatches in a structured report.
    """
    selected = domains_to_verify or tuple(manifest.domains.keys())
    verified_hashes: Dict[str, str] = {}
    issues = []

    for dom_name in selected:
        if dom_name not in manifest.domains:
            issues.append(
                FileVerificationIssue(
                    asset_key=dom_name,
                    path=manifest.manifest_path,
                    reason=(
                        f"Requested domain '{dom_name}' not present in manifest "
                        f"(available: {sorted(manifest.domains.keys())})"
                    ),
                )
            )
            continue
        dom_spec = manifest.domains[dom_name]
        for fspec in dom_spec.all_files():
            full_key = f"{dom_name}.{fspec.key}"
            path = fspec.resolved_path
            if not path.is_file():
                issues.append(
                    FileVerificationIssue(
                        asset_key=full_key,
                        path=path,
                        reason="missing file",
                    )
                )
                continue
            actual_bytes = path.stat().st_size
            if actual_bytes != fspec.expected_bytes:
                issues.append(
                    FileVerificationIssue(
                        asset_key=full_key,
                        path=path,
                        reason=f"byte size mismatch (expected {fspec.expected_bytes}, got {actual_bytes})",
                    )
                )
                continue
            actual_sha = compute_file_sha256(path)
            if actual_sha != fspec.expected_sha256:
                issues.append(
                    FileVerificationIssue(
                        asset_key=full_key,
                        path=path,
                        reason=f"SHA-256 mismatch (expected {fspec.expected_sha256}, got {actual_sha})",
                    )
                )
                continue
            verified_hashes[full_key] = actual_sha

    return DatabaseVerificationReport(
        manifest=manifest,
        verified_files_sha256=verified_hashes,
        issues=tuple(issues),
    )


def load_and_verify_database(
    db_dir: Optional[Path] = None,
    db_manifest_path: Optional[Path] = None,
    domains: Optional[Tuple[str, ...]] = None,
) -> VerifiedDatabase:
    """Convenience helper to resolve, parse, and SHA-256 verify an external DB."""
    manifest = load_manifest(db_dir=db_dir, db_manifest_path=db_manifest_path)
    return verify_manifest(manifest, domains_to_verify=domains)
