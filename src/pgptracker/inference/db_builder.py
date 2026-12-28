"""
Reproducible external 16S reference database builder and verifier.

Stages external bacterial and archaeal reference assets strictly outside the
PGPTracker repository and Python package (from a user-provided local extraction
via ``--from-dir`` or from verified public upstream HTTPS URLs via
``--download-manifest``), inspects alignment width and HMM match states,
computes SHA-256 digests and byte sizes, writes ``db_manifest.json``, and
immediately verifies the resulting database.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import http.client
import json
import logging
from pathlib import Path
import re
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

from pgptracker.inference.manifest import (
    DatabaseVerificationReport,
    MANIFEST_FILENAME,
    ManifestError,
    ManifestVerificationError,
    REQUIRED_DOMAIN_FILE_KEYS,
    VerifiedDatabase,
    compute_file_sha256,
    load_and_verify_database,
    load_manifest,
    verify_database_report,
)
from pgptracker.utils.profiling_tools.profiler import profile_memory

logger = logging.getLogger(__name__)

UPSTREAM_RELEASE_TAG = "v2.6.2"
UPSTREAM_DATABASE_VERSION = "2024-12-04"
UPSTREAM_RAW_BASE_URL = (
    f"https://raw.githubusercontent.com/picrust/picrust2/{UPSTREAM_RELEASE_TAG}/"
    "picrust2/default_files"
)

DEFAULT_LICENSE_NOTICE = (
    "Reference database assets are maintained strictly outside the PGPTracker "
    "repository and Python package. Users must obtain or provide reference "
    "databases independently and comply with all original upstream licenses and "
    "terms of use for PICRUSt2-SC reference files (GPL-3.0), underlying "
    "reference genome assemblies, EggNOG annotations, and KEGG/MetaCyc "
    "functional ontologies."
)

SUPPORTED_DOMAINS = ("bacteria", "archaea")


@dataclass(frozen=True)
class UpstreamAssetSpec:
    """Verified public upstream asset coordinate for runtime download."""

    domain: str
    key: str
    upstream_rel_path: str
    staged_rel_path: str
    expected_bytes: int
    expected_sha256: str

    @property
    def url(self) -> str:
        return f"{UPSTREAM_RAW_BASE_URL}/{self.upstream_rel_path}"


# Verified against PICRUSt2-SC v2.6.2 (2024-12-04) public GitHub release assets
UPSTREAM_ASSET_CATALOG: Dict[str, Tuple[UpstreamAssetSpec, ...]] = {
    "bacteria": (
        UpstreamAssetSpec(
            domain="bacteria",
            key="ref_msa",
            upstream_rel_path="bacteria/bac_ref/bac_ref.fna",
            staged_rel_path="bacteria/bac_ref/bac_ref.fna",
            expected_bytes=43579896,
            expected_sha256="875c4efb958608f97389c0e9d5ec85bc18e541f106a4165f5a595e6b68dadf61",
        ),
        UpstreamAssetSpec(
            domain="bacteria",
            key="ref_tree",
            upstream_rel_path="bacteria/bac_ref/bac_ref.tre",
            staged_rel_path="bacteria/bac_ref/bac_ref.tre",
            expected_bytes=1054344,
            expected_sha256="90a46116c9947d62c26fd17a3ca37c804ae3a2e899aaa7a0dbb0e1e2829cad81",
        ),
        UpstreamAssetSpec(
            domain="bacteria",
            key="ref_hmm",
            upstream_rel_path="bacteria/bac_ref/bac_ref.hmm",
            staged_rel_path="bacteria/bac_ref/bac_ref.hmm",
            expected_bytes=271262,
            expected_sha256="ee69fe51344a83c134a9fabaa646818aea24038c10169e9b78e7eaccca2ed99e",
        ),
        UpstreamAssetSpec(
            domain="bacteria",
            key="ref_model",
            upstream_rel_path="bacteria/bac_ref/bac_ref.model",
            staged_rel_path="bacteria/bac_ref/bac_ref.model",
            expected_bytes=130,
            expected_sha256="30df1592757dce109a023749c430a5b396a0d6777e6136dd123a5696eb3fe6e9",
        ),
        UpstreamAssetSpec(
            domain="bacteria",
            key="marker_traits",
            upstream_rel_path="bacteria/16S.txt.gz",
            staged_rel_path="bacteria/traits/16S.txt.gz",
            expected_bytes=119690,
            expected_sha256="61347081b42846d2cd5a298a4464d78e215055a3bdce7e4c93dde52fa3e234d9",
        ),
        UpstreamAssetSpec(
            domain="bacteria",
            key="ko_traits",
            upstream_rel_path="bacteria/ko.txt.gz",
            staged_rel_path="bacteria/traits/ko.txt.gz",
            expected_bytes=52274539,
            expected_sha256="d2d8ce141030afd2d5b1c1276609ee01849165f51cd49460598ee65ff04c0042",
        ),
    ),
    "archaea": (
        UpstreamAssetSpec(
            domain="archaea",
            key="ref_msa",
            upstream_rel_path="archaea/arc_ref/arc_ref.fna",
            staged_rel_path="archaea/arc_ref/arc_ref.fna",
            expected_bytes=1554102,
            expected_sha256="8bed5e8100698f56ecad91f9248cfb3dcac3b8bacd79127020416d2ae7d28344",
        ),
        UpstreamAssetSpec(
            domain="archaea",
            key="ref_tree",
            upstream_rel_path="archaea/arc_ref/arc_ref.tre",
            staged_rel_path="archaea/arc_ref/arc_ref.tre",
            expected_bytes=38700,
            expected_sha256="103131c60837b95ffca8ac6fd0d98d43a647fa2ebb66d54e7186c68e7dcf79c7",
        ),
        UpstreamAssetSpec(
            domain="archaea",
            key="ref_hmm",
            upstream_rel_path="archaea/arc_ref/arc_ref.hmm",
            staged_rel_path="archaea/arc_ref/arc_ref.hmm",
            expected_bytes=261525,
            expected_sha256="9cb3bf86ef6466cec313004f65d86f08b4ccd4ddaf9b27edc6c1b06616f92ae2",
        ),
        UpstreamAssetSpec(
            domain="archaea",
            key="ref_model",
            upstream_rel_path="archaea/arc_ref/arc_ref.model",
            staged_rel_path="archaea/arc_ref/arc_ref.model",
            expected_bytes=130,
            expected_sha256="30f458f6be9be9dfc8114f7456ffa930ec6b5b6f24f8f85d90f2da2290998abc",
        ),
        UpstreamAssetSpec(
            domain="archaea",
            key="marker_traits",
            upstream_rel_path="archaea/16S.txt.gz",
            staged_rel_path="archaea/traits/16S.txt.gz",
            expected_bytes=4563,
            expected_sha256="5c341331b9c3cbb4c204db5e04b3ca637b59ecdcb2e94879a30fe348e35cf9a4",
        ),
        UpstreamAssetSpec(
            domain="archaea",
            key="ko_traits",
            upstream_rel_path="archaea/ko.txt.gz",
            staged_rel_path="archaea/traits/ko.txt.gz",
            expected_bytes=1102655,
            expected_sha256="478852cc32aa8159e0153d878bb830b229eaed39a9f172dc381ce316f36cc1e4",
        ),
    ),
}

_LOCAL_CANDIDATES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "bacteria": {
        "ref_msa": ("bacteria/bac_ref/bac_ref.fna", "bac_ref/bac_ref.fna", "bacteria/bac_ref.fna", "bac_ref.fna"),
        "ref_tree": ("bacteria/bac_ref/bac_ref.tre", "bac_ref/bac_ref.tre", "bacteria/bac_ref.tre", "bac_ref.tre"),
        "ref_hmm": ("bacteria/bac_ref/bac_ref.hmm", "bac_ref/bac_ref.hmm", "bacteria/bac_ref.hmm", "bac_ref.hmm"),
        "ref_model": ("bacteria/bac_ref/bac_ref.model", "bac_ref/bac_ref.model", "bacteria/bac_ref.model", "bac_ref.model"),
        "marker_traits": ("bacteria/16S.txt.gz", "bacteria/traits/16S.txt.gz", "traits/16S.txt.gz", "16S.txt.gz"),
        "ko_traits": ("bacteria/ko.txt.gz", "bacteria/traits/ko.txt.gz", "traits/ko.txt.gz", "ko.txt.gz"),
    },
    "archaea": {
        "ref_msa": ("archaea/arc_ref/arc_ref.fna", "arc_ref/arc_ref.fna", "archaea/arc_ref.fna", "arc_ref.fna"),
        "ref_tree": ("archaea/arc_ref/arc_ref.tre", "arc_ref/arc_ref.tre", "archaea/arc_ref.tre", "arc_ref.tre"),
        "ref_hmm": ("archaea/arc_ref/arc_ref.hmm", "arc_ref/arc_ref.hmm", "archaea/arc_ref.hmm", "arc_ref.hmm"),
        "ref_model": ("archaea/arc_ref/arc_ref.model", "arc_ref/arc_ref.model", "archaea/arc_ref.model", "arc_ref.model"),
        "marker_traits": ("archaea/16S.txt.gz", "archaea/traits/16S.txt.gz", "traits/arc_16S.txt.gz"),
        "ko_traits": ("archaea/ko.txt.gz", "archaea/traits/ko.txt.gz", "traits/arc_ko.txt.gz"),
    },
}

_STAGED_REL_PATHS: Dict[str, Dict[str, str]] = {
    dom: {spec.key: spec.staged_rel_path for spec in specs}
    for dom, specs in UPSTREAM_ASSET_CATALOG.items()
}


def inspect_msa_alignment_columns(msa_path: Path) -> Tuple[int, int]:
    """
    Stream a reference FASTA MSA (plain or ``.gz``) to determine its fixed
    alignment column width and sequence count.
    """
    msa_path = Path(msa_path)
    if not msa_path.is_file():
        raise FileNotFoundError(f"Reference MSA not found: {msa_path}")

    opener = gzip.open if msa_path.suffix.lower() == ".gz" else open
    expected_len: Optional[int] = None
    n_seqs = 0
    cur_id: Optional[str] = None
    cur_len = 0

    def _finish(sid: str, slen: int) -> None:
        nonlocal expected_len, n_seqs
        if slen <= 0:
            raise ValueError(f"Empty sequence '{sid}' in reference MSA {msa_path}")
        if expected_len is None:
            expected_len = slen
        elif slen != expected_len:
            raise ValueError(
                f"Inconsistent sequence length in {msa_path}: sequence '{sid}' has "
                f"{slen} columns, expected {expected_len}."
            )
        n_seqs += 1

    with opener(msa_path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    _finish(cur_id, cur_len)
                cur_id = line[1:].strip().split()[0]
                cur_len = 0
            else:
                cur_len += len(line)
        if cur_id is not None:
            _finish(cur_id, cur_len)

    if expected_len is None or n_seqs == 0:
        raise ValueError(f"No sequences found in reference MSA {msa_path}")
    return expected_len, n_seqs


def inspect_hmm_match_states(hmm_path: Path) -> Optional[int]:
    """
    Read HMMER3 profile header fields (``LENG`` or ``NSTAT``) to extract the
    number of HMM match states. Returns ``None`` if neither header line is present.
    """
    hmm_path = Path(hmm_path)
    if not hmm_path.is_file():
        raise FileNotFoundError(f"Reference HMM not found: {hmm_path}")

    with open(hmm_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("HMM ") or stripped == "HMM":
                break
            parts = stripped.split()
            if len(parts) >= 2 and parts[0] in ("LENG", "NSTAT"):
                val = int(parts[1])
                if val <= 0:
                    raise ValueError(
                        f"Invalid {parts[0]}={val} in HMM header of {hmm_path}"
                    )
                return val
    return None


def _check_model_alignment_columns(model_path: Path, expected_columns: int) -> None:
    """Validate optional RAxML/EPA-ng partition width ``= 1-<N>`` against MSA width."""
    text = Path(model_path).read_text(encoding="utf-8", errors="replace").strip()
    m = re.search(r"=\s*1\s*-\s*(\d+)\b", text)
    if m:
        model_cols = int(m.group(1))
        if model_cols != expected_columns:
            raise ValueError(
                f"Model partition width ({model_cols}) in {model_path} does not match "
                f"reference MSA alignment_columns ({expected_columns})."
            )


def _discover_local_domain_files(
    from_dir: Path,
    domain: str,
) -> Optional[Dict[str, Path]]:
    """Locate all 6 required reference files for ``domain`` inside ``from_dir``."""
    candidates_map = _LOCAL_CANDIDATES.get(domain)
    if candidates_map is None:
        raise ValueError(f"Unsupported domain '{domain}' (supported: {SUPPORTED_DOMAINS})")

    found: Dict[str, Path] = {}
    for key in REQUIRED_DOMAIN_FILE_KEYS:
        for rel in candidates_map[key]:
            p = from_dir / rel
            if p.is_file():
                found[key] = p
                break

    if not found:
        return None
    missing = [k for k in REQUIRED_DOMAIN_FILE_KEYS if k not in found]
    if missing:
        raise FileNotFoundError(
            f"Incomplete '{domain}' reference files in {from_dir}; missing: {', '.join(missing)}"
        )
    return found


def _copy_file_atomic(src: Path, dst: Path) -> None:
    """Copy a file read-only from ``src`` to ``dst`` atomically."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    try:
        shutil.copy2(src, tmp_dst)
        tmp_dst.replace(dst)
    finally:
        tmp_dst.unlink(missing_ok=True)


def _download_file_verified(
    spec: UpstreamAssetSpec,
    dst: Path,
    *,
    timeout: int = 120,
    verify_upstream_sha256: bool = True,
    max_attempts: int = 3,
    backoff_seconds: float = 1.0,
) -> None:
    """
    Stream-download an upstream asset over HTTPS with bounded retry/backoff
    on transient network errors, and verify bytes + SHA-256.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Reuse already staged file if byte size and SHA-256 match
    if dst.is_file() and dst.stat().st_size == spec.expected_bytes:
        if not verify_upstream_sha256 or compute_file_sha256(dst) == spec.expected_sha256:
            logger.info("Reusing verified existing asset: %s", dst)
            return

    attempts = max(1, int(max_attempts))
    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    last_exc: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "PGPTracker-DB-Builder/1.6"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise RuntimeError(f"HTTP {status} while downloading {spec.url}")
                with open(tmp_dst, "wb") as out_fh:
                    shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
            actual_bytes = tmp_dst.stat().st_size
            if verify_upstream_sha256 and actual_bytes != spec.expected_bytes:
                tmp_dst.unlink(missing_ok=True)
                raise ManifestVerificationError(
                    f"Downloaded byte size mismatch for {spec.domain}.{spec.key} "
                    f"({spec.url}): expected {spec.expected_bytes}, got {actual_bytes}"
                )
            actual_sha = compute_file_sha256(tmp_dst)
            if verify_upstream_sha256 and actual_sha != spec.expected_sha256:
                tmp_dst.unlink(missing_ok=True)
                raise ManifestVerificationError(
                    f"Downloaded SHA-256 mismatch for {spec.domain}.{spec.key} "
                    f"({spec.url}): expected {spec.expected_sha256}, got {actual_sha}"
                )
            tmp_dst.replace(dst)
            return
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead) as exc:
            tmp_dst.unlink(missing_ok=True)
            last_exc = exc
            if attempt < attempts:
                delay = backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Transient download error for %s (attempt %d/%d): %s; retrying in %.1fs.",
                    spec.url,
                    attempt,
                    attempts,
                    exc,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
        finally:
            tmp_dst.unlink(missing_ok=True)

    raise RuntimeError(
        f"Failed to download {spec.url} after {attempts} attempts: {last_exc}"
    ) from last_exc


@profile_memory
def build_external_database(
    *,
    out_dir: Path,
    from_dir: Optional[Path] = None,
    download_upstream: bool = False,
    domains: Optional[Sequence[str]] = None,
    database_id: Optional[str] = None,
    database_version: str = UPSTREAM_DATABASE_VERSION,
    license_notice: str = DEFAULT_LICENSE_NOTICE,
    force: bool = False,
    verify_upstream_sha256: bool = True,
) -> VerifiedDatabase:
    """
    Build an external PGPTracker reference database directory and verified
    ``db_manifest.json`` from either a local extraction (``from_dir``) or
    verified public upstream HTTPS release URLs (``download_upstream=True``).
    """
    if (from_dir is None) == (not download_upstream):
        raise ValueError(
            "Specify exactly one source: either --from-dir <local_path> or --download-manifest."
        )

    out_dir = Path(out_dir).expanduser().resolve()
    manifest_path = out_dir / MANIFEST_FILENAME
    if manifest_path.exists() and not force:
        raise FileExistsError(
            f"Database manifest already exists at {manifest_path}. "
            "Pass --force to rebuild in place."
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    if domains is not None:
        selected_domains = tuple(domains)
        unknown = [d for d in selected_domains if d not in SUPPORTED_DOMAINS]
        if unknown:
            raise ValueError(
                f"Unsupported domain(s): {', '.join(unknown)} (supported: {SUPPORTED_DOMAINS})"
            )
    elif download_upstream:
        selected_domains = SUPPORTED_DOMAINS
    else:
        assert from_dir is not None
        src_root = Path(from_dir).expanduser().resolve()
        if not src_root.is_dir():
            raise FileNotFoundError(f"Source directory not found: {src_root}")
        detected: List[str] = []
        for dom in SUPPORTED_DOMAINS:
            if _discover_local_domain_files(src_root, dom) is not None:
                detected.append(dom)
        if not detected:
            raise FileNotFoundError(
                f"No supported bacterial or archaeal reference files found under {src_root}."
            )
        selected_domains = tuple(detected)

    staged_files: Dict[str, Dict[str, Path]] = {}

    if from_dir is not None:
        src_root = Path(from_dir).expanduser().resolve()
        if not src_root.is_dir():
            raise FileNotFoundError(f"Source directory not found: {src_root}")
        for dom in selected_domains:
            found = _discover_local_domain_files(src_root, dom)
            if found is None:
                raise FileNotFoundError(
                    f"Requested domain '{dom}' reference files not found under {src_root}."
                )
            staged_files[dom] = {}
            for key in REQUIRED_DOMAIN_FILE_KEYS:
                rel = _STAGED_REL_PATHS[dom][key]
                dst = out_dir / rel
                _copy_file_atomic(found[key], dst)
                staged_files[dom][key] = dst
        source_desc = (
            "External 16S reference phylogeny, profile HMM, GTR+FU+G4m model, and "
            "genome trait tables (16S rRNA copy numbers and KEGG Orthologs; "
            f"staged from user-provided local directory for domains: {', '.join(selected_domains)})"
        )
    else:
        for dom in selected_domains:
            staged_files[dom] = {}
            for spec in UPSTREAM_ASSET_CATALOG[dom]:
                dst = out_dir / spec.staged_rel_path
                _download_file_verified(
                    spec,
                    dst,
                    verify_upstream_sha256=verify_upstream_sha256,
                )
                staged_files[dom][spec.key] = dst
        source_desc = (
            "External 16S reference phylogeny, profile HMM, GTR+FU+G4m model, and "
            "genome trait tables downloaded from public PICRUSt2-SC "
            f"{UPSTREAM_RELEASE_TAG} upstream URLs ({UPSTREAM_RAW_BASE_URL}) "
            f"for domains: {', '.join(selected_domains)}"
        )

    domains_manifest: Dict[str, dict] = {}
    for dom in selected_domains:
        dom_paths = staged_files[dom]
        align_cols, _ = inspect_msa_alignment_columns(dom_paths["ref_msa"])
        hmm_states = inspect_hmm_match_states(dom_paths["ref_hmm"])
        _check_model_alignment_columns(dom_paths["ref_model"], align_cols)

        dom_entry: dict = {
            "alignment_columns": align_cols,
        }
        if hmm_states is not None:
            dom_entry["hmm_match_states"] = hmm_states

        for key in REQUIRED_DOMAIN_FILE_KEYS:
            fpath = dom_paths[key]
            rel_path = fpath.relative_to(out_dir).as_posix()
            dom_entry[key] = {
                "path": rel_path,
                "sha256": compute_file_sha256(fpath),
                "bytes": fpath.stat().st_size,
            }
        domains_manifest[dom] = dom_entry

    if set(selected_domains) == {"bacteria", "archaea"}:
        domain_mode = "dual_bac_arc"
        default_db_id = "bac_arc_16s_ko_ext_v1"
    elif selected_domains == ("bacteria",):
        domain_mode = "single_bacteria"
        default_db_id = "bac_16s_ko_ext_v1"
    else:
        domain_mode = f"single_{selected_domains[0]}"
        default_db_id = f"{selected_domains[0]}_16s_ko_ext_v1"

    primary_dom = "bacteria" if "bacteria" in domains_manifest else selected_domains[0]
    manifest_payload = {
        "schema_version": "1.0",
        "database_id": database_id or default_db_id,
        "database_version": database_version,
        "domain_mode": domain_mode,
        "source_description": source_desc,
        "license_notice": license_notice,
        "alignment_columns": domains_manifest[primary_dom]["alignment_columns"],
        "hmm_match_states": domains_manifest[primary_dom].get("hmm_match_states"),
        "domains": domains_manifest,
    }

    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(
        json.dumps(manifest_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_manifest.replace(manifest_path)

    # Immediately validate the written manifest and every staged asset
    return load_and_verify_database(db_dir=out_dir)


@profile_memory
def verify_external_database(db_dir: Path) -> DatabaseVerificationReport:
    """Load ``db_manifest.json`` under ``db_dir`` and check all assets."""
    manifest = load_manifest(db_dir=Path(db_dir))
    return verify_database_report(manifest)
