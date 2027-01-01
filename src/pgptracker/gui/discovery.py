"""
Automatic dataset discovery for the PGPTracker Streamlit GUI.

Supports three zero-friction loading sources without altering Stage 2/3 paths:
1. Built-in lightweight public v1.6.0 example datasets bundled in ``example_data/``.
2. Local Stage 2 directories (single run dir or parent folder with multiple runs).
3. Stage 2 tar archives (``stage2_final.tar.gz``, ``.tgz``, ``.tar``) inspected
   directly in memory without requiring manual extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path, PurePosixPath
import tarfile
from typing import Dict, List, Optional, Tuple

import polars as pl

from pgptracker.gui import utils


_MAX_ARCHIVE_MEMBER_BYTES = 250 * 1024 * 1024  # 250 MiB safety cap per table
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar")

_BUILTIN_SPECS = (
    {
        "slug": "prjna435634_sorghum_drought",
        "label": "Sorghum Drought (PRJNA435634, n=51, 43 PGPTs, unstratified CLR)",
        "description": (
            "Public Sorghum bicolor rhizosphere drought panel (PRJNA435634, v1.6.0 "
            "organelle-filtered unstratified Lv3 PGPT CLR table)."
        ),
        "recommended_group_col": "Treatment",
    },
    {
        "slug": "emp_non_saline_soil",
        "label": "EMP Non-Saline Soil (n=66, 43 PGPTs, unstratified CLR)",
        "description": (
            "Earth Microbiome Project 66-sample non-saline soil benchmark (v1.6.0 "
            "organelle-filtered unstratified Lv3 PGPT CLR table)."
        ),
        "recommended_group_col": "env_feature",
    },
)


@dataclass(frozen=True)
class DiscoveredDataset:
    """Metadata descriptor for an auto-discovered Stage 2 dataset."""

    label: str
    source_kind: str  # "builtin" | "directory" | "archive"
    clr_ref: str
    metadata_ref: str
    table_kind: str  # "clr" | "raw_long"
    source_path: Optional[Path] = None
    description: str = ""
    recommended_group_col: Optional[str] = None


def is_supported_archive(path: Path | str) -> bool:
    """Return True when path looks like a supported tar archive."""
    name = str(path).lower()
    return any(name.endswith(sfx) for sfx in _ARCHIVE_SUFFIXES)


def _example_data_root() -> Path:
    return Path(__file__).resolve().parent / "example_data"


def list_builtin_examples() -> List[DiscoveredDataset]:
    """Return available bundled public v1.6.0 example datasets."""
    root = _example_data_root()
    examples: List[DiscoveredDataset] = []
    for spec in _BUILTIN_SPECS:
        ds_dir = root / spec["slug"]
        clr_path = ds_dir / "clr_wide_N_D_data.tsv"
        meta_path = ds_dir / "sample_data.tsv"
        if clr_path.is_file() and meta_path.is_file():
            examples.append(
                DiscoveredDataset(
                    label=spec["label"],
                    source_kind="builtin",
                    clr_ref=str(clr_path),
                    metadata_ref=str(meta_path),
                    table_kind="clr",
                    source_path=ds_dir,
                    description=spec["description"],
                    recommended_group_col=spec["recommended_group_col"],
                )
            )
    return examples


def _dataset_sort_key(run_name: str, table_kind: str) -> Tuple[int, int, str]:
    """Sort unstratified CLR runs first, followed by other CLR runs, then raw_long."""
    lower = run_name.lower()
    is_unstrat = 0 if ("unstrat" in lower or run_name in (".", "")) else 1
    kind_rank = 0 if table_kind == "clr" else 1
    return (kind_rank, is_unstrat, lower)


def _find_clr_in_dir(run_dir: Path) -> Optional[Path]:
    """Find CLR table in a single Stage 2 run directory (or flat GUI-ready folder)."""
    candidates = (
        run_dir / "normalization" / "clr_wide_N_D_data.tsv",
        run_dir / "clr_wide_N_D.tsv",
        run_dir / "clr_wide_N_D_data.tsv",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    norm_dir = run_dir / "normalization"
    if norm_dir.is_dir():
        matches = sorted(p for p in norm_dir.glob("clr_wide_N_D_*.tsv") if p.is_file())
        if matches:
            return matches[0]
    return None


def _find_metadata_in_dir(run_dir: Path) -> Optional[Path]:
    """Find sample metadata TSV in a single Stage 2 run directory (or flat folder)."""
    candidates = (
        run_dir / "exports" / "r_phyloseq" / "sample_data.tsv",
        run_dir / "sample_data.tsv",
        run_dir / "metadata.tsv",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _find_raw_long_in_dir(run_dir: Path) -> Optional[Path]:
    """Find optional raw_long_data.tsv in a Stage 2 run directory."""
    candidates = (
        run_dir / "normalization" / "raw_long_data.tsv",
        run_dir / "raw_long_data.tsv",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _iter_candidate_dirs(root_dir: Path, max_depth: int) -> List[Path]:
    """Breadth-first traversal of directories up to max_depth, skipping hidden folders."""
    dirs: List[Path] = []
    queue: List[Tuple[Path, int]] = [(root_dir, 0)]
    while queue:
        current, depth = queue.pop(0)
        dirs.append(current)
        if depth >= max_depth:
            continue
        try:
            children = sorted(
                p for p in current.iterdir()
                if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
            )
        except OSError:
            continue
        for child in children:
            # Do not descend into Stage 2 internal leaf folders as separate runs
            if child.name in ("normalization", "exports", "diversity", "statistics", "machine_learning"):
                continue
            queue.append((child, depth + 1))
    return dirs


def discover_directory_datasets(root_dir: Path, max_depth: int = 3) -> List[DiscoveredDataset]:
    """
    Discover all Stage 2 datasets inside ``root_dir`` (single run or parent folder).

    Preserves all existing Stage 2/3 folder paths while allowing users to point
    to either ``results_s2/unstratified`` or the parent ``results_s2/`` folder.
    """
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return []

    found: List[Tuple[Tuple[int, int, str], DiscoveredDataset]] = []
    seen_pairs: set[Tuple[str, str]] = set()

    for cand_dir in _iter_candidate_dirs(root_dir, max_depth=max_depth):
        meta_path = _find_metadata_in_dir(cand_dir)
        if meta_path is None:
            continue

        rel = cand_dir.relative_to(root_dir).as_posix()
        display_prefix = root_dir.name if rel == "." else rel

        clr_path = _find_clr_in_dir(cand_dir)
        if clr_path is not None:
            pair_key = (str(clr_path.resolve()), str(meta_path.resolve()))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                ds = DiscoveredDataset(
                    label=f"{display_prefix} (CLR, wide)",
                    source_kind="directory",
                    clr_ref=str(clr_path),
                    metadata_ref=str(meta_path),
                    table_kind="clr",
                    source_path=cand_dir,
                )
                found.append((_dataset_sort_key(rel, "clr"), ds))

        raw_long_path = _find_raw_long_in_dir(cand_dir)
        if raw_long_path is not None:
            pair_key = (str(raw_long_path.resolve()), str(meta_path.resolve()))
            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                ds = DiscoveredDataset(
                    label=f"{display_prefix} (Raw counts, long)",
                    source_kind="directory",
                    clr_ref=str(raw_long_path),
                    metadata_ref=str(meta_path),
                    table_kind="raw_long",
                    source_path=cand_dir,
                )
                found.append((_dataset_sort_key(rel, "raw_long"), ds))

    found.sort(key=lambda item: item[0])
    return [ds for _key, ds in found]


def _is_safe_tar_member(member: tarfile.TarInfo) -> bool:
    """Reject non-regular files, symlinks, hardlinks, absolute paths, and '..' traversal."""
    if not member.isfile():
        return False
    raw_name = member.name
    if not raw_name or raw_name.startswith("/") or "\\" in raw_name:
        return False
    parts = PurePosixPath(raw_name).parts
    if any(part == ".." for part in parts):
        return False
    return True


def _normalize_member_path(name: str) -> str:
    """Normalize leading './' segments in tar member names."""
    parts = [p for p in PurePosixPath(name).parts if p not in ("", ".")]
    return "/".join(parts)


def _open_tar_readonly(archive_source: Path | bytes) -> tarfile.TarFile:
    if isinstance(archive_source, (bytes, bytearray)):
        return tarfile.open(fileobj=io.BytesIO(archive_source), mode="r:*")
    return tarfile.open(name=Path(archive_source), mode="r:*")


def discover_archive_datasets(
    archive_source: Path | bytes,
    source_path: Optional[Path] = None,
) -> List[DiscoveredDataset]:
    """
    Inspect a Stage 2 ``.tar.gz`` / ``.tgz`` / ``.tar`` archive and list all loadable runs.

    Matches ``normalization/clr_wide_N_D_data.tsv`` (and ``raw_long_data.tsv``) with
    ``exports/r_phyloseq/sample_data.tsv`` (or ``sample_data.tsv`` / ``metadata.tsv``)
    inside each Stage 2 run folder without extracting anything to disk.
    """
    run_files: Dict[str, Dict[str, str]] = {}

    with _open_tar_readonly(archive_source) as tf:
        for member in tf.getmembers():
            if not _is_safe_tar_member(member):
                continue
            norm = _normalize_member_path(member.name)
            if not norm.lower().endswith(".tsv"):
                continue

            p = PurePosixPath(norm)
            parts = p.parts
            fname = p.name

            # Match standard Stage 2 relative layout or flat archive layout
            if len(parts) >= 2 and parts[-2] == "normalization":
                run_dir = "/".join(parts[:-2]) or "."
                bucket = run_files.setdefault(run_dir, {})
                if fname == "clr_wide_N_D_data.tsv":
                    bucket["clr_primary"] = member.name
                elif fname.startswith("clr_wide_N_D_") and "clr_glob" not in bucket:
                    bucket["clr_glob"] = member.name
                elif fname == "raw_long_data.tsv":
                    bucket["raw_long"] = member.name
            elif len(parts) >= 3 and parts[-3] == "exports" and parts[-2] == "r_phyloseq" and fname == "sample_data.tsv":
                run_dir = "/".join(parts[:-3]) or "."
                bucket = run_files.setdefault(run_dir, {})
                bucket["meta_primary"] = member.name
            elif fname in ("clr_wide_N_D.tsv", "clr_wide_N_D_data.tsv"):
                run_dir = "/".join(parts[:-1]) or "."
                bucket = run_files.setdefault(run_dir, {})
                bucket.setdefault("clr_root", member.name)
            elif fname == "raw_long_data.tsv":
                run_dir = "/".join(parts[:-1]) or "."
                bucket = run_files.setdefault(run_dir, {})
                bucket.setdefault("raw_long", member.name)
            elif fname == "sample_data.tsv":
                run_dir = "/".join(parts[:-1]) or "."
                bucket = run_files.setdefault(run_dir, {})
                bucket.setdefault("meta_flat", member.name)
            elif fname == "metadata.tsv":
                run_dir = "/".join(parts[:-1]) or "."
                bucket = run_files.setdefault(run_dir, {})
                bucket.setdefault("meta_fallback", member.name)

    resolved_source = source_path if source_path is not None else (
        Path(archive_source) if isinstance(archive_source, (str, Path)) else None
    )

    found: List[Tuple[Tuple[int, int, str], DiscoveredDataset]] = []
    for run_dir, bucket in run_files.items():
        meta_ref = bucket.get("meta_primary") or bucket.get("meta_flat") or bucket.get("meta_fallback")
        if not meta_ref:
            continue

        display_prefix = (
            resolved_source.name if (run_dir == "." and resolved_source is not None) else run_dir
        )

        clr_ref = bucket.get("clr_primary") or bucket.get("clr_root") or bucket.get("clr_glob")
        if clr_ref:
            ds = DiscoveredDataset(
                label=f"{display_prefix} (CLR, wide)",
                source_kind="archive",
                clr_ref=clr_ref,
                metadata_ref=meta_ref,
                table_kind="clr",
                source_path=resolved_source,
            )
            found.append((_dataset_sort_key(run_dir, "clr"), ds))

        raw_long_ref = bucket.get("raw_long")
        if raw_long_ref:
            ds = DiscoveredDataset(
                label=f"{display_prefix} (Raw counts, long)",
                source_kind="archive",
                clr_ref=raw_long_ref,
                metadata_ref=meta_ref,
                table_kind="raw_long",
                source_path=resolved_source,
            )
            found.append((_dataset_sort_key(run_dir, "raw_long"), ds))

    found.sort(key=lambda item: item[0])
    return [ds for _key, ds in found]


def _read_tar_member_bytes(archive_source: Path | bytes, member_name: str) -> bytes:
    with _open_tar_readonly(archive_source) as tf:
        member = tf.getmember(member_name)
        if not _is_safe_tar_member(member):
            raise ValueError(f"Unsafe archive member rejected: {member_name}")
        if member.size > _MAX_ARCHIVE_MEMBER_BYTES:
            raise ValueError(
                f"Archive member '{member_name}' exceeds safety limit "
                f"({_MAX_ARCHIVE_MEMBER_BYTES // (1024 * 1024)} MiB)."
            )
        handle = tf.extractfile(member)
        if handle is None:
            raise ValueError(f"Unable to read archive member: {member_name}")
        return handle.read()


def load_discovered_dataset(
    dataset: DiscoveredDataset,
    archive_bytes: Optional[bytes] = None,
) -> Tuple[pl.DataFrame, pl.DataFrame, str, str]:
    """
    Load feature and metadata Polars DataFrames for a ``DiscoveredDataset``.

    Returns:
        ``(df_clr, df_metadata, clr_filename, metadata_filename)``
    """
    if dataset.source_kind in ("builtin", "directory"):
        clr_path = Path(dataset.clr_ref)
        meta_path = Path(dataset.metadata_ref)
        df_clr = utils.load_tsv_file(clr_path)
        df_meta = utils.load_tsv_file(meta_path)
        return df_clr, df_meta, clr_path.name, meta_path.name

    if dataset.source_kind == "archive":
        source: Path | bytes
        if archive_bytes is not None:
            source = archive_bytes
        elif dataset.source_path is not None:
            source = dataset.source_path
        else:
            raise ValueError("Archive dataset requires either archive_bytes or source_path.")

        clr_bytes = _read_tar_member_bytes(source, dataset.clr_ref)
        meta_bytes = _read_tar_member_bytes(source, dataset.metadata_ref)
        clr_name = PurePosixPath(dataset.clr_ref).name
        meta_name = PurePosixPath(dataset.metadata_ref).name
        df_clr = utils.load_tsv_bytes(clr_bytes, filename=clr_name)
        df_meta = utils.load_tsv_bytes(meta_bytes, filename=meta_name)
        return df_clr, df_meta, clr_name, meta_name

    raise ValueError(f"Unsupported dataset source_kind: {dataset.source_kind!r}")


def detect_local_stage2_candidates(cwd: Optional[Path] = None) -> List[Path]:
    """Return existing common Stage 2 directories under ``cwd`` containing loadable runs."""
    base = Path(cwd) if cwd is not None else Path.cwd()
    candidates: List[Path] = []
    for name in ("results_s2", "results_stage2", "stage2", "results"):
        p = base / name
        if p.is_dir() and discover_directory_datasets(p, max_depth=2):
            candidates.append(p)
    return candidates
