"""
Pure-Python QIIME 2 archive (.qza) reader for PGPTracker.

Reads QIIME 2 metadata and streams archive members without importing ``qiime2``
or spawning ``qiime tools export``. Every zip member path is checked against
path traversal (Zip Slip) before extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import shutil
from typing import List, Optional, Tuple
import zipfile

import yaml


class QzaError(RuntimeError):
    """Raised when a .qza archive is invalid, unsafe, or missing expected content."""


@dataclass(frozen=True)
class QzaMetadata:
    """Parsed metadata header from ``<uuid>/metadata.yaml`` inside a ``.qza`` archive."""

    uuid: str
    semantic_type: str
    format_name: Optional[str]


def _validate_zip_member_name(name: str) -> PurePosixPath:
    """
    Validate a zip archive member path against Zip Slip attacks.

    Rejects absolute paths, Windows drive letters, null bytes, backslashes,
    and ``..`` traversal components.
    """
    if "\x00" in name:
        raise QzaError(f"Unsafe zip member name containing null byte: {name!r}")
    if "\\" in name:
        raise QzaError(f"Unsafe zip member name containing backslash: {name!r}")
    if name.startswith("/"):
        raise QzaError(f"Unsafe absolute zip member path: {name!r}")
    pure = PurePosixPath(name)
    if pure.is_absolute():
        raise QzaError(f"Unsafe absolute zip member path: {name!r}")
    parts = pure.parts
    if any(part == ".." for part in parts):
        raise QzaError(f"Unsafe zip member path traversal detected: {name!r}")
    if len(parts) > 0 and ":" in parts[0]:
        raise QzaError(f"Unsafe drive-qualified zip member path: {name!r}")
    return pure


def _safe_resolve_under(base_dir: Path, rel_parts: Tuple[str, ...]) -> Path:
    """Join ``rel_parts`` onto ``base_dir`` and ensure the resolved path stays inside."""
    base_resolved = base_dir.resolve()
    target = base_resolved.joinpath(*rel_parts).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise QzaError(
            f"Zip member escapes destination directory '{base_resolved}': {'/'.join(rel_parts)}"
        ) from exc
    return target


def _open_and_validate_zip(qza_path: Path) -> Tuple[zipfile.ZipFile, str, List[zipfile.ZipInfo]]:
    """Open a ``.qza`` archive, validate all member names, and locate the root UUID."""
    qza_path = Path(qza_path)
    if not qza_path.is_file():
        raise FileNotFoundError(f"QZA archive not found: {qza_path}")
    if not zipfile.is_zipfile(qza_path):
        raise QzaError(f"File is not a valid QIIME 2 .qza zip archive: {qza_path}")

    zf = zipfile.ZipFile(qza_path, mode="r")
    try:
        infos = zf.infolist()
        if not infos:
            raise QzaError(f"Empty .qza archive: {qza_path}")

        root_uuids = set()
        for info in infos:
            pure = _validate_zip_member_name(info.filename)
            if pure.parts:
                root_uuids.add(pure.parts[0])

        if len(root_uuids) != 1:
            raise QzaError(
                f"Expected exactly 1 root UUID directory in '{qza_path}', "
                f"found {len(root_uuids)}: {sorted(root_uuids)}"
            )
        uuid = next(iter(root_uuids))
        return zf, uuid, infos
    except Exception:
        zf.close()
        raise


def _parse_metadata(zf: zipfile.ZipFile, uuid: str, qza_path: Path) -> QzaMetadata:
    """Parse ``<uuid>/metadata.yaml`` using ``yaml.safe_load``."""
    meta_name = f"{uuid}/metadata.yaml"
    try:
        raw_bytes = zf.read(meta_name)
    except KeyError as exc:
        raise QzaError(
            f"Missing '{meta_name}' in QIIME 2 archive '{qza_path}'."
        ) from exc

    try:
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise QzaError(
            f"Failed to parse '{meta_name}' in '{qza_path}': {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise QzaError(
            f"Malformed metadata in '{qza_path}': expected mapping in '{meta_name}'."
        )

    semantic_type = str(data.get("type", "") or "").strip()
    fmt_raw = data.get("format")
    format_name = str(fmt_raw).strip() if fmt_raw is not None and str(fmt_raw).strip() else None
    meta_uuid = str(data.get("uuid", uuid) or uuid).strip() or uuid

    return QzaMetadata(
        uuid=meta_uuid,
        semantic_type=semantic_type,
        format_name=format_name,
    )


def _check_type_prefix(
    meta: QzaMetadata,
    qza_path: Path,
    expected_type_prefix: Optional[str],
) -> None:
    if expected_type_prefix is None:
        return
    if not meta.semantic_type.startswith(expected_type_prefix):
        raise QzaError(
            f"Unexpected semantic type in '{qza_path}': expected prefix "
            f"'{expected_type_prefix}', got '{meta.semantic_type or '(missing)'}'."
        )


def inspect_qza(qza_path: Path) -> QzaMetadata:
    """
    Validate a QIIME 2 ``.qza`` archive and return its ``QzaMetadata``.

    Raises ``FileNotFoundError`` if the archive does not exist, or ``QzaError``
    on corrupt archives, Zip Slip entries, or malformed metadata.
    """
    qza_path = Path(qza_path)
    zf, uuid, _ = _open_and_validate_zip(qza_path)
    with zf:
        return _parse_metadata(zf, uuid, qza_path)


def extract_qza_member(
    qza_path: Path,
    member_relpath: str,
    dest_path: Path,
    *,
    expected_type_prefix: Optional[str] = None,
) -> Path:
    """
    Stream-extract ``<uuid>/data/<member_relpath>`` from a ``.qza`` archive
    atomically into ``dest_path``.
    """
    qza_path = Path(qza_path)
    dest_path = Path(dest_path)
    rel_pure = _validate_zip_member_name(member_relpath)
    if not rel_pure.parts:
        raise QzaError(f"Empty member relative path: {member_relpath!r}")

    zf, uuid, _ = _open_and_validate_zip(qza_path)
    with zf:
        meta = _parse_metadata(zf, uuid, qza_path)
        _check_type_prefix(meta, qza_path, expected_type_prefix)

        member_name = "/".join((uuid, "data", *rel_pure.parts))
        try:
            info = zf.getinfo(member_name)
        except KeyError as exc:
            raise FileNotFoundError(
                f"Expected member '{member_name}' not found in '{qza_path}'."
            ) from exc

        # Reject Unix symlink entries encoded in external_attr
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise QzaError(f"Refusing to extract symlink from archive: {info.filename}")
        if info.is_dir():
            raise QzaError(f"Requested archive member is a directory, not a file: {member_name}")

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.part")
        try:
            with zf.open(info, "r") as src, open(part_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            os.replace(part_path, dest_path)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise

    return dest_path


def extract_qza_dir(
    qza_path: Path,
    dest_dir: Path,
    *,
    expected_type_prefix: Optional[str] = None,
) -> Path:
    """
    Safely extract all files under ``<uuid>/data/`` from a ``.qza`` archive
    into ``dest_dir``, rejecting Zip Slip paths and symlinks.
    """
    qza_path = Path(qza_path)
    dest_dir = Path(dest_dir)

    zf, uuid, infos = _open_and_validate_zip(qza_path)
    with zf:
        meta = _parse_metadata(zf, uuid, qza_path)
        _check_type_prefix(meta, qza_path, expected_type_prefix)

        data_prefix = (uuid, "data")
        dest_dir.mkdir(parents=True, exist_ok=True)
        extracted_any = False

        for info in infos:
            pure = _validate_zip_member_name(info.filename)
            if len(pure.parts) < 3 or pure.parts[:2] != data_prefix:
                continue
            # Reject Unix symlink entries encoded in external_attr
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise QzaError(f"Refusing to extract symlink from archive: {info.filename}")
            if info.is_dir():
                continue

            rel_parts = pure.parts[2:]
            target_path = _safe_resolve_under(dest_dir, rel_parts)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            part_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.part")
            try:
                with zf.open(info, "r") as src, open(part_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                os.replace(part_path, target_path)
            except Exception:
                part_path.unlink(missing_ok=True)
                raise
            extracted_any = True

        if not extracted_any:
            raise FileNotFoundError(
                f"No files found under '{uuid}/data/' in '{qza_path}'."
            )

    return dest_dir
