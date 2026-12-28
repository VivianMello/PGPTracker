"""
RAM budget guardrails, temporary filesystem detection, and runtime telemetry.

Prevents OOM freezes (especially on zero-swap hosts where /tmp is tmpfs) by:
1. Using ``psutil.virtual_memory().available`` (default budget = 0.75 * available).
2. Auto-downscaling ``epa_chunk_size``, ``hsp_chunk_size``, and ``threads`` to
   minimum safe floors before failing loudly with ``MemoryBudgetError``.
3. Checking ``/proc/mounts`` to warn or block when ``TMPDIR`` resolves to
   ``tmpfs`` or ``ramfs``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable, List, Optional, Tuple

import psutil

logger = logging.getLogger(__name__)

RAM_FS_TYPES = frozenset({"tmpfs", "ramfs"})
DEFAULT_RAM_BUDGET_FRACTION = 0.75
MIN_EPA_CHUNK_SIZE = 250
MIN_HSP_CHUNK_SIZE = 32
MIN_THREADS = 1
_CALIBRATION_REF_TIPS = 26868.0


@dataclass(frozen=True)
class DomainMemorySpec:
    """Per-domain reference dimensions for multi-domain peak RAM estimation."""

    n_ref_tips: int
    alignment_columns: int
    active_columns: Optional[int] = None
    n_queries: Optional[int] = None


class MemoryBudgetError(MemoryError):
    """Raised when estimated peak RAM exceeds the configured RAM budget even at minimums."""


class TmpFilesystemError(RuntimeError):
    """Raised when TMPDIR resolves to a RAM-backed filesystem (tmpfs/ramfs) in strict mode."""


@dataclass(frozen=True)
class TmpDirResolution:
    """Resolved temporary directory and detected filesystem type."""

    path: Path
    fs_type: str
    is_ram_backed: bool
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ResourcePlan:
    """Validated and possibly downscaled execution resource plan."""

    threads: int
    epa_chunk_size: int
    hsp_chunk_size: int
    ram_budget_gb: float
    available_ram_gb: float
    estimated_peak_gb: float
    warnings: Tuple[str, ...] = ()


def detect_filesystem_type(
    target_path: Path,
    proc_mounts_path: Path = Path("/proc/mounts"),
) -> str:
    """
    Determine the Linux filesystem type hosting ``target_path`` by longest
    mount-point prefix match against ``/proc/mounts``. Returns ``"unknown"``
    on non-Linux platforms or if ``/proc/mounts`` cannot be read.
    """
    resolved = Path(os.path.realpath(str(target_path)))
    if not proc_mounts_path.is_file():
        return "unknown"

    best_mount = ""
    best_fs = "unknown"
    target_str = str(resolved)

    try:
        content = proc_mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "unknown"

    for line in content.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point = parts[1].replace("\\040", " ")
        fs_type = parts[2]
        if mount_point == "/":
            matched = target_str.startswith("/")
        else:
            matched = target_str == mount_point or target_str.startswith(mount_point + "/")
        if matched and len(mount_point) > len(best_mount):
            best_mount = mount_point
            best_fs = fs_type

    return best_fs


def resolve_tmp_dir(
    tmp_dir: Optional[Path] = None,
    strict_tmp_disk: bool = False,
    proc_mounts_path: Path = Path("/proc/mounts"),
) -> TmpDirResolution:
    """
    Resolve working temporary directory from ``--tmp-dir`` -> ``TMPDIR`` ->
    OS default, create it if needed, and inspect ``/proc/mounts`` for
    ``tmpfs`` / ``ramfs``.
    """
    if tmp_dir is not None:
        resolved = Path(tmp_dir).expanduser().resolve()
    elif os.environ.get("TMPDIR"):
        resolved = Path(os.environ["TMPDIR"]).expanduser().resolve()
    else:
        resolved = Path(tempfile.gettempdir()).resolve()

    resolved.mkdir(parents=True, exist_ok=True)
    fs_type = detect_filesystem_type(resolved, proc_mounts_path=proc_mounts_path)
    is_ram_backed = fs_type.lower() in RAM_FS_TYPES
    warnings: List[str] = []

    if is_ram_backed:
        msg = (
            f"Temporary directory '{resolved}' is mounted on RAM-backed filesystem "
            f"'{fs_type}'. Temporary alignment/placement files will consume physical RAM. "
            "Pass --tmp-dir <disk_path> or export TMPDIR=<disk_path> to use disk storage."
        )
        if strict_tmp_disk:
            raise TmpFilesystemError(msg)
        warnings.append(msg)
        logger.warning(msg)

    return TmpDirResolution(
        path=resolved,
        fs_type=fs_type,
        is_ram_backed=is_ram_backed,
        warnings=tuple(warnings),
    )


def get_available_ram_gb() -> float:
    """Return currently available system RAM in GiB via psutil."""
    return psutil.virtual_memory().available / (1024 ** 3)


def get_swap_used_mb() -> float:
    """Return current system swap usage in MiB via psutil."""
    return psutil.swap_memory().used / (1024 ** 2)


def get_process_tree_rss_mb(pid: Optional[int] = None) -> float:
    """Return combined RSS in MiB for the current process and all live children."""
    total_bytes = 0
    try:
        proc = psutil.Process(pid or os.getpid())
        total_bytes += proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total_bytes += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    rss_mb = total_bytes / (1024 ** 2)
    try:
        import resource

        # On Linux, ru_maxrss is reported in KiB
        self_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        rss_mb = max(rss_mb, self_peak, child_peak)
    except Exception:
        pass
    return rss_mb


def get_dir_size_mb(path: Path) -> float:
    """Compute total disk usage of files inside ``path`` in MiB."""
    total = 0
    if not path.exists():
        return 0.0
    for root, _, filenames in os.walk(path):
        for fname in filenames:
            fpath = os.path.join(root, fname)
            try:
                total += os.path.getsize(fpath)
            except OSError:
                continue
    return total / (1024 ** 2)


def estimate_peak_memory_gb(
    n_ref_tips: int,
    alignment_columns: int,
    n_queries: int,
    epa_chunk_size: int,
    hsp_chunk_size: int,
    threads: int,
    *,
    active_columns: Optional[int] = None,
) -> float:
    """
    Calibrated conservative upper-bound estimate of peak RAM (GiB) across
    ``epa-ng 0.3.8`` placement (using active alignment width and chunk scaling)
    and vectorized float64 HSP reconstruction.

    Empirical ``epa-ng 0.3.8`` calibration anchors (``n_ref_tips=26,868``, ``threads=4``):
    - EMP V4 90 nt (``active_columns=90``, ``chunk=2000``): ``6.68 GiB``
    - PRJNA686132 V4 (``active_columns=253``, ``chunk=500``): ``5.12 GiB``
    - PRJNA686132 V4 (``active_columns=253``, ``chunk=2000``): ``10.24 GiB``
    - PRJNA435634 / PRJNA949124 V3-V4 (``active_columns=422``, ``chunk=2000``): ``13.22-13.51 GiB``

    Scales proportionally with ``n_ref_tips`` and ``active_columns`` so the model
    extends directly to additional reference domains (e.g., Archaea).
    """
    safe_ref_tips = max(int(n_ref_tips), 0)
    safe_cols = max(int(alignment_columns), 1)
    eff_cols = (
        min(max(int(active_columns), 1), safe_cols)
        if active_columns is not None
        else safe_cols
    )
    safe_queries = max(int(n_queries), 0)
    safe_epa_chunk = max(int(epa_chunk_size), 1)
    safe_hsp_chunk = max(int(hsp_chunk_size), 1)
    safe_threads = max(int(threads), 1)

    ref_scale = safe_ref_tips / _CALIBRATION_REF_TIPS
    eff_chunk = min(safe_epa_chunk, max(safe_queries, 1)) if safe_queries > 0 else 0

    # Shared binary/runtime + per-thread OpenMP scratch overhead
    epa_runtime_gb = 0.45 + 0.15 * safe_threads
    # Reference tree + CLVs over active alignment columns
    epa_ref_clv_gb = ref_scale * (0.35 + 0.0085 * eff_cols)
    # Query chunk likelihood/placement buffers (scales with active columns and chunk size)
    epa_chunk_gb = ref_scale * (eff_chunk / 1000.0) * (2.30 + 0.0083 * eff_cols)
    epa_est_gb = epa_runtime_gb + epa_ref_clv_gb + epa_chunk_gb

    # Native HSP float64 peak: ~6 working arrays of shape (n_total_nodes, hsp_chunk_size)
    n_total_nodes = max(2 * (safe_ref_tips + safe_queries), 1)
    hsp_arrays_bytes = n_total_nodes * safe_hsp_chunk * 8 * 6
    # Reference trait chunk + Python/NumPy baseline overhead (~0.45 GiB)
    hsp_est_gb = (hsp_arrays_bytes / (1024 ** 3)) + 0.45

    return round(max(epa_est_gb, hsp_est_gb), 3)


def estimate_multi_domain_peak_memory_gb(
    domain_specs: Iterable[DomainMemorySpec],
    *,
    default_n_queries: int,
    epa_chunk_size: int,
    hsp_chunk_size: int,
    threads: int,
) -> float:
    """
    Estimate sequential peak RAM (GiB) across multiple reference domains
    (e.g., Bacteria + Archaea) by taking the maximum per-domain peak estimate.
    """
    peaks = [
        estimate_peak_memory_gb(
            n_ref_tips=spec.n_ref_tips,
            alignment_columns=spec.alignment_columns,
            n_queries=spec.n_queries if spec.n_queries is not None else default_n_queries,
            epa_chunk_size=epa_chunk_size,
            hsp_chunk_size=hsp_chunk_size,
            threads=threads,
            active_columns=spec.active_columns,
        )
        for spec in domain_specs
    ]
    return round(max(peaks), 3) if peaks else 0.45


def plan_resources(
    *,
    n_ref_tips: int,
    alignment_columns: int,
    n_queries: int,
    threads: int,
    epa_chunk_size: int,
    hsp_chunk_size: int,
    active_columns: Optional[int] = None,
    domain_specs: Optional[Iterable[DomainMemorySpec]] = None,
    ram_budget_gb: Optional[float] = None,
    available_ram_gb: Optional[float] = None,
) -> ResourcePlan:
    """
    Validate and auto-downscale execution parameters to fit within ``ram_budget_gb``.

    Default ``ram_budget_gb`` is ``0.75 * psutil.virtual_memory().available``.
    Downscaling order: ``epa_chunk_size`` -> ``hsp_chunk_size`` -> ``threads``.
    If the minimum configuration still exceeds ``ram_budget_gb``, fails loudly
    with ``MemoryBudgetError`` immediately.
    """
    avail_gb = (
        float(available_ram_gb)
        if available_ram_gb is not None
        else get_available_ram_gb()
    )
    if not math.isfinite(avail_gb) or avail_gb <= 0.0:
        raise MemoryBudgetError(
            f"Available system RAM must be finite and > 0, got {avail_gb}."
        )
    if ram_budget_gb is not None:
        budget_gb = float(ram_budget_gb)
        if not math.isfinite(budget_gb) or budget_gb <= 0.0:
            raise MemoryBudgetError(
                f"Configured --ram-budget-gb must be finite and > 0, got {ram_budget_gb}."
            )
    else:
        budget_gb = round(avail_gb * DEFAULT_RAM_BUDGET_FRACTION, 3)

    cur_threads = max(int(threads), MIN_THREADS)
    cur_epa_chunk = max(int(epa_chunk_size), 1)
    cur_hsp_chunk = max(int(hsp_chunk_size), 1)
    warnings: List[str] = []

    if ram_budget_gb is not None and budget_gb > avail_gb:
        msg = (
            f"Requested --ram-budget-gb ({budget_gb:.2f} GiB) exceeds currently "
            f"available RAM ({avail_gb:.2f} GiB); clamping effective budget to "
            f"{avail_gb * DEFAULT_RAM_BUDGET_FRACTION:.2f} GiB."
        )
        warnings.append(msg)
        logger.warning(msg)
        budget_gb = round(avail_gb * DEFAULT_RAM_BUDGET_FRACTION, 3)

    spec_list = list(domain_specs) if domain_specs is not None else None

    def _estimate(epa_c: int, hsp_c: int, th: int) -> float:
        if spec_list:
            return estimate_multi_domain_peak_memory_gb(
                spec_list,
                default_n_queries=n_queries,
                epa_chunk_size=epa_c,
                hsp_chunk_size=hsp_c,
                threads=th,
            )
        return estimate_peak_memory_gb(
            n_ref_tips=n_ref_tips,
            alignment_columns=alignment_columns,
            n_queries=n_queries,
            epa_chunk_size=epa_c,
            hsp_chunk_size=hsp_c,
            threads=th,
            active_columns=active_columns,
        )

    est_gb = _estimate(cur_epa_chunk, cur_hsp_chunk, cur_threads)

    # Auto-downscale epa_chunk_size -> hsp_chunk_size -> threads down to minimums
    while est_gb > budget_gb:
        changed = False
        if cur_epa_chunk > MIN_EPA_CHUNK_SIZE:
            new_val = max(MIN_EPA_CHUNK_SIZE, cur_epa_chunk // 2)
            if new_val != cur_epa_chunk:
                cur_epa_chunk = new_val
                changed = True
        elif cur_hsp_chunk > MIN_HSP_CHUNK_SIZE:
            new_val = max(MIN_HSP_CHUNK_SIZE, cur_hsp_chunk // 2)
            if new_val != cur_hsp_chunk:
                cur_hsp_chunk = new_val
                changed = True
        elif cur_threads > MIN_THREADS:
            new_val = max(MIN_THREADS, cur_threads // 2)
            if new_val != cur_threads:
                cur_threads = new_val
                changed = True

        if not changed:
            break

        est_gb = _estimate(cur_epa_chunk, cur_hsp_chunk, cur_threads)

    if (
        cur_threads != threads
        or cur_epa_chunk != epa_chunk_size
        or cur_hsp_chunk != hsp_chunk_size
    ):
        msg = (
            f"Auto-downscaled resources to fit RAM budget ({budget_gb:.2f} GiB): "
            f"threads {threads}->{cur_threads}, "
            f"epa_chunk_size {epa_chunk_size}->{cur_epa_chunk}, "
            f"hsp_chunk_size {hsp_chunk_size}->{cur_hsp_chunk} "
            f"(estimated peak {est_gb:.2f} GiB)."
        )
        warnings.append(msg)
        logger.warning(msg)

    if est_gb > budget_gb:
        raise MemoryBudgetError(
            f"Insufficient RAM budget ({budget_gb:.2f} GiB; available={avail_gb:.2f} GiB): "
            f"minimum safe configuration (threads={cur_threads}, "
            f"epa_chunk_size={cur_epa_chunk}, hsp_chunk_size={cur_hsp_chunk}) "
            f"requires an estimated {est_gb:.2f} GiB peak RAM for {n_ref_tips} reference tips "
            f"and {n_queries} query sequences. Refusing to start to prevent host OOM/freeze."
        )

    return ResourcePlan(
        threads=cur_threads,
        epa_chunk_size=cur_epa_chunk,
        hsp_chunk_size=cur_hsp_chunk,
        ram_budget_gb=round(budget_gb, 3),
        available_ram_gb=round(avail_gb, 3),
        estimated_peak_gb=est_gb,
        warnings=tuple(warnings),
    )
