#!/usr/bin/env python3
"""
Memory profiler for PGPTracker using a low-overhead psutil RSS sampler.

Replaces CPython's `tracemalloc` (which hooks every Python object allocation,
introduces heavy CPU overhead, and cannot observe native memory in Polars/Rust,
NumPy/C, OpenBLAS, or multi-process joblib workers) with a background daemon
thread that samples physical RSS across the current process and its recursive
child processes, complemented by POSIX `resource.getrusage` high-water mark.

Author: Vivian Mello
"""

from dataclasses import dataclass
from datetime import datetime
import functools
import math
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import polars as pl
import psutil

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms (e.g. Windows)
    resource = None  # type: ignore[assignment]

from pgptracker.utils.profiling_tools.profile_config import get_config

BYTES_PER_MB = 1024 * 1024
DEFAULT_SAMPLE_INTERVAL_S = 0.02  # 20 ms (~50 Hz, <0.2% CPU overhead)


@dataclass
class FunctionProfile:
    """Memory, CPU, and timing profile data for a single function call."""
    function_name: str
    module_name: str
    timestamp: str
    duration_seconds: float
    peak_mb: float  # Scoped peak total RSS (self + children) during the call
    diff_from_baseline_mb: float  # Net RSS delta (rss_after - rss_before)
    process_total_mb: float  # Total RSS (self + children) at function exit
    system_available_mb: float
    input_shapes: str = ""
    output_shapes: str = ""
    calls: int = 1
    rss_before_mb: float = 0.0
    peak_delta_mb: float = 0.0  # Extra RAM spiked above entry RSS (peak_mb - rss_before_mb)
    depth: int = 0  # Nesting depth (0 = top-level stage, 1+ = sub-step)
    start_order: int = 0  # Monotonic chronological call sequence
    cpu_user_s: float = 0.0  # User CPU time in seconds (self + children spawned during call)
    cpu_system_s: float = 0.0  # System CPU time in seconds (self + children spawned during call)
    cpu_time_s: float = 0.0  # Total CPU time in seconds (cpu_user_s + cpu_system_s)
    cpu_percent: float = 0.0  # Average CPU utilization (100 * cpu_time_s / duration_s; 100% = 1 core)
    avg_cores_used: float = 0.0  # Average logical cores used (cpu_time_s / duration_s)


@dataclass(frozen=True)
class _CpuSnapshot:
    """Cumulative process-tree CPU snapshot (seconds) keyed by (pid, create_time)."""
    self_user: float
    self_system: float
    reaped_user: float
    reaped_system: float
    live_children: Dict[Tuple[int, float], Tuple[float, float]]


class _ActiveScope:
    """Tracks the scoped peak RSS (in bytes) for an in-flight profiled call."""
    __slots__ = ("peak_bytes", "depth", "start_order")

    def __init__(self, initial_bytes: int, depth: int, start_order: int) -> None:
        self.peak_bytes = initial_bytes
        self.depth = depth
        self.start_order = start_order


class MemoryProfiler:
    """
    Global memory profiler backed by a lightweight psutil RSS daemon sampler.

    Singleton pattern - only one profiler instance active.
    Collects scoped peak RSS (including native Polars/NumPy allocations and
    recursive child processes from joblib/scikit-learn) for all
    @profile_memory decorated functions with negligible runtime overhead.
    """
    _instance = None
    _enabled = False
    _profiles: List[FunctionProfile] = []
    _baseline_memory: Optional[int] = None
    _sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S
    _lock = threading.Lock()
    _stop_event = threading.Event()
    _sampler_thread: Optional[threading.Thread] = None
    _active_scopes: List[_ActiveScope] = []
    _call_counter: int = 0
    _low_mem_warned: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def enable(cls, sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S):
        """Start low-overhead RSS memory profiling."""
        if sample_interval_s <= 0:
            raise ValueError("sample_interval_s must be positive")
        with cls._lock:
            if not cls._enabled:
                cls._sample_interval_s = sample_interval_s
                cls._enabled = True
                cls._low_mem_warned = False
                cls._baseline_memory = cls._get_process_tree_rss_bytes()
                cls._stop_event.clear()
                cls._sampler_thread = threading.Thread(
                    target=cls._sampler_loop,
                    name="pgptracker-mem-sampler",
                    daemon=True,
                )
                cls._sampler_thread.start()

    @classmethod
    def disable(cls):
        """Stop memory profiling and cleanly shut down the sampler thread."""
        thread_to_join: Optional[threading.Thread] = None
        was_enabled = False
        with cls._lock:
            if cls._enabled:
                was_enabled = True
                cls._enabled = False
                cls._stop_event.set()
                cls._active_scopes.clear()
                thread_to_join = cls._sampler_thread
                cls._sampler_thread = None

        if thread_to_join is not None and thread_to_join.is_alive():
            thread_to_join.join(timeout=1.0)

        if was_enabled:
            print("[INFO] Memory profiling disabled")

    @classmethod
    def is_enabled(cls) -> bool:
        """Check if profiling is active."""
        return cls._enabled

    @classmethod
    def add_profile(cls, profile: FunctionProfile):
        """Register a function profile."""
        with cls._lock:
            cls._profiles.append(profile)

    @classmethod
    def get_profiles(cls) -> List[FunctionProfile]:
        """Get all collected profiles."""
        return cls._profiles

    @classmethod
    def clear_profiles(cls):
        """Clear all collected profiles and reset chronological call order."""
        with cls._lock:
            cls._profiles = []
            cls._call_counter = 0

    @classmethod
    def _get_process_tree_rss_bytes(cls) -> int:
        """
        Return total physical RSS in bytes for the current process plus all
        living recursive child processes (capturing joblib/loky workers).
        """
        process = psutil.Process()
        total_rss = int(process.memory_info().rss)
        try:
            children = process.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []

        for child in children:
            try:
                total_rss += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        return total_rss

    @classmethod
    def _snapshot_process_tree_cpu(cls) -> _CpuSnapshot:
        """
        Snapshot cumulative user/system CPU times (seconds) for the current
        process, its reaped children, and all currently live recursive children
        keyed by ``(pid, create_time)`` to avoid double-counting pre-existing
        worker pools.
        """
        process = psutil.Process()
        ct = process.cpu_times()
        self_user = float(ct.user)
        self_system = float(ct.system)
        reaped_user = float(getattr(ct, "children_user", 0.0))
        reaped_system = float(getattr(ct, "children_system", 0.0))

        live_children: Dict[Tuple[int, float], Tuple[float, float]] = {}
        try:
            children = process.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            children = []

        for child in children:
            try:
                key = (int(child.pid), float(child.create_time()))
                cct = child.cpu_times()
                c_user = float(cct.user) + float(getattr(cct, "children_user", 0.0))
                c_system = float(cct.system) + float(getattr(cct, "children_system", 0.0))
                live_children[key] = (c_user, c_system)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

        return _CpuSnapshot(
            self_user=self_user,
            self_system=self_system,
            reaped_user=reaped_user,
            reaped_system=reaped_system,
            live_children=live_children,
        )

    @staticmethod
    def _compute_cpu_delta(before: _CpuSnapshot, after: _CpuSnapshot) -> Tuple[float, float]:
        """
        Compute ``(cpu_user_s, cpu_system_s)`` accrued between two snapshots.

        Handles:
        - In-process work (self threads).
        - Children spawned and reaped during the call (via reaped delta).
        - Pre-existing persistent workers still alive (delta per (pid, create_time)).
        - Pre-existing workers that exit and are reaped during the call
          (subtracts their pre-existing CPU from reaped delta only).
        - Tiny negative kernel tick jitter clamped to 0.0.
        """
        self_u = max(0.0, after.self_user - before.self_user)
        self_s = max(0.0, after.self_system - before.self_system)

        live_u = 0.0
        live_s = 0.0
        for key, (au, asys) in after.live_children.items():
            if key in before.live_children:
                bu, bsys = before.live_children[key]
                live_u += max(0.0, au - bu)
                live_s += max(0.0, asys - bsys)
            else:
                live_u += max(0.0, au)
                live_s += max(0.0, asys)

        vanished_before_u = sum(
            bu for key, (bu, _) in before.live_children.items()
            if key not in after.live_children
        )
        vanished_before_s = sum(
            bsys for key, (_, bsys) in before.live_children.items()
            if key not in after.live_children
        )
        reaped_u = max(0.0, (after.reaped_user - before.reaped_user) - vanished_before_u)
        reaped_s = max(0.0, (after.reaped_system - before.reaped_system) - vanished_before_s)

        return self_u + live_u + reaped_u, self_s + live_s + reaped_s

    @classmethod
    def _get_current_memory(cls) -> tuple[int, int]:
        """
        Get current process-tree RSS and OS high-water mark (in bytes).
        Retained for backward compatibility with internal callers.
        """
        if not cls._enabled:
            return (0, 0)
        current_bytes = cls._get_process_tree_rss_bytes()
        hwm_mb = cls.get_os_high_water_mark_mb()
        peak_bytes = max(current_bytes, int(hwm_mb * BYTES_PER_MB))
        return (current_bytes, peak_bytes)

    @classmethod
    def get_os_high_water_mark_mb(cls) -> float:
        """
        Return the OS-reported peak RSS high-water mark (ru_maxrss) for this
        process in MB on POSIX systems, or current RSS MB as fallback.
        """
        if resource is not None:
            try:
                ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                # macOS reports ru_maxrss in bytes; Linux reports kilobytes
                if sys.platform == "darwin":
                    return round(ru_maxrss / BYTES_PER_MB, 2)
                return round(ru_maxrss / 1024.0, 2)
            except Exception:
                pass
        return round(cls._get_process_tree_rss_bytes() / BYTES_PER_MB, 2)

    @classmethod
    def _get_system_info(cls) -> tuple[float, float]:
        """
        Get system memory info.

        Returns:
            (process_total_mb, system_available_mb)
        """
        process_mb = cls._get_process_tree_rss_bytes() / BYTES_PER_MB
        system_available_mb = psutil.virtual_memory().available / BYTES_PER_MB
        return process_mb, system_available_mb

    @classmethod
    def _enter_scope(cls, rss_bytes: int) -> _ActiveScope:
        """Register an active profiled call scope with its nesting depth and call order."""
        with cls._lock:
            depth = len(cls._active_scopes)
            cls._call_counter += 1
            scope = _ActiveScope(rss_bytes, depth=depth, start_order=cls._call_counter)
            cls._active_scopes.append(scope)
        return scope

    @classmethod
    def _exit_scope(cls, scope: _ActiveScope, rss_bytes: int) -> int:
        """Finalize and unregister an active call scope, returning its peak bytes."""
        with cls._lock:
            if rss_bytes > scope.peak_bytes:
                scope.peak_bytes = rss_bytes
            try:
                cls._active_scopes.remove(scope)
            except ValueError:
                pass
            return scope.peak_bytes

    @classmethod
    def _sampler_loop(cls) -> None:
        """Daemon loop sampling process-tree RSS to update all active call scopes."""
        ticks = 0
        warn_check_every = max(1, int(round(1.0 / cls._sample_interval_s)))
        while not cls._stop_event.wait(cls._sample_interval_s):
            with cls._lock:
                if not cls._active_scopes:
                    continue
            try:
                rss_bytes = cls._get_process_tree_rss_bytes()
            except Exception:
                continue
            with cls._lock:
                for scope in cls._active_scopes:
                    if rss_bytes > scope.peak_bytes:
                        scope.peak_bytes = rss_bytes

            # Once per ~1s, check for live memory pressure to warn the user before OOM
            ticks += 1
            if not cls._low_mem_warned and (ticks % warn_check_every == 0):
                try:
                    config = get_config()
                    rss_mb = rss_bytes / BYTES_PER_MB
                    vm = psutil.virtual_memory()
                    avail_mb = vm.available / BYTES_PER_MB
                    if config.is_memory_warning(rss_mb) or (avail_mb < 512.0 and vm.percent >= 92.0):
                        cls._low_mem_warned = True
                        print(
                            f"\n[MEMORY WARNING] High RAM usage detected during execution: "
                            f"process tree = {rss_mb:.1f} MB ({rss_mb / 1024.0:.2f} GB), "
                            f"system available = {avail_mb:.1f} MB ({avail_mb / 1024.0:.2f} GB).",
                            flush=True,
                        )
                except Exception:
                    pass


def recommend_system_ram_gb(peak_mb: float) -> tuple[int, int]:
    """
    Estimate practical minimum and recommended host machine RAM (in GB)
    required to run a workload with the observed peak RSS.

    Args:
        peak_mb: Observed peak physical RAM (process + child workers) in MB.

    Returns:
        Tuple of (minimum_ram_gb, recommended_ram_gb) snapped to standard
        hardware tiers (4, 8, 16, 32, 64, 128, 256, 512 GB).
    """
    tiers = [4, 8, 16, 32, 64, 128, 256, 512]
    peak_gb = max(0.0, peak_mb / 1024.0)

    # Minimum: peak + ~2 GB headroom for OS & filesystem buffers
    min_needed = peak_gb + 2.0
    # Recommended: 1.5x peak + ~2.5 GB headroom for comfortable multitasking / OS cache
    rec_needed = peak_gb * 1.5 + 2.5

    def _snap(gb: float) -> int:
        for tier in tiers:
            if tier >= gb:
                return tier
        return int(math.ceil(gb / 64.0) * 64)

    min_gb = _snap(min_needed)
    rec_gb = max(min_gb, _snap(rec_needed))
    return min_gb, rec_gb


def estimate_resource_requirements(
    n_samples: int,
    n_features: int,
    stratified: bool = True,
    run_ml: bool = True,
    n_jobs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pre-flight resource estimator for users planning to run PGPTracker on a dataset.

    Estimates expected peak physical RAM (MB/GB) based on matrix footprint
    (N samples x D features in Float64), Polars/Python runtime baseline, and
    parallel scikit-learn/Boruta workers, comparing against current host RAM.

    Args:
        n_samples: Number of samples (N).
        n_features: Number of features/PGPTs or Taxon|PGPT pairs (D).
        stratified: Whether running stratified analysis (higher intermediate footprint).
        run_ml: Whether Stage 2 ML (Random Forest / Boruta / LASSO) will run.
        n_jobs: Number of worker processes/threads (defaults to detected CPU cores).

    Returns:
        Dictionary with estimated_peak_mb, estimated_peak_gb, min_ram_gb,
        recommended_ram_gb, host_total_ram_gb, host_available_ram_gb, and status.
    """
    if n_samples <= 0 or n_features <= 0:
        raise ValueError("n_samples and n_features must be positive integers")

    workers = n_jobs if (n_jobs is not None and n_jobs > 0) else (psutil.cpu_count(logical=True) or 1)
    matrix_mb = (n_samples * n_features * 8.0) / BYTES_PER_MB

    # Empirical baseline calibrated on EMP (Python + Polars + NumPy/SciPy/scikit-learn + Matplotlib)
    base_runtime_mb = 450.0
    # Dense N x D working copies during CLR pivot + stats + plotting (Polars wide pivot scales with D)
    stage2_working_mb = matrix_mb * (8.0 if stratified else 4.0) + (0.095 * n_features if stratified else 0.0)
    # Parallel ML workers (Boruta/RF shadow matrices + joblib worker RSS overhead)
    ml_overhead_mb = (
        (matrix_mb * 12.0 + workers * 180.0 + (0.055 * n_features if stratified and n_features > 1000 else 120.0))
        if run_ml
        else 0.0
    )

    est_peak_mb = round(base_runtime_mb + stage2_working_mb + ml_overhead_mb, 2)
    est_peak_gb = round(est_peak_mb / 1024.0, 2)
    min_ram_gb, rec_ram_gb = recommend_system_ram_gb(est_peak_mb)

    vm = psutil.virtual_memory()
    host_total_gb = round(vm.total / (1024.0 ** 3), 2)
    host_avail_gb = round(vm.available / (1024.0 ** 3), 2)

    if host_avail_gb >= est_peak_gb * 1.35:
        status = "OK"
    elif host_avail_gb >= est_peak_gb * 0.95:
        status = "TIGHT"
    else:
        status = "INSUFFICIENT_RAM"

    return {
        "n_samples": n_samples,
        "n_features": n_features,
        "workers": workers,
        "estimated_peak_mb": est_peak_mb,
        "estimated_peak_gb": est_peak_gb,
        "min_ram_gb": min_ram_gb,
        "recommended_ram_gb": rec_ram_gb,
        "host_total_ram_gb": host_total_gb,
        "host_available_ram_gb": host_avail_gb,
        "status": status,
    }


def profile_memory(func: Callable) -> Callable:
    """
    Decorator to profile memory usage of a function.

    Tracks:
    - Peak RAM (scoped peak process-tree RSS during the call, incl. native & child memory)
    - Extra RAM spike above entry RSS (`peak_delta_mb`)
    - Duration (monotonic high-resolution wall-clock time)
    - Nesting depth & chronological call order (for hierarchical stage/step breakdowns)
    - DataFrame shapes (input/output if applicable, without collecting LazyFrames)
    - Timestamp, process total RAM at exit, system available RAM, and net RSS delta

    Only active if MemoryProfiler.enable() was called.
    Respects ProfilerConfig settings (include/exclude modules).
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Fast path when profiling is disabled
        if not MemoryProfiler.is_enabled():
            return func(*args, **kwargs)

        # Check if module should be profiled (from config)
        config = get_config()
        if not config.should_profile_module(func.__module__):
            return func(*args, **kwargs)

        # Capture initial state
        start_time = time.perf_counter()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        rss_before = MemoryProfiler._get_process_tree_rss_bytes()
        cpu_before = MemoryProfiler._snapshot_process_tree_cpu()
        system_available_mb = (
            psutil.virtual_memory().available / BYTES_PER_MB
            if config.track_system_info
            else 0.0
        )

        # Register scoped peak tracker for daemon sampling
        scope = MemoryProfiler._enter_scope(rss_before)
        try:
            result = func(*args, **kwargs)
        finally:
            cpu_after = MemoryProfiler._snapshot_process_tree_cpu()
            rss_after = MemoryProfiler._get_process_tree_rss_bytes()
            peak_bytes = MemoryProfiler._exit_scope(scope, rss_after)

        # Calculate final timing, CPU, and memory stats
        duration = time.perf_counter() - start_time
        cpu_user_s, cpu_system_s = MemoryProfiler._compute_cpu_delta(cpu_before, cpu_after)
        cpu_time_s = cpu_user_s + cpu_system_s
        if duration > 0.0:
            avg_cores_used = cpu_time_s / duration
            cpu_percent = 100.0 * avg_cores_used
        else:
            avg_cores_used = 0.0
            cpu_percent = 0.0

        rss_before_mb = rss_before / BYTES_PER_MB
        peak_mb = peak_bytes / BYTES_PER_MB
        peak_delta_mb = max(0.0, (peak_bytes - rss_before) / BYTES_PER_MB)
        diff_mb = (rss_after - rss_before) / BYTES_PER_MB
        process_mb_after = rss_after / BYTES_PER_MB

        # Extract DataFrame shapes if config allows
        input_shapes = ""
        output_shapes = ""
        if config.track_dataframe_shapes:
            input_shapes = _extract_shapes(args, kwargs)
            output_shapes = _extract_shapes((result,), {})

        # Create profile record
        profile = FunctionProfile(
            function_name=func.__name__,
            module_name=func.__module__,
            timestamp=timestamp,
            duration_seconds=round(duration, 2),
            peak_mb=round(peak_mb, 2),
            diff_from_baseline_mb=round(diff_mb, 2),
            process_total_mb=round(process_mb_after, 2),
            system_available_mb=round(system_available_mb, 2) if config.track_system_info else 0.0,
            input_shapes=input_shapes,
            output_shapes=output_shapes,
            rss_before_mb=round(rss_before_mb, 2),
            peak_delta_mb=round(peak_delta_mb, 2),
            depth=scope.depth,
            start_order=scope.start_order,
            cpu_user_s=round(cpu_user_s, 3),
            cpu_system_s=round(cpu_system_s, 3),
            cpu_time_s=round(cpu_time_s, 3),
            cpu_percent=round(cpu_percent, 1),
            avg_cores_used=round(avg_cores_used, 2),
        )

        MemoryProfiler.add_profile(profile)

        return result

    return wrapper


def _extract_shapes(args: tuple, kwargs: dict) -> str:
    """
    Extract DataFrame shapes from function arguments.

    Args:
        args: Positional arguments
        kwargs: Keyword arguments

    Returns:
        String representation of shapes (e.g., "12000×66, 500×50")
    """
    shapes = []

    if args is None:  # Check 1: Prevent crash if args tuple itself is None
        args = ()

    # Check args
    for arg in args:
        if arg is None:  # Check 2: Skip None values inside the tuple (eg. (None, None))
            continue
        if isinstance(arg, pl.DataFrame):
            shapes.append(f"{arg.height}×{arg.width}")
        elif isinstance(arg, pl.LazyFrame):
            shapes.append("LazyFrame")  # Do NOT call .collect()

    # Check kwargs
    for value in kwargs.values():
        if value is None:  # Check 3: Skip None values from kwargs
            continue
        if isinstance(value, pl.DataFrame):
            shapes.append(f"{value.height}×{value.width}")
        elif isinstance(value, pl.LazyFrame):
            shapes.append("LazyFrame")  # Do NOT call .collect()

    return ", ".join(shapes) if shapes else ""


def _select_non_overlapping_profiles(profiles: Sequence[Any]) -> List[Any]:
    """
    Return completed profiles that are not nested inside another completed
    ancestor profile. Prevents double-counting duration or CPU time across
    parent/child scopes both post-run and mid-run.
    """
    if not profiles:
        return []

    has_order_and_depth = all(
        isinstance(getattr(p, "depth", None), int)
        and isinstance(getattr(p, "start_order", None), int)
        and getattr(p, "start_order", 0) > 0
        for p in profiles
    )
    if has_order_and_depth:
        # Profiles are appended on function exit (post-order): a call `p` is nested
        # inside a completed ancestor `q` iff `q` exited later with lower depth and
        # an earlier start_order.
        min_start_by_depth: Dict[int, int] = {}
        selected: List[Any] = []
        for p in reversed(profiles):
            depth = p.depth
            start_order = p.start_order
            is_covered = any(
                anc_start < start_order
                for anc_depth, anc_start in min_start_by_depth.items()
                if anc_depth < depth
            )
            if not is_covered:
                selected.append(p)
            prev_min = min_start_by_depth.get(depth)
            if prev_min is None or start_order < prev_min:
                min_start_by_depth[depth] = start_order
        selected.reverse()
        return selected

    # Fallback for synthetic/mock profiles without start_order: shallowest depth only.
    valid_depths = [
        p.depth for p in profiles if isinstance(getattr(p, "depth", None), int)
    ]
    if valid_depths:
        min_depth = min(valid_depths)
        return [
            p for p in profiles
            if isinstance(getattr(p, "depth", None), int) and p.depth == min_depth
        ]
    return list(profiles)


def compute_non_overlapping_duration(profiles: Sequence[Any]) -> float:
    """
    Compute total wall-clock duration from completed profiles without summing
    overlapping parent/child calls.
    """
    selected = _select_non_overlapping_profiles(profiles)
    return sum(
        float(getattr(p, "duration_seconds", 0.0))
        if isinstance(getattr(p, "duration_seconds", 0.0), (int, float))
        else 0.0
        for p in selected
    )


def compute_non_overlapping_cpu_time(profiles: Sequence[Any]) -> float:
    """
    Compute total CPU time (seconds) from completed profiles without summing
    overlapping parent/child calls.
    """
    selected = _select_non_overlapping_profiles(profiles)
    return sum(
        float(getattr(p, "cpu_time_s", 0.0))
        if isinstance(getattr(p, "cpu_time_s", 0.0), (int, float))
        else 0.0
        for p in selected
    )


def get_profiling_summary() -> Dict[str, Any]:
    """
    Get summary statistics of all profiled functions.

    Avoids double-counting nested function durations and CPU times both post-run
    and when called mid-run inside an active outer profiled scope.

    Returns:
        Dictionary with summary metrics:
        - total_functions: Number of functions profiled
        - total_duration: True non-overlapping wall-clock execution time (seconds)
        - total_cpu_time_s: True non-overlapping CPU time (user + system, seconds)
        - avg_cpu_percent: Average CPU utilization (100 * total_cpu_time_s / total_duration)
        - avg_cores_used: Average logical cores used (total_cpu_time_s / total_duration)
        - max_peak_mb: Highest scoped peak RSS across profiled functions (MB)
        - max_peak_gb: Highest scoped peak RSS in GB
        - os_high_water_mark_mb: OS-reported process peak RSS (ru_maxrss, MB)
        - min_ram_gb: Estimated minimum host RAM required (GB)
        - recommended_ram_gb: Estimated recommended host RAM (GB)
        - host_ram_gb: Total RAM of the machine where profiling ran (GB)
        - host_cpu_cores: Logical CPU cores of the machine
    """
    profiles = MemoryProfiler.get_profiles()
    host_ram_gb = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
    host_cpu_cores = psutil.cpu_count(logical=True) or 1

    if not profiles:
        return {
            'total_functions': 0,
            'total_duration': 0.0,
            'total_cpu_time_s': 0.0,
            'avg_cpu_percent': 0.0,
            'avg_cores_used': 0.0,
            'max_peak_mb': 0.0,
            'max_peak_gb': 0.0,
            'os_high_water_mark_mb': 0.0,
            'min_ram_gb': 4,
            'recommended_ram_gb': 4,
            'host_ram_gb': host_ram_gb,
            'host_cpu_cores': host_cpu_cores,
        }

    total_duration_raw = compute_non_overlapping_duration(profiles)
    total_cpu_raw = compute_non_overlapping_cpu_time(profiles)
    total_duration = round(total_duration_raw, 2)
    total_cpu_time_s = round(total_cpu_raw, 2)
    if total_duration_raw > 0.0:
        avg_cores_used = round(total_cpu_raw / total_duration_raw, 2)
        avg_cpu_percent = round(100.0 * total_cpu_raw / total_duration_raw, 1)
    else:
        avg_cores_used = 0.0
        avg_cpu_percent = 0.0

    max_peak_mb = max(p.peak_mb for p in profiles)
    min_ram_gb, recommended_ram_gb = recommend_system_ram_gb(max_peak_mb)

    return {
        'total_functions': len(profiles),
        'total_duration': total_duration,
        'total_cpu_time_s': total_cpu_time_s,
        'avg_cpu_percent': avg_cpu_percent,
        'avg_cores_used': avg_cores_used,
        'max_peak_mb': round(max_peak_mb, 2),
        'max_peak_gb': round(max_peak_mb / 1024.0, 2),
        'os_high_water_mark_mb': MemoryProfiler.get_os_high_water_mark_mb(),
        'min_ram_gb': min_ram_gb,
        'recommended_ram_gb': recommended_ram_gb,
        'host_ram_gb': host_ram_gb,
        'host_cpu_cores': host_cpu_cores,
    }