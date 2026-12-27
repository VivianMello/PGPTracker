#!/usr/bin/env python3
"""
Reporter for memory profiling results.

Generates human-readable terminal and text reports (chronological stage/step
hierarchy with % of total time, peak RAM in MB/GB, and Hardware Footprint
sizing guidance) as well as structured TSV files.

Author: Vivian Mello
"""

from pathlib import Path
from typing import Any, List, Sequence, Tuple

from pgptracker.utils.profiling_tools.profile_config import get_config
from pgptracker.utils.profiling_tools.profiler import (
    FunctionProfile,
    MemoryProfiler,
    compute_non_overlapping_duration,
    get_profiling_summary,
    recommend_system_ram_gb,
)


_SUBPROCESS_STEP_BINARIES = {
    "run_hmmalign_chunked": "hmmalign",
    "run_epa_ng_and_graft": "epa-ng, gappa",
    "run_metagenome_pipeline": "biom (optional)",
}


def _format_duration(seconds: float) -> str:
    """Format seconds into a human-friendly duration string (e.g. '7m 19.8s')."""
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    minutes, rem = divmod(seconds, 60.0)
    if minutes < 60:
        return f"{int(minutes)}m {rem:04.1f}s"
    hours, rem_min = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(rem_min)}m {rem:04.1f}s"


def _safe_int_attr(obj: Any, attr: str, default: int = 0) -> int:
    val = getattr(obj, attr, default)
    return val if isinstance(val, int) else default


def _safe_float_attr(obj: Any, attr: str, default: float = 0.0) -> float:
    val = getattr(obj, attr, default)
    return float(val) if isinstance(val, (int, float)) else default


def _compute_total_wall_seconds(profiles: Sequence[Any]) -> float:
    """Compute non-overlapping wall-clock duration without double-counting nested calls."""
    return compute_non_overlapping_duration(profiles)


def generate_tsv_report(output_path: Path) -> Path:
    """
    Generate TSV report of all profiled functions.

    Sorted by peak memory (descending) and enriched with pct_total_time,
    peak_gb, peak_delta_mb (extra RAM spiked above entry RSS), depth, and start_order.

    Args:
        output_path: Path to save TSV file

    Returns:
        Path to created TSV file

    Raises:
        ValueError: If no profiling data available
    """
    profiles = MemoryProfiler.get_profiles()

    if not profiles:
        raise ValueError("No profiling data available. Did you call MemoryProfiler.enable()?")

    total_wall = _compute_total_wall_seconds(profiles)

    # Sort by peak memory descending
    sorted_profiles = sorted(profiles, key=lambda p: p.peak_mb, reverse=True)

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write TSV (preserves all original column names/order, appends human-friendly and CPU columns)
    with open(output_path, 'w') as f:
        f.write(
            "function\tmodule\ttimestamp\tduration_s\tpeak_mb\t"
            "diff_baseline_mb\tprocess_total_mb\tsystem_available_mb\t"
            "input_shapes\toutput_shapes\tcalls\t"
            "pct_total_time\tpeak_gb\tpeak_delta_mb\tdepth\tstart_order\t"
            "cpu_user_s\tcpu_system_s\tcpu_time_s\tcpu_percent\tavg_cores_used\n"
        )

        for p in sorted_profiles:
            pct_time = round((p.duration_seconds / total_wall * 100.0), 1) if total_wall > 0 else 0.0
            peak_gb = round(p.peak_mb / 1024.0, 3)
            peak_delta_mb = round(_safe_float_attr(p, "peak_delta_mb", 0.0), 2)
            depth = _safe_int_attr(p, "depth", 0)
            start_order = _safe_int_attr(p, "start_order", 0)
            cpu_user_s = round(_safe_float_attr(p, "cpu_user_s", 0.0), 3)
            cpu_system_s = round(_safe_float_attr(p, "cpu_system_s", 0.0), 3)
            cpu_time_s = round(_safe_float_attr(p, "cpu_time_s", 0.0), 3)
            cpu_percent = round(_safe_float_attr(p, "cpu_percent", 0.0), 1)
            avg_cores_used = round(_safe_float_attr(p, "avg_cores_used", 0.0), 2)
            f.write(
                f"{p.function_name}\t{p.module_name}\t{p.timestamp}\t"
                f"{p.duration_seconds}\t{p.peak_mb}\t"
                f"{p.diff_from_baseline_mb}\t{p.process_total_mb}\t"
                f"{p.system_available_mb}\t{p.input_shapes}\t"
                f"{p.output_shapes}\t{p.calls}\t"
                f"{pct_time}\t{peak_gb}\t{peak_delta_mb}\t{depth}\t{start_order}\t"
                f"{cpu_user_s}\t{cpu_system_s}\t{cpu_time_s}\t{cpu_percent}\t{avg_cores_used}\n"
            )

    print(f"[INFO] TSV report saved to: {output_path}")
    return output_path


def format_pretty_report() -> str:
    """
    Build the full human-readable profiling report as a string:
    1. Chronological hierarchical breakdown by Stage & Step (duration, % time, Peak RAM, Spike, Net Δ)
    2. Detailed memory table sorted by peak RAM (descending)
    3. Executive Hardware Footprint summary (end-to-end time, peak RAM, host specs, RAM requirement)
    """
    profiles = MemoryProfiler.get_profiles()
    if not profiles:
        return ""

    lines: List[str] = []
    summary = get_profiling_summary()
    total_wall = summary.get('total_duration', 0.0) or _compute_total_wall_seconds(profiles)

    # 1. Chronological hierarchical breakdown (Stage -> Sub-step)
    has_hierarchy = any(_safe_int_attr(p, "start_order", 0) > 0 for p in profiles)
    if has_hierarchy:
        chrono = sorted(profiles, key=lambda p: _safe_int_attr(p, "start_order", 0))
        lines.append("\nEXECUTION BREAKDOWN (chronological by stage & step)")
        name_col_width = max(
            max(len(p.function_name) + _safe_int_attr(p, "depth", 0) * 3 for p in chrono),
            34,
        )
        lines.append(
            f"{'Stage / Step':<{name_col_width}} "
            f"{'Duration':>10} "
            f"{'% Time':>7} "
            f"{'CPU (s)':>9} "
            f"{'CPU (%)':>8} "
            f"{'Avg Cores':>9} "
            f"{'Peak RAM':>11} "
            f"{'Spike (+MB)':>12} "
            f"{'Net Δ (MB)':>11} "
            f"{'Shapes'}"
        )
        for p in chrono:
            depth = _safe_int_attr(p, "depth", 0)
            prefix = ("  " * (depth - 1) + "└─ ") if depth > 0 else ""
            label = f"{prefix}{p.function_name}"
            pct = (p.duration_seconds / total_wall * 100.0) if total_wall > 0 else 0.0
            cpu_s = _safe_float_attr(p, "cpu_time_s", 0.0)
            cpu_pct = _safe_float_attr(p, "cpu_percent", 0.0)
            avg_cores = _safe_float_attr(p, "avg_cores_used", 0.0)
            peak_gb = p.peak_mb / 1024.0
            peak_str = f"{peak_gb:.2f} GB" if p.peak_mb >= 1024.0 else f"{p.peak_mb:.1f} MB"
            spike_mb = _safe_float_attr(p, "peak_delta_mb", 0.0)
            shapes = ""
            if p.input_shapes or p.output_shapes:
                shapes = f"{p.input_shapes} -> {p.output_shapes}".strip(" ->")
            lines.append(
                f"{label:<{name_col_width}} "
                f"{_format_duration(p.duration_seconds):>10} "
                f"{pct:>6.1f}% "
                f"{cpu_s:>9.2f} "
                f"{cpu_pct:>7.1f}% "
                f"{avg_cores:>9.2f} "
                f"{peak_str:>11} "
                f"{f'+{spike_mb:.1f}':>12} "
                f"{p.diff_from_baseline_mb:>+11.1f} "
                f"{shapes}"
            )

    # 2. Classic table sorted by peak memory descending
    sorted_profiles = sorted(profiles, key=lambda p: p.peak_mb, reverse=True)

    max_func_len = max(len(p.function_name) for p in sorted_profiles)
    max_module_len = max(len(p.module_name) for p in sorted_profiles)
    max_input_len = max(len(p.input_shapes) for p in sorted_profiles) if any(p.input_shapes for p in sorted_profiles) else 0
    max_output_len = max(len(p.output_shapes) for p in sorted_profiles) if any(p.output_shapes for p in sorted_profiles) else 0

    func_width = max(max_func_len, 30)
    module_width = max(max_module_len, 25)
    input_width = max(max_input_len, 12)
    output_width = max(max_output_len, 12)

    lines.append("\nMEMORY PROFILING RESULTS (sorted by peak RAM ↓)")
    lines.append(
        f"{'Function':<{func_width}} "
        f"{'Module':<{module_width}} "
        f"{'Timestamp':<19} "
        f"{'Duration':>10} "
        f"{'CPU (s)':>9} "
        f"{'CPU (%)':>8} "
        f"{'Avg Cores':>9} "
        f"{'Peak MB':>10} "
        f"{'Diff MB':>10} "
        f"{'Proc MB':>10} "
        f"{'Sys Avail':>10} "
        f"{'Input Shapes':<{input_width}} "
        f"{'Output Shapes':<{output_width}}"
    )

    for p in sorted_profiles:
        cpu_s = _safe_float_attr(p, "cpu_time_s", 0.0)
        cpu_pct = _safe_float_attr(p, "cpu_percent", 0.0)
        avg_cores = _safe_float_attr(p, "avg_cores_used", 0.0)
        lines.append(
            f"{p.function_name:<{func_width}} "
            f"{p.module_name:<{module_width}} "
            f"{p.timestamp:<19} "
            f"{p.duration_seconds:>10.2f}s "
            f"{cpu_s:>9.2f} "
            f"{cpu_pct:>7.1f}% "
            f"{avg_cores:>9.2f} "
            f"{p.peak_mb:>10.2f} "
            f"{p.diff_from_baseline_mb:>10.2f} "
            f"{p.process_total_mb:>10.2f} "
            f"{p.system_available_mb:>10.2f} "
            f"{p.input_shapes:<{input_width}} "
            f"{p.output_shapes:<{output_width}}"
        )

    # 3. Executive Hardware Footprint Summary
    max_peak_mb = summary['max_peak_mb']
    max_peak_gb = summary.get('max_peak_gb', round(max_peak_mb / 1024.0, 2))
    min_ram_gb = summary.get('min_ram_gb')
    rec_ram_gb = summary.get('recommended_ram_gb')
    if min_ram_gb is None or rec_ram_gb is None:
        min_ram_gb, rec_ram_gb = recommend_system_ram_gb(max_peak_mb)

    lines.append("\nSUMMARY / HARDWARE FOOTPRINT:")
    lines.append(f"  Total functions profiled: {summary['total_functions']}")
    lines.append(f"  Total execution time: {summary['total_duration']:.2f}s ({_format_duration(summary['total_duration'])})")
    if 'total_cpu_time_s' in summary:
        lines.append(
            f"  Total CPU time: {summary['total_cpu_time_s']:.2f}s "
            f"(avg {summary.get('avg_cpu_percent', 0.0):.1f}% | "
            f"{summary.get('avg_cores_used', 0.0):.2f} cores)"
        )
    lines.append(f"  Maximum peak memory: {max_peak_mb:.2f} MB ({max_peak_gb:.2f} GB)")
    if 'os_high_water_mark_mb' in summary:
        hwm_mb = summary['os_high_water_mark_mb']
        lines.append(f"  OS process high-water mark (ru_maxrss): {hwm_mb:.2f} MB ({hwm_mb / 1024.0:.2f} GB)")
    if 'host_ram_gb' in summary and 'host_cpu_cores' in summary:
        lines.append(f"  Host environment: {summary['host_cpu_cores']} logical CPUs | {summary['host_ram_gb']:.2f} GB total RAM")
    lines.append(
        f"  Hardware guidance: minimum {min_ram_gb} GB RAM | recommended {rec_ram_gb} GB RAM"
    )
    subproc_seen = [
        f"{fn} ({_SUBPROCESS_STEP_BINARIES[fn]})"
        for fn in _SUBPROCESS_STEP_BINARIES
        if any(p.function_name == fn for p in profiles)
    ]
    if subproc_seen:
        lines.append(
            "  Subprocess steps (CPU & RSS include child binaries): "
            + ", ".join(subproc_seen)
            + "; all other steps are in-process Python/Polars/NumPy."
        )
    lines.append("")

    return "\n".join(lines)


def generate_text_report(output_path: Path) -> Path:
    """
    Save the human-readable hierarchical and Hardware Footprint report to a .txt file.

    Args:
        output_path: Destination .txt path

    Returns:
        Path to created report file

    Raises:
        ValueError: If no profiling data available
    """
    report_text = format_pretty_report()
    if not report_text:
        raise ValueError("No profiling data available. Did you call MemoryProfiler.enable()?")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    print(f"[INFO] Human-readable profile report saved to: {output_path}")
    return output_path


def print_pretty_table():
    """
    Print a human-readable profiling report to terminal:
    1. Chronological hierarchical breakdown by Stage & Step
    2. Top memory table sorted by peak RAM (descending)
    3. Executive Hardware Footprint summary and threshold warnings
    """
    profiles = MemoryProfiler.get_profiles()

    if not profiles:
        print("[WARNING] No profiling data to display")
        return

    print(format_pretty_report())

    sorted_profiles = sorted(profiles, key=lambda p: p.peak_mb, reverse=True)
    print_warnings(sorted_profiles)


def get_top_consumers(n: int = 5) -> List:
    """
    Get top N memory-consuming functions.

    Args:
        n: Number of top consumers to return

    Returns:
        List of FunctionProfile objects sorted by peak memory
    """
    profiles = MemoryProfiler.get_profiles()
    sorted_profiles = sorted(profiles, key=lambda p: p.peak_mb, reverse=True)
    return sorted_profiles[:n]


def print_top_consumers(n: int = 5):
    """
    Print top N memory consumers to terminal.

    Args:
        n: Number of top consumers to display
    """
    top = get_top_consumers(n)

    if not top:
        print("[WARNING] No profiling data available")
        return

    print(f"\nTop {len(top)} Memory Consumers:")
    for i, p in enumerate(top, 1):
        print(f"{i}. {p.function_name}")
        print(f"   Peak: {p.peak_mb:.2f} MB ({p.peak_mb / 1024.0:.2f} GB) | Duration: {_format_duration(p.duration_seconds)}")
        if p.input_shapes:
            print(f"   Input shapes: {p.input_shapes}")
    print()


# ---------------------------------------------------------------------
# Functions moved from profile_config.py for better Separation of Concerns
# ---------------------------------------------------------------------

def get_warnings(profiles: Sequence[Any]) -> List[Tuple[Any, str]]:
    """
    Get list of profiles that exceeded warning thresholds.

    Args:
        profiles: List of FunctionProfile objects

    Returns:
        List of (profile, warning_type) tuples
        warning_type: 'memory', 'duration', or 'both'
    """
    config = get_config()
    warnings = []

    for profile in profiles:
        warning_type = []

        if config.is_memory_warning(profile.peak_mb):
            warning_type.append('memory')

        if config.is_duration_warning(profile.duration_seconds):
            warning_type.append('duration')

        if warning_type:
            warnings.append((profile, ' & '.join(warning_type)))

    return warnings


def print_warnings(profiles: List[FunctionProfile]):
    """
    Print warnings for profiles exceeding thresholds.

    Args:
        profiles: List of FunctionProfile objects
    """
    config = get_config()
    warnings = get_warnings(profiles)

    if not warnings:
        return

    print("\nWARNING: Functions exceeding thresholds")

    for profile, warning_type in warnings:
        print(f"\n{profile.function_name} ({profile.module_name})")

        if 'memory' in warning_type:
            print(f"  ⚠ Memory: {profile.peak_mb:.2f} MB "
                  f"(threshold: {config.memory_threshold_mb:.2f} MB)")

        if 'duration' in warning_type:
            print(f"  ⚠ Duration: {profile.duration_seconds:.2f}s "
                  f"(threshold: {config.duration_threshold_s:.2f}s)")

    print()