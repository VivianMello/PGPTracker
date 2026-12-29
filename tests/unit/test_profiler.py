#!/usr/bin/env python3
"""
Unit and integration tests for the PGPTracker profiling utilities.

This test suite covers:
1.  ProfilerConfig: Module filtering (include/exclude) and validation.
2.  MemoryProfiler: Enable/disable lifecycle, daemon RSS sampler, child aggregation,
    scoped per-function peak tracking, exception safety, and summary generation.
3.  Real native memory capture: Verifies transient NumPy/Polars allocations are captured
    without tracemalloc overhead.
4.  Critical Logic: Verifies that LazyFrames are NOT collected.
5.  ProfileReporter: TSV generation, pretty table printing, and warning logic.

Run with: pytest tests/unit/test_profiler.py -v
"""

import contextlib
import gc
from io import StringIO
import subprocess
import sys
import textwrap
import time
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import psutil
import pytest

from pgptracker.utils.profiling_tools.profile_config import (
    ProfilerConfig,
    get_config,
    set_config,
    use_preset,
)
from pgptracker.utils.profiling_tools.profile_reporter import (
    generate_tsv_report,
    get_warnings,
    print_pretty_table,
    print_top_consumers,
)
from pgptracker.utils.profiling_tools.profiler import (
    BYTES_PER_MB,
    FunctionProfile,
    MemoryProfiler,
    _extract_shapes,
    get_profiling_summary,
    profile_memory,
)


# --- Test Functions ---

@profile_memory
def dummy_function(df, lf):
    """A dummy function to profile."""
    pass


@profile_memory
def specific_module_func():
    """A dummy function to test module filtering."""
    pass


# Simulate this function living in a specific analysis module
specific_module_func.__module__ = "pgptracker.analysis.test"
specific_module_func.__wrapped__.__module__ = "pgptracker.analysis.test"


# --- Fixtures ---

@pytest.fixture(autouse=True)
def setup_profiler():
    """
    Fixture to set up and tear down the profiler for each test.
    Ensures tests are isolated and no daemon thread leaks across tests.
    """
    MemoryProfiler.disable()
    MemoryProfiler.clear_profiles()
    set_config(ProfilerConfig(enabled=True))
    MemoryProfiler.enable(sample_interval_s=0.01)

    yield

    MemoryProfiler.disable()
    MemoryProfiler.clear_profiles()
    set_config(ProfilerConfig())


# --- Test Cases ---

class TestProfilerConfig:
    """Tests for profile_config.py"""

    def test_config_validation(self):
        """Test that invalid config values raise errors."""
        with pytest.raises(ValueError):
            ProfilerConfig(memory_threshold_mb=-10)
        with pytest.raises(ValueError):
            ProfilerConfig(duration_threshold_s=0)

    @pytest.mark.parametrize("include, exclude, module, expected", [
        (None, None, "pgptracker.analysis", True),  # Default: profile all
        (None, {"pgptracker.analysis"}, "pgptracker.analysis.stratify", False),  # Exclude
        ({"pgptracker.analysis"}, None, "pgptracker.analysis.stratify", True),  # Include
        ({"pgptracker.analysis"}, None, "pgptracker.utils", False),  # Not in include list
        (None, {"pgptracker.utils"}, "pgptracker.analysis", True),  # Not in exclude list
    ])
    def test_should_profile_module(self, include, exclude, module, expected):
        """Test the include/exclude logic for modules."""
        config = ProfilerConfig(
            include_modules=set(include) if include else None,
            exclude_modules=set(exclude) if exclude else set(),
        )
        assert config.should_profile_module(module) == expected

    def test_use_preset(self):
        """Test applying a preset configuration."""
        set_config(ProfilerConfig())  # Reset
        use_preset('debug')
        config = get_config()
        assert config.memory_threshold_mb == 1000.0
        assert config.show_top_n == 10

        use_preset('minimal')
        config = get_config()
        assert config.track_dataframe_shapes is False
        assert config.show_pretty_table is False

    def test_use_invalid_preset(self):
        """Test that an invalid preset name raises an error."""
        with pytest.raises(ValueError, match="Invalid preset"):
            use_preset('nonexistent_preset')


class TestMemoryProfiler:
    """Tests for profiler.py (psutil daemon RSS sampler)."""

    def test_enable_disable_daemon_thread_lifecycle(self):
        """Enabling starts the daemon sampler thread; disabling joins and clears it."""
        assert MemoryProfiler.is_enabled() is True
        thread = MemoryProfiler._sampler_thread
        assert thread is not None
        assert thread.is_alive()
        assert thread.daemon is True

        MemoryProfiler.disable()
        assert MemoryProfiler.is_enabled() is False
        assert MemoryProfiler._sampler_thread is None
        assert not thread.is_alive()

    def test_invalid_sample_interval_raises(self):
        """Non-positive sampling intervals must raise ValueError."""
        MemoryProfiler.disable()
        with pytest.raises(ValueError, match="sample_interval_s must be positive"):
            MemoryProfiler.enable(sample_interval_s=0.0)

    def test_profile_memory_decorator(self):
        """Test that @profile_memory captures scoped peak, net delta, and exit RSS."""
        # Pause background sampler ticks during deterministic mock assertion
        MemoryProfiler._stop_event.set()
        if MemoryProfiler._sampler_thread is not None:
            MemoryProfiler._sampler_thread.join(timeout=1.0)

        with patch.object(
            MemoryProfiler,
            "_get_process_tree_rss_bytes",
            side_effect=[100 * BYTES_PER_MB, 140 * BYTES_PER_MB],
        ):
            dummy_function(None, None)

        profiles = MemoryProfiler.get_profiles()
        assert len(profiles) == 1

        p = profiles[0]
        assert p.function_name == "dummy_function"
        assert p.peak_mb == 140.0
        assert p.diff_from_baseline_mb == 40.0
        assert p.process_total_mb == 140.0

    def test_process_tree_rss_includes_children_and_skips_gone_children(self):
        """Verifies _get_process_tree_rss_bytes sums parent + recursive child RSS safely."""
        mock_child_alive = MagicMock()
        mock_child_alive.memory_info.return_value.rss = 50 * BYTES_PER_MB

        mock_child_gone = MagicMock()
        mock_child_gone.memory_info.side_effect = psutil.NoSuchProcess(pid=99999)

        mock_parent = MagicMock()
        mock_parent.memory_info.return_value.rss = 120 * BYTES_PER_MB
        mock_parent.children.return_value = [mock_child_alive, mock_child_gone]

        with patch("psutil.Process", return_value=mock_parent):
            total_bytes = MemoryProfiler._get_process_tree_rss_bytes()

        assert total_bytes == 170 * BYTES_PER_MB
        mock_parent.children.assert_called_once_with(recursive=True)

    def test_captures_real_native_numpy_and_polars_memory_peak(self):
        """
        Real integration test (no mocks) executed in a fresh Python subprocess so
        glibc RSS arena reuse from earlier tests cannot mask physical RSS growth.
        Verifies the daemon RSS sampler captures transient native NumPy + Polars
        allocations even when freed before return, and that subsequent lightweight
        calls do NOT inherit the previous peak.
        """
        script = textwrap.dedent(
            """
            import gc
            import time
            import numpy as np
            import polars as pl
            from pgptracker.utils.profiling_tools.profile_config import ProfilerConfig, set_config
            from pgptracker.utils.profiling_tools.profiler import (
                BYTES_PER_MB,
                MemoryProfiler,
                profile_memory,
            )

            MemoryProfiler.disable()
            MemoryProfiler.clear_profiles()
            set_config(ProfilerConfig(enabled=True))
            MemoryProfiler.enable(sample_interval_s=0.01)

            @profile_memory
            def allocate_native_spike():
                arr = np.ones((6_000_000,), dtype=np.float64)
                df = pl.DataFrame({"x": arr})
                time.sleep(0.08)
                n_rows = df.height
                del df, arr
                gc.collect()
                time.sleep(0.03)
                return n_rows

            @profile_memory
            def tiny_helper():
                return 42

            try:
                baseline_rss_mb = MemoryProfiler._get_process_tree_rss_bytes() / BYTES_PER_MB
                assert allocate_native_spike() == 6_000_000
                assert tiny_helper() == 42

                profiles = MemoryProfiler.get_profiles()
                assert len(profiles) == 2, f"Expected 2 profiles, got {len(profiles)}"

                spike_prof, tiny_prof = profiles[0], profiles[1]
                assert spike_prof.function_name == "allocate_native_spike"
                assert spike_prof.peak_mb >= baseline_rss_mb + 25.0, (
                    f"Expected peak >= {baseline_rss_mb + 25.0:.2f} MB, got {spike_prof.peak_mb:.2f} MB "
                    f"(baseline={baseline_rss_mb:.2f} MB)"
                )
                assert spike_prof.duration_seconds >= 0.08, (
                    f"Expected duration >= 0.08s, got {spike_prof.duration_seconds}"
                )
                assert tiny_prof.function_name == "tiny_helper"
                assert tiny_prof.peak_mb <= spike_prof.peak_mb, (
                    f"tiny_helper peak ({tiny_prof.peak_mb}) exceeded spike ({spike_prof.peak_mb})"
                )
            finally:
                MemoryProfiler.disable()
                MemoryProfiler.clear_profiles()
            """
        )

        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, (
            f"Subprocess RSS peak test failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    def test_nested_scopes_and_exception_cleanup(self):
        """Verifies nested @profile_memory scopes and clean scope removal on exception."""
        @profile_memory
        def inner_ok():
            arr = np.ones((2_000_000,), dtype=np.float64)
            time.sleep(0.04)
            return float(arr[0])

        @profile_memory
        def outer_ok():
            return inner_ok()

        @profile_memory
        def failing_func():
            raise RuntimeError("boom")

        assert outer_ok() == 1.0
        profiles = MemoryProfiler.get_profiles()
        assert [p.function_name for p in profiles] == ["inner_ok", "outer_ok"]
        # Outer scope must be at least as high as inner scope
        assert profiles[1].peak_mb >= profiles[0].peak_mb - 1.0

        with pytest.raises(RuntimeError, match="boom"):
            failing_func()

        # Active scopes must be empty after exception
        assert len(MemoryProfiler._active_scopes) == 0

    def test_profiler_disabled(self):
        """Test that no profiles are collected when the profiler is disabled."""
        MemoryProfiler.disable()
        dummy_function(None, None)
        assert len(MemoryProfiler.get_profiles()) == 0

    def test_profiler_respects_exclude_config(self):
        """Test that the decorator skips functions from excluded modules."""
        config = ProfilerConfig(enabled=True, exclude_modules={"pgptracker.analysis"})
        set_config(config)

        specific_module_func()

        assert len(MemoryProfiler.get_profiles()) == 0

    def test_profiler_respects_include_config(self):
        """Test that the decorator skips functions not in the include list."""
        config = ProfilerConfig(enabled=True, include_modules={"pgptracker.utils"})
        set_config(config)

        specific_module_func()

        assert len(MemoryProfiler.get_profiles()) == 0

    def test_critical_extract_shapes_no_collect(self):
        """
        CRITICAL: Ensure _extract_shapes NEVER calls .collect() on a LazyFrame.
        """
        mock_df = MagicMock(spec=pl.DataFrame)
        mock_df.height = 100
        mock_df.width = 10

        mock_lf = MagicMock(spec=pl.LazyFrame)

        result = _extract_shapes((mock_df, mock_lf), {})
        assert result == "100×10, LazyFrame"

        result = _extract_shapes((), {"key_df": mock_df, "key_lf": mock_lf})
        assert result == "100×10, LazyFrame"

        mock_lf.collect.assert_not_called()

    def test_get_profiling_summary(self):
        """Test summary generation including max_peak_mb and os_high_water_mark_mb."""
        MemoryProfiler._stop_event.set()
        if MemoryProfiler._sampler_thread is not None:
            MemoryProfiler._sampler_thread.join(timeout=1.0)

        with patch.object(
            MemoryProfiler,
            "_get_process_tree_rss_bytes",
            side_effect=[
                10 * BYTES_PER_MB, 20 * BYTES_PER_MB,  # Call 1 -> peak 20 MB
                20 * BYTES_PER_MB, 50 * BYTES_PER_MB,  # Call 2 -> peak 50 MB
            ],
        ):
            dummy_function(None, None)
            dummy_function(None, None)

        summary = get_profiling_summary()
        assert summary['total_functions'] == 2
        assert summary['max_peak_mb'] == 50.0
        assert summary['os_high_water_mark_mb'] > 0.0

    def test_get_profiling_summary_no_data(self):
        """Test summary when no profiles are collected."""
        MemoryProfiler.clear_profiles()
        summary = get_profiling_summary()
        assert summary['total_functions'] == 0
        assert summary['max_peak_mb'] == 0.0
        assert summary['os_high_water_mark_mb'] == 0.0


class TestProfileReporter:
    """Tests for profile_reporter.py"""

    def test_generate_tsv_report(self, tmp_path):
        """Test that a TSV report is correctly generated."""
        dummy_function(None, None)

        output_file = tmp_path / "test_report.tsv"
        generate_tsv_report(output_file)

        assert output_file.exists()
        content = output_file.read_text()

        assert "function\tmodule\ttimestamp" in content  # Header
        assert "dummy_function" in content  # Data
        assert "avg_mb" not in content  # Ensure old column is gone

    def test_generate_tsv_report_no_data(self, tmp_path):
        """Test that report generation fails if no profiles exist."""
        MemoryProfiler.clear_profiles()
        output_file = tmp_path / "test_report.tsv"

        with pytest.raises(ValueError, match="No profiling data available"):
            generate_tsv_report(output_file)

    def test_print_pretty_table(self):
        """Test that the pretty table prints hierarchical breakdown, % Time, ru_maxrss, and RAM guidance."""
        dummy_function(None, None)

        f = StringIO()
        with contextlib.redirect_stdout(f):
            print_pretty_table()

        output = f.getvalue()
        assert "EXECUTION BREAKDOWN" in output
        assert "% Time" in output
        assert "MEMORY PROFILING RESULTS" in output
        assert "SUMMARY / HARDWARE FOOTPRINT:" in output
        assert "dummy_function" in output
        assert "OS process high-water mark (ru_maxrss):" in output
        assert "Hardware guidance:" in output
        assert "Avg MB" not in output

    def test_generate_text_report_and_tsv_columns(self, tmp_path):
        """Verifies generate_text_report writes human-readable breakdown and TSV includes pct_total_time."""
        from pgptracker.utils.profiling_tools.profile_reporter import generate_text_report

        dummy_function(None, None)
        tsv_path = generate_tsv_report(tmp_path / "profile.tsv")
        txt_path = generate_text_report(tmp_path / "profile.txt")

        tsv_header = tsv_path.read_text().splitlines()[0]
        assert "pct_total_time" in tsv_header
        assert "peak_gb" in tsv_header
        assert "peak_delta_mb" in tsv_header
        assert "depth" in tsv_header

        txt_content = txt_path.read_text()
        assert "EXECUTION BREAKDOWN" in txt_content
        assert "SUMMARY / HARDWARE FOOTPRINT:" in txt_content
        assert "Hardware guidance:" in txt_content

    def test_nested_summary_does_not_double_count_duration_and_recommends_ram(self):
        """Verifies top-level duration avoids double-counting, RAM sizing, and pre-flight estimator."""
        from pgptracker.utils.profiling_tools.profiler import (
            estimate_resource_requirements,
            recommend_system_ram_gb,
        )

        @profile_memory
        def child_step():
            time.sleep(0.05)

        @profile_memory
        def parent_stage():
            child_step()

        parent_stage()
        summary = get_profiling_summary()
        profiles = MemoryProfiler.get_profiles()
        parent_prof = next(p for p in profiles if p.function_name == "parent_stage")
        child_prof = next(p for p in profiles if p.function_name == "child_step")

        assert parent_prof.depth == 0
        assert child_prof.depth == 1
        assert parent_prof.start_order < child_prof.start_order
        # total_duration must equal parent duration (not parent + child)
        assert summary["total_duration"] == pytest.approx(parent_prof.duration_seconds, abs=0.01)

        assert recommend_system_ram_gb(500.0) == (4, 4)
        assert recommend_system_ram_gb(3300.0) == (8, 8)
        assert recommend_system_ram_gb(6000.0) == (8, 16)
        assert recommend_system_ram_gb(12000.0) == (16, 32)

        est = estimate_resource_requirements(n_samples=66, n_features=26793, stratified=True, run_ml=True, n_jobs=2)
        assert est["estimated_peak_gb"] > 1.5
        assert est["min_ram_gb"] >= 4
        assert est["recommended_ram_gb"] >= est["min_ram_gb"]
        assert est["status"] in {"OK", "TIGHT", "INSUFFICIENT_RAM"}

        with pytest.raises(ValueError, match="positive integers"):
            estimate_resource_requirements(n_samples=0, n_features=10)

    def test_print_top_consumers(self):
        """Test that top consumers prints to stdout."""
        dummy_function(None, None)

        f = StringIO()
        with contextlib.redirect_stdout(f):
            print_top_consumers(n=5)

        output = f.getvalue()
        assert "Top 1 Memory Consumers" in output
        assert "dummy_function" in output

    def test_get_warnings(self):
        """Test the warning generation logic."""
        config = get_config()
        config.memory_threshold_mb = 10.0  # 10 MB
        config.duration_threshold_s = 1.0  # 1 Second
        set_config(config)

        p_ok = MagicMock(spec=FunctionProfile)
        p_ok.peak_mb = 5.0
        p_ok.duration_seconds = 0.5

        p_mem = MagicMock(spec=FunctionProfile)
        p_mem.peak_mb = 20.0
        p_mem.duration_seconds = 0.5

        p_time = MagicMock(spec=FunctionProfile)
        p_time.peak_mb = 5.0
        p_time.duration_seconds = 2.0

        p_both = MagicMock(spec=FunctionProfile)
        p_both.peak_mb = 20.0
        p_both.duration_seconds = 2.0

        profiles = [p_ok, p_mem, p_time, p_both]
        warnings = get_warnings(profiles)

        assert len(warnings) == 3
        assert warnings[0][0] == p_mem and warnings[0][1] == 'memory'
        assert warnings[1][0] == p_time and warnings[1][1] == 'duration'
        assert warnings[2][0] == p_both and warnings[2][1] == 'memory & duration'


class TestCpuProfiling:
    """Tests for per-call and summary CPU tracking (in-process + child subprocesses)."""

    def test_in_process_and_child_subprocess_cpu_capture(self, tmp_path):
        """Verifies real CPU time/percent capture for in-process and spawned child work."""
        from pgptracker.utils.profiling_tools.profile_reporter import generate_text_report

        @profile_memory
        def cpu_in_process():
            total = 0
            for i in range(600_000):
                total += (i * i) % 97
            return total

        @profile_memory
        def cpu_child_subprocess():
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "s = sum((i * i) % 97 for i in range(800_000)); print(s)",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            return int(proc.stdout.strip())

        @profile_memory
        def parent_with_nested_cpu():
            a = cpu_in_process()
            b = cpu_child_subprocess()
            return a + b

        res = parent_with_nested_cpu()
        assert res > 0

        profiles = MemoryProfiler.get_profiles()
        by_name = {p.function_name: p for p in profiles}
        in_p = by_name["cpu_in_process"]
        ch_p = by_name["cpu_child_subprocess"]
        par_p = by_name["parent_with_nested_cpu"]

        assert in_p.cpu_time_s > 0.0
        assert in_p.cpu_percent > 0.0
        assert in_p.avg_cores_used > 0.0
        assert ch_p.cpu_time_s > 0.0
        assert ch_p.cpu_percent > 0.0
        assert par_p.cpu_time_s >= in_p.cpu_time_s
        assert par_p.cpu_time_s >= ch_p.cpu_time_s

        # Summary must NOT double-count parent + children CPU time
        summary = get_profiling_summary()
        assert summary["total_cpu_time_s"] == pytest.approx(par_p.cpu_time_s, abs=0.02)
        assert summary["total_cpu_time_s"] < (par_p.cpu_time_s + in_p.cpu_time_s + ch_p.cpu_time_s)
        assert summary["avg_cpu_percent"] > 0.0
        assert summary["avg_cores_used"] > 0.0

        # Verify TSV and text reports expose new CPU columns
        tsv_path = generate_tsv_report(tmp_path / "cpu_profile.tsv")
        txt_path = generate_text_report(tmp_path / "cpu_profile.txt")

        header_cols = tsv_path.read_text(encoding="utf-8").splitlines()[0].split("\t")
        for col in ("cpu_user_s", "cpu_system_s", "cpu_time_s", "cpu_percent", "avg_cores_used"):
            assert col in header_cols

        txt = txt_path.read_text(encoding="utf-8")
        assert "CPU (s)" in txt
        assert "CPU (%)" in txt
        assert "Avg Cores" in txt
        assert "Total CPU time:" in txt

    def test_cpu_delta_handles_preexisting_live_reaped_and_jitter(self):
        """Unit test for _compute_cpu_delta edge cases without double-counting pre-existing workers."""
        from pgptracker.utils.profiling_tools.profiler import _CpuSnapshot

        # Worker (101, 1.0) existed before with 10.0u/2.0s and stayed alive (+0.5u/+0.1s).
        # Worker (102, 2.0) existed before with 5.0u/1.0s and was reaped during call after +0.4u/+0.2s.
        # Worker (103, 3.0) was spawned during call and is still alive (0.3u/0.05s).
        # Worker (104, 4.0) was spawned AND reaped during call (0.7u/0.15s).
        before = _CpuSnapshot(
            self_user=1.0,
            self_system=0.5,
            reaped_user=20.0,
            reaped_system=4.0,
            live_children={
                (101, 1.0): (10.0, 2.0),
                (102, 2.0): (5.0, 1.0),
            },
        )
        after = _CpuSnapshot(
            self_user=1.2,
            self_system=0.6,
            reaped_user=20.0 + (5.0 + 0.4) + 0.7,
            reaped_system=4.0 + (1.0 + 0.2) + 0.15,
            live_children={
                (101, 1.0): (10.5, 2.1),
                (103, 3.0): (0.3, 0.05),
            },
        )
        du, ds = MemoryProfiler._compute_cpu_delta(before, after)
        # Expected user: 0.2 (self) + 0.5 (101) + 0.3 (103) + 0.4 (102) + 0.7 (104) = 2.1
        # Expected sys:  0.1 (self) + 0.1 (101) + 0.05 (103) + 0.2 (102) + 0.15 (104) = 0.6
        assert du == pytest.approx(2.1, abs=1e-9)
        assert ds == pytest.approx(0.6, abs=1e-9)

        # Tiny negative jitter clamps cleanly to 0.0
        jitter_after = _CpuSnapshot(
            self_user=0.999,
            self_system=0.499,
            reaped_user=19.999,
            reaped_system=3.999,
            live_children={(101, 1.0): (9.999, 1.999)},
        )
        du_j, ds_j = MemoryProfiler._compute_cpu_delta(before, jitter_after)
        assert du_j == 0.0
        assert ds_j == 0.0


def test_format_duration_rounding_boundary():
    """Duration rounding near a minute boundary carries over instead of emitting '2m 60.0s'."""
    from pgptracker.utils.profiling_tools.profile_reporter import _format_duration

    assert _format_duration(179.98) == "3m 0.0s"
    assert _format_duration(3599.98) == "1h 0m 0.0s"
