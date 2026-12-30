"""Common helpers for PGPTracker benchmark and validation scripts."""

from __future__ import annotations

import inspect
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set


def validate_callable_signature(
    func: Callable[..., Any],
    *,
    required_params: Iterable[str] = (),
    provided_kwargs: Optional[Mapping[str, Any]] = None,
) -> inspect.Signature:
    """
    Inspect a callable's signature before invoking it in benchmark/validation
    scripts so renamed or removed fields fail fast with a clear message.

    Args:
        func: Target function, method, or dataclass/class constructor.
        required_params: Parameter names that must be accepted by ``func``.
        provided_kwargs: Optional keyword argument mapping to verify against
            ``func``'s accepted parameters (unless ``**kwargs`` is present).

    Returns:
        The inspected ``inspect.Signature`` object.

    Raises:
        TypeError: If any required parameter is absent or any provided keyword
            argument is not accepted by ``func``.
    """
    sig = inspect.signature(func)
    params = sig.parameters
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    accepted: Set[str] = {
        name
        for name, p in params.items()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }

    missing_required = [name for name in required_params if name not in accepted]
    if missing_required and not has_var_keyword:
        qualname = getattr(func, "__qualname__", repr(func))
        raise TypeError(
            f"Signature mismatch for {qualname}: missing expected parameter(s) "
            f"{missing_required}. Accepted parameters: {sorted(accepted)}."
        )

    if provided_kwargs is not None and not has_var_keyword:
        unexpected = [k for k in provided_kwargs.keys() if k not in accepted]
        if unexpected:
            qualname = getattr(func, "__qualname__", repr(func))
            raise TypeError(
                f"Signature mismatch for {qualname}: unexpected keyword argument(s) "
                f"{unexpected}. Accepted parameters: {sorted(accepted)}."
            )

    return sig


def safe_call(
    func: Callable[..., Any],
    *args: Any,
    required_params: Iterable[str] = (),
    **kwargs: Any,
) -> Any:
    """Validate keyword arguments against ``func`` via ``inspect.signature`` and call it."""
    validate_callable_signature(
        func,
        required_params=required_params,
        provided_kwargs=kwargs,
    )
    return func(*args, **kwargs)


def ensure_disk_tmpdir(base_dir: Optional[Path] = None) -> Path:
    """Ensure a disk-backed temporary directory exists and return its resolved path."""
    target = Path(base_dir) if base_dir is not None else Path.home() / "tmp_work"
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def build_bench_env(
    *,
    tmp_dir: Optional[Path] = None,
    extra_bin_dirs: Sequence[Path] = (),
) -> Dict[str, str]:
    """Return a clean subprocess environment with disk-backed TMPDIR/TEMP/TMP."""
    env = os.environ.copy()
    disk_tmp = ensure_disk_tmpdir(tmp_dir)
    env["TMPDIR"] = str(disk_tmp)
    env["TEMP"] = str(disk_tmp)
    env["TMP"] = str(disk_tmp)
    if extra_bin_dirs:
        prefix = os.pathsep.join(str(Path(p)) for p in extra_bin_dirs)
        env["PATH"] = f"{prefix}{os.pathsep}{env.get('PATH', '')}"
    return env


def get_git_short_commit(repo_dir: Optional[Path] = None) -> str:
    """Return the short git commit hash for ``repo_dir`` (or current working directory)."""
    cmd = ["git"]
    if repo_dir is not None:
        cmd.extend(["-C", str(repo_dir)])
    cmd.extend(["rev-parse", "--short", "HEAD"])
    return subprocess.check_output(cmd, text=True).strip()


def format_profiler_tsv_markdown(tsv_path: Path) -> str:
    """
    Format a PGPTracker ``profile_report_*.tsv`` file into a Markdown table
    with Wall Time (s), % Time, Peak RSS, CPU Time (s), and CPU% / Avg Cores.
    """
    import csv

    rows: List[Dict[str, str]] = []
    with open(tsv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append(row)

    lines = [
        "| Step | Wall Time (s) | % Time | Peak RSS (MB) | CPU Time (s) | CPU % / Avg Cores |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        fn = r.get("function") or r.get("Function") or r.get("step") or ""
        wall = r.get("duration_s") or r.get("wall_time_s") or r.get("Duration(s)") or "0"
        pct = r.get("percent_time") or r.get("pct_time") or r.get("%Time") or ""
        rss = r.get("peak_mb") or r.get("Peak_MB") or r.get("peak_rss_mb") or "0"
        cpu_s = r.get("cpu_time_s") or r.get("CPU_Time(s)") or "0"
        cpu_pct = r.get("cpu_percent") or r.get("CPU%") or "0"
        cores = r.get("avg_cores") or r.get("Avg_Cores") or "0"
        lines.append(
            f"| `{fn}` | {wall} | {pct} | {rss} | {cpu_s} | {cpu_pct}% / {cores} |"
        )
    return "\n".join(lines)
