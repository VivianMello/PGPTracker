"""
Execution environment manager for PGPTracker.

Supports PATH-first binary discovery (for native, Docker, Singularity, and
Nextflow DSL2 execution) with optional explicit conda fallback, plus TMPDIR
propagation and psutil available/total RAM detection.
"""

from datetime import date
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

import psutil

# Legacy conda environment mapping (used only when conda fallback is invoked)
ENV_MAP = {
    "qiime": "qiime2-amplicon-2025.10",
    "phylo": "pgptracker-phylo",
    "Picrust2": "picrust2",
    "PGPTracker": "pgptracker",
}


def detect_available_cores() -> int:
    return psutil.cpu_count(logical=True) or 1


def detect_available_memory(use_available: bool = True) -> float:
    """
    Detects system memory in GiB (cross-platform).

    Args:
        use_available: When True (default), returns ``psutil.virtual_memory().available``
            so resource planning reflects usable RAM rather than total installed RAM.
            Pass ``False`` to query total physical memory.
    """
    mem = psutil.virtual_memory()
    raw_bytes = mem.available if use_available else mem.total
    return round(raw_bytes / (1024 * 1024 * 1024), 2)


def format_subprocess_error(
    tool_name: str,
    exc: subprocess.CalledProcessError,
    max_chars: int = 2000,
) -> str:
    """Format a concise subprocess failure message including captured stderr/stdout."""
    detail = ((exc.stderr or "").strip() or (exc.stdout or "").strip() or "(no stderr/stdout captured)")
    if len(detail) > max_chars:
        detail = "..." + detail[-max_chars:]
    return f"{tool_name} failed with exit code {exc.returncode}: {detail}"


def build_subprocess_env(
    tmp_dir: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Build a subprocess environment dictionary that propagates ``TMPDIR``,
    ``TEMP``, and ``TMP`` consistently.
    """
    env = os.environ.copy()
    if tmp_dir is not None:
        tmp_str = str(Path(tmp_dir).expanduser().resolve())
        env["TMPDIR"] = tmp_str
        env["TEMP"] = tmp_str
        env["TMP"] = tmp_str
    elif env.get("TMPDIR"):
        env.setdefault("TEMP", env["TMPDIR"])
        env.setdefault("TMP", env["TMPDIR"])
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def find_executable(
    binary: str,
    conda_env: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Discover an external executable using PATH-first lookup (``shutil.which``).

    Conda is NEVER consulted unless ``conda_env`` is explicitly specified by
    the caller (e.g., via ``--conda-env``).

    Returns:
        Tuple of ``(executable_path_or_name, execution_mode)`` where
        ``execution_mode`` is ``"path_first"`` or ``"conda:<env>"``.

    Raises:
        FileNotFoundError: If binary is not on PATH and no ``conda_env`` was configured.
    """
    found = shutil.which(binary)
    if found:
        return found, "path_first"

    if conda_env:
        if not check_conda_available():
            raise RuntimeError(
                f"Executable '{binary}' was not found on PATH and conda fallback "
                f"(--conda-env {conda_env}) was requested, but 'conda' is unavailable."
            )
        return binary, f"conda:{conda_env}"

    raise FileNotFoundError(
        f"Required executable '{binary}' not found on PATH. "
        f"Install '{binary}' on your PATH (recommended for native/container/Nextflow runs) "
        "or explicitly specify --conda-env <env_name> to enable conda fallback."
    )


def run_tool_command(
    cmd: List[str],
    *,
    cwd: Optional[Path] = None,
    capture_output: bool = False,
    check: bool = True,
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    """
    Execute an external binary using PATH-first discovery.

    Conda is never called unless ``conda_env`` is explicitly provided and the
    binary is absent from ``PATH``. Always propagates ``TMPDIR``/``TEMP``/``TMP``.
    """
    if not cmd:
        raise ValueError("Command list must not be empty.")

    resolved_bin, mode = find_executable(cmd[0], conda_env=conda_env)
    if mode == "path_first":
        full_cmd = [resolved_bin, *cmd[1:]]
    else:
        env_name = mode.split(":", 1)[1]
        full_cmd = ["conda", "run", "-n", env_name, *cmd]

    env = build_subprocess_env(tmp_dir=tmp_dir, extra_env=extra_env)
    result = subprocess.run(
        full_cmd,
        cwd=cwd,
        env=env,
        capture_output=capture_output,
        text=True,
        check=False,
    )

    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            full_cmd,
            result.stdout,
            result.stderr,
        )

    return result


def check_conda_available() -> bool:
    """
    Checks if conda is available in the system.

    Returns:
        bool: True if conda is available, False otherwise.
    """
    try:
        result = subprocess.run(
            ["conda", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


@lru_cache(typed=True)
def check_environment_exists(env_name: str) -> bool:
    """
    Checks if a conda environment exists.

    Args:
        env_name: Name of conda environment.

    Returns:
        bool: True if environment exists, False otherwise.
    """
    try:
        result = subprocess.run(
            ["conda", "env", "list"],
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode == 0:
            environments = [line.split()[0] for line in result.stdout.splitlines() if line]
            return env_name in environments
        return False

    except FileNotFoundError:
        return False


def validate_environment(tool: str) -> str:
    """
    Validates that required environment exists for a tool.

    Args:
        tool: Tool name ('qiime', 'Picrust2', or 'PGPTracker').

    Returns:
        str: Name of the conda environment.

    Raises:
        RuntimeError: If conda is not available or environment doesn't exist.
    """
    if not check_conda_available():
        raise RuntimeError(
            "Conda is not available. PGPTracker requires conda to manage environments.\n"
            "Please install Miniconda or Anaconda: https://docs.conda.io/en/latest/miniconda.html"
        )

    if tool not in ENV_MAP:
        raise ValueError(f"Unknown tool: {tool}. Valid options: {list(ENV_MAP.keys())}")

    env_name = ENV_MAP[tool]

    if not check_environment_exists(env_name):
        raise RuntimeError(
            f"Required conda environment '{env_name}' not found.\n"
            f"Please create the environment before running PGPTracker.\n"
            f"See installation instructions in README.md"
        )

    return env_name


def run_command(
    tool: str,
    cmd: List[str],
    cwd: Optional[Path] = None,
    capture_output: bool = False,
    check: bool = True,
    tmp_dir: Optional[Path] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    """
    Runs a command in the configured conda environment, propagating TMPDIR.

    Retained for backward compatibility with QIIME2 and legacy wrappers.
    New inference modules should use ``run_tool_command`` (PATH-first).
    """
    env_name = validate_environment(tool)
    full_cmd = ["conda", "run", "-n", env_name, *cmd]
    env = build_subprocess_env(tmp_dir=tmp_dir, extra_env=extra_env)

    result = subprocess.run(
        full_cmd,
        cwd=cwd,
        env=env,
        capture_output=capture_output,
        text=True,
        check=False,
    )

    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            full_cmd,
            result.stdout,
            result.stderr,
        )

    return result


def get_output_dir(args_output: Optional[str]) -> Path:
    """
    Gets the validated output directory Path based on user input.
    Defaults to 'results/run_YYYY-MM-DD' if not provided.
    """
    if args_output:
        return Path(args_output)
    return Path(f"results/run_{date.today():%d-%m-%Y}")


def get_threads(args_threads: Optional[int]) -> int:
    """
    Gets the number of threads to use, auto-detecting if not specified.
    """
    return args_threads or detect_available_cores()
