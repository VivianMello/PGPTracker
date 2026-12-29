# AGENTS.md - PGPTracker

Repository: `VivianMello/PGPTracker` (contact: `vmellomasc@gmail.com`).
Stack: Python 3.10+ (CI on 3.12), Polars, NumPy, SciPy (`scipy.sparse`), Scikit-Learn, Streamlit + Plotly (port 8501), `psutil` profiler.

## Context & Token Economy
- Work as a single agent by default. Do not invoke `/teamwork` or `/swarm` unless explicitly requested.
- Read only `docs_drafts/PROJECT_STATE_BUGS_GENERAL.md` plus the matching stage state file (`PROJECT_STATE_STAGE1.md`, `PROJECT_STATE_STAGE2.md`, or `PROJECT_STATE_STAGE3.md`) and the exact files listed in the prompt. Do not scan the whole repository, re-read old chat transcripts, or re-hash untouched files.
- Reuse existing helpers (e.g., `scripts/bench/`) instead of rewriting ad-hoc scripts. Inspect function signatures (`inspect.signature`) or dataclass fields before calling internal code.
- Check silent commands (`curl -s`, redirected scripts) for HTTP status, line counts, and non-empty output.
- Skip redundant checks (already-deleted branches or confirmed folder names).

## Git, Scope & Safety
- Stay on the branch specified in the prompt. Never push directly to `main` or modify `feat/v1.5-release`.
- Never commit `validation_v15/`, `validation_v16/`, `docs_drafts/`, `docs_draft/`, `audit_datasets/`, `PROJECT_STATE*.md`, raw FASTQs, `.qza`, reference databases, or secrets/tokens.
- Do not edit `LICENSE` or the license classifier in `setup.py` without explicit confirmation.
- In visual, GUI, CLI-docs, or release-doc tasks, do not edit `src/pgptracker/stage1_processing/` or `src/pgptracker/stage2_analysis/`.
- For destructive or heavy actions (deleting branches, moving/trashing files, bulk FASTQ downloads), run a read-only dry-run first and stop for explicit confirmation.

## Architecture & Scientific Invariants
- Inference backend (`src/pgptracker/inference/`, `phylo16s_epang_pic` via `FunctionalInferenceBackend`) calls external binaries (`hmmalign`, `epa-ng`, `gappa`, `biom`) PATH-first via subprocess. Keep it clean-room (no copied PICRUSt2 code, docstrings, or helper names). Keep reference DBs outside the repo/wheel via `--db-dir` and `db_manifest.json` (SHA-256).
- Preserve exact math unless explicitly asked to change it: ASV-level stratification (multiply before taxon aggregation), raw edge lengths for NSTI vs `min_edge_length=1e-5` on `<= 0.0` only for weighted PIC, and `marker_copies == 0` warning without coercing `0 -> 1`.
- For statistical or biological math changes, verify beyond unit tests: conservation invariants (mass error `<= 1e-6`, CLR row sum `~0`, scale invariance), `scripts/bench/audit_oracle.py` (or a temporary standalone NumPy/SciPy/Pandas oracle in `~/tmp_work/logic_audit/` if not yet created), and edge cases (`n=1`, `NaN`, `"NA"`, zeros, duplicates, `np.float64(...)` serialization, regex `\b` vs `_`).
- Run targeted tests first, then `python3 -m pytest tests/unit -v` before committing code changes.

## Runtime, Memory & Profiler
- Before long runs, check `hostname && whoami && which pgptracker && git status --short && git branch --show-current && free -h && df -h / /tmp`. Confirm the `pgptracker` conda env is active.
- Export `TMPDIR="$HOME/tmp_work" TEMP="$HOME/tmp_work" TMP="$HOME/tmp_work"` and pass `--tmp-dir "$HOME/tmp_work"` to keep heavy intermediates off `tmpfs` `/tmp`. Keep swap delta at `0.0 MB`.
- Run long dataset jobs detached (`nohup nice -n 10`) with a memory watcher.
- Always run PGPTracker with `--profile production` and include a `psutil` table in the final reply: Wall Time (s), % Time, Peak RSS (MB/GiB), CPU Time (s), and CPU% / Avg Cores, plus swap delta. Exclude external preprocessing (DADA2, Deblur, Cutadapt, Drive transfers) from PGPTracker totals and label internal subprocesses (`hmmalign`, `epa-ng`, `gappa`, `biom`).

## Google Drive, State Files & Bug Ledger
- Use only the connected Google Drive plugin or `gdrive` CLI. Do NOT use `rclone`.
- On `403 rateLimitExceeded`, use exponential backoff and pack large output directories into `.tar.gz`. Run `gdrive mutate mkdir` without `--json` and fetch folder IDs via `gdrive readonly ls --json`. Never empty Drive Trash.
- **State Routing (NEVER commit to GitHub; keep in `docs_drafts/` + Drive `Mestrado/00_Governance_and_Index/`):**
  - `PROJECT_STATE_BUGS_GENERAL.md`: global header + cross-stage/CLI/fetch/validator/profiler/Drive bugs.
  - `PROJECT_STATE_STAGE1.md`: `inference/` + `stage1_processing/`.
  - `PROJECT_STATE_STAGE2.md`: `stage2_analysis/`.
  - `PROJECT_STATE_STAGE3.md`: `stage3_visualization/`, `viz/`, `gui/`, `scripts/paper/make_figures.py`.
- **Append-Only Bug Ledger:**
  - Never delete `FALSE ALARM`, `SETTLED - FALSE ALARM`, or `FIXED` rows. Always keep `file:line` and concrete justification.
  - Do NOT edit source code to fix unrelated bugs during normal feature, dataset, doc, or read-only tasks. Only record them.
  - **Stop-on-blocker rule:** Stop immediately ONLY on math/conservation failure, crash in `src/pgptracker/`, `pytest` failure, or data corruption risk. Log as `CONFIRMED BUG (BLOCKING)` in the matching state file and report to the user. Do NOT stop for transient network/Drive 403 errors or harmless external library warnings (work around and log them).
  - **Review anti-loop rule:** At task end, re-verify open entries (`OPEN - POTENTIAL`, `CONFIRMED BUG`) and `FALSE ALARM` entries with `Reviews = 1` directly in source code BEFORE reading prior justifications. If a second independent agent confirms a `FALSE ALARM`, mark it `SETTLED - FALSE ALARM` (future agents skip re-checking it). Append any new bugs spotted.
  - **Batch-fix trigger:** When the user says `corrija todos os bugs do project state` (or asks to fix all ledger bugs), load and execute `.agents/skills/fix-project-state-bugs/SKILL.md`.
- Writing style (docs, comments, reports): direct and concise; zero em-dashes or en-dashes; moderate gerunds; zero inflated evaluative adjectives (`robust`, `rigorous`, `innovative`, `solid`, `powerful`, `exceptional`, `groundbreaking`).
