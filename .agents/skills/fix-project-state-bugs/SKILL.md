---
name: fix-project-state-bugs
description: Audits every open, confirmed, potential, and unverified false-alarm bug across the 4 PROJECT_STATE_*.md files, verifies real bugs versus false alarms directly in source code, runs pytest and the independent mathematical oracle, applies minimal fixes with regression tests, and updates the ledgers without deleting history. Use when the user says "corrija todos os bugs do project state", "fix all bugs in PROJECT_STATE", or asks to batch-fix accumulated ledger bugs.
---

# fix-project-state-bugs

Processes the 4 append-only `PROJECT_STATE_*.md` files (`PROJECT_STATE_BUGS_GENERAL.md`, `PROJECT_STATE_STAGE1.md`, `PROJECT_STATE_STAGE2.md`, `PROJECT_STATE_STAGE3.md`) in a dedicated bug-fix chat.

## When to Use
- User writes `corrija todos os bugs do project state` (or equivalent).
- A previous chat hit a `CONFIRMED BUG (BLOCKING)` and stopped per `AGENTS.md`.

## Strict Rules
- Work as a single agent (no `/teamwork` or `/swarm`).
- Stay on the active working branch (never push directly to `main` or modify `feat/v1.5-release`).
- NEVER commit `PROJECT_STATE_*.md` or `docs_drafts/` to GitHub. Keep them in `docs_drafts/` and mirror to Drive `Mestrado/00_Governance_and_Index/` via `gdrive` CLI (no `rclone`).
- Never delete `FALSE ALARM`, `SETTLED - FALSE ALARM`, or `FIXED` rows. Keep every justification intact.
- **Oracle Integrity Lock:** Do NOT relax tolerances, skip tests, or weaken `scripts/bench/audit_oracle.py` to make a failing test pass. If you suspect a bug in the oracle itself, STOP and report it to the user before editing the oracle.
- Check function signatures (`inspect.signature`) before writing ad-hoc checks or tests.
- Writing style: direct, concise, zero em-dashes or en-dashes, zero inflated evaluative adjectives.

## Workflow

1. **Pre-flight & ledger snapshot:**
   - Run `hostname && whoami && which pgptracker && git status --short && git branch --show-current && git log -2 --oneline`.
   - Read all 4 state files under `docs_drafts/` (if missing locally, pull them from Drive `Mestrado/00_Governance_and_Index/` via `gdrive` CLI).
   - List every entry that is NOT `FIXED` and NOT `SETTLED - FALSE ALARM`.

2. **Verify every active bug in source code BEFORE editing:**
   - For each `OPEN - POTENTIAL`, `CONFIRMED BUG`, and `FALSE ALARM` (`Reviews = 1`), inspect the exact `file:line` in source code before relying on prior notes.
   - Reclassify with concrete evidence:
     - `FALSE ALARM` (increment `Reviews`; if `Reviews >= 2`, promote to `SETTLED - FALSE ALARM`). Do NOT alter working code.
     - `CONFIRMED BUG (BLOCKING/HIGH/MEDIUM/LOW)`: state exact trigger, root cause, `Affects Past Outputs? (Yes/No)`, and minimal fix.

3. **Apply minimal fixes & regression tests:**
   - Fix all `CONFIRMED BUG` entries (starting with `BLOCKING` and `HIGH`), keeping each patch minimal and strictly scoped.
   - Add one focused regression test per fixed bug in the matching `tests/unit/test_*.py` file.

4. **Run static audit, tests & independent mathematical oracle:**
   - Run `python3 scripts/bench/code_audit_cleanup.py --check` to ensure zero newly introduced unused imports, CRLF `csv.writer`, or comment-prefix regressions.
   - Run targeted pytest files first, then `python3 -m pytest tests/unit -v` (confirm `0 failed`).
   - If any fix touched `inference/`, `stage1_processing/`, or `stage2_analysis/`:
     - Run `python3 scripts/bench/audit_oracle.py --strict` if present.
     - If `scripts/bench/audit_oracle.py` does not exist yet, run a temporary standalone NumPy/SciPy/Pandas oracle in `~/tmp_work/logic_audit/` (importing zero calculation code from `src/pgptracker/`), print `max_abs_diff`, and delete `~/tmp_work/logic_audit/` afterwards.

5. **Commit code, update ledgers, and mirror to Drive:**
   - Commit code and test changes atomically on the active branch and push to `origin/<active-branch>`. Confirm `git status --short` shows ZERO `PROJECT_STATE_*.md` files staged or tracked.
   - Update the matching `docs_drafts/PROJECT_STATE_*.md` files (append-only): mark fixed items `FIXED (<short-hash>)`, update `FALSE ALARM` / `SETTLED - FALSE ALARM`, and append any newly uncovered bugs.
   - Mirror updated `PROJECT_STATE_*.md` files to Drive `Mestrado/00_Governance_and_Index/` via `gdrive` CLI (update existing IDs without creating duplicates).

6. **Final output (concise):**
   - Table of every item processed (`ID`, `File`, `Old -> New Status`, `Affects Past Outputs?`, `Commit / Reason`).
   - Exact `pytest tests/unit -v` counts and `audit_oracle.py` parity summary (if run).
   - Reminder to open a **fresh chat** (not the interrupted one) to resume the blocked task.