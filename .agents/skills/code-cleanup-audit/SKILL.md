---
name: code-cleanup-audit
description: Runs deterministic AST dead-code, unused-import, duplicate-helper, and regression-hazard audits via scripts/bench/code_audit_cleanup.py, applying only verified behavior-preserving cleanups without breaking mathematical invariants, CLI contracts, or public APIs.
---

# code-cleanup-audit

Safe dead-code discovery, unused-import pruning, duplicate-helper consolidation, and regression-hazard checking for PGPTracker.

## Model Recommendation
- Run with **Helium Medium** for execution of already-scoped cleanups.
- Escalate to **Neon High** ONLY if a finding involves mathematical logic, statistical semantics, or multi-module architecture changes.

## Strict Rules
- Never modify `main`, `feat/v1.5-release`, `LICENSE`, `setup.py` license classifier, or `scripts/bench/audit_oracle.py` tolerances.
- Never delete `picrust2.yml`, `ENV_MAP["Picrust2"]`, or any legacy wrapper unless `git grep` confirms zero references across `src/`, `tests/`, and `setup.py`.
- Never silently auto-fix unrelated logic bugs outside cleanup scope; record them in the matching `docs_drafts/PROJECT_STATE_*.md` file.
- Before deleting any function or class, verify zero callers via `git grep` across `src/`, `tests/`, and `scripts/` (including dynamic lookups, CLI registrations, and `__all__`).

## Workflow
1. Run read-only discovery:
   `python3 scripts/bench/code_audit_cleanup.py --check`
2. Apply 100%-certain AST-verified unused-import removals:
   `python3 scripts/bench/code_audit_cleanup.py --fix-safe`
3. Review remaining `dead_private_symbol`, `duplicate_helper_name`, `hazard_*`, and `hotspot_*` rows manually; apply only behavior-preserving edits.
4. Verify:
   - `python3 scripts/bench/code_audit_cleanup.py --check --strict`
   - `python3 -m pytest tests/unit -v` (0 failed)
   - `python3 scripts/bench/audit_oracle.py --strict` (exit code 0)
5. Make small, atomic commits per module group and push to the active working branch.
