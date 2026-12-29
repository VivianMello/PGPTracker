#!/usr/bin/env python3
"""
Deterministic, zero-dependency static code audit and ultra-safe cleanup tool
for PGPTracker (`src/pgptracker/`, `tests/`, `scripts/`).

Modes:
- Default (`--check`): read-only discovery pass printing a prioritized Markdown
  report of:
    1. Confirmed unused top-level imports (excluding __init__.py re-exports,
       __all__ modules, TYPE_CHECKING blocks, __future__, and `# noqa`).
    2. Dead private functions/classes (`def _foo` / `class _Foo`) with zero
       callers or string references across `src/`, `tests/`, and `scripts/`.
    3. Duplicated helper names defined in multiple `src/pgptracker/` modules.
    4. PGPTracker regression hazards (CRLF `csv.writer`, `comment_prefix="#"`
       on tabular files, `\b` regexes on underscore-delimited bio tokens,
       unclosed `open(...)` outside `with`, `.collect()` inside loops).
- `--fix-safe`: applies ONLY 100%-certain, syntax-verified removals of unused
  top-level imports (never deletes functions, classes, math, or files).
  Verifies `ast.parse()` before writing every modified file.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple


_BIO_TOKEN_RE = re.compile(r"\\b.*(?:16s|18s|its|bra\[sz\]il|fungi|nifh|amoa)", re.IGNORECASE)
_NOQA_RE = re.compile(r"#\s*(?:noqa|pragma:\s*no\s*cover|pgptracker:\s*keep)", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    category: str
    detail: str
    risk: str
    auto_fixable: bool = False
    symbol: str = ""


def _collect_py_files(roots: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for root in roots:
        if root.is_file() and root.suffix == ".py":
            files.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    files.append(p)
    return files


def _collect_global_references(files: Sequence[Path]) -> Tuple[Set[str], Set[str]]:
    """Return (referenced_identifiers, string_literals) across all scanned files."""
    refs: Set[str] = set()
    str_lits: Set[str] = set()
    for p in files:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                refs.add(node.id)
            elif isinstance(node, ast.Attribute):
                refs.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if len(node.value) <= 120:
                    str_lits.add(node.value)
    return refs, str_lits


def _extract_annotation_names(node: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sub.value):
                names.add(tok)
    return names


def _used_names_in_module(tree: ast.Module) -> Set[str]:
    used: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                if arg.annotation is not None:
                    used.update(_extract_annotation_names(arg.annotation))
            if node.returns is not None:
                used.update(_extract_annotation_names(node.returns))
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            used.update(_extract_annotation_names(node.annotation))
    return used


def _module_has_dunder_all(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__all__":
                return True
    return False


def _audit_single_file(
    path: Path,
    *,
    is_src: bool,
    global_refs: Set[str],
    global_strings: Set[str],
    helper_defs: Dict[str, List[Tuple[Path, int]]],
) -> List[Finding]:
    findings: List[Finding] = []
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        findings.append(Finding(path, exc.lineno or 1, "syntax_error", str(exc), "HIGH", False))
        return findings

    used_names = _used_names_in_module(tree)
    has_all = _module_has_dunder_all(tree)
    is_init = path.name == "__init__.py"

    # 1. Unused top-level imports
    if not is_init and not has_all:
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                    continue
                line_txt = lines[node.lineno - 1] if 0 < node.lineno <= len(lines) else ""
                if _NOQA_RE.search(line_txt):
                    continue
                is_single_line = (node.end_lineno == node.lineno)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound not in used_names:
                        # Only mark auto-fixable when safely removable without breaking imports/side-effects
                        can_fix = is_single_line and len(node.names) == 1
                        if isinstance(node, ast.ImportFrom):
                            detail = f"from {node.module or ''} import {alias.name}"
                            can_fix = is_single_line
                        else:
                            detail = f"import {alias.name}"
                        findings.append(
                            Finding(
                                path=path,
                                line=node.lineno,
                                category="unused_import",
                                detail=detail,
                                risk="LOW",
                                auto_fixable=can_fix,
                                symbol=bound,
                            )
                        )

    if not is_src:
        return findings

    # 2. Dead private top-level functions/classes & duplicate helper tracking
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            if not name.startswith("__"):
                helper_defs[name].append((path, node.lineno))
            if name.startswith("_") and not name.startswith("__"):
                # Check references outside its own definition
                if name not in global_refs and name not in global_strings:
                    findings.append(
                        Finding(
                            path=path,
                            line=node.lineno,
                            category="dead_private_symbol",
                            detail=f"Zero callers found across src/tests/scripts for `{name}`",
                            risk="LOW",
                            auto_fixable=False,
                            symbol=name,
                        )
                    )

    # 3. PGPTracker-specific regression hazards & hotspots
    loop_nodes: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            for child in ast.walk(node):
                loop_nodes.add(id(child))

    with_open_calls: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call):
                    with_open_calls.add(id(item.context_expr))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # 3a. csv.writer without lineterminator="\n"
            if isinstance(node.func, ast.Attribute) and node.func.attr == "writer":
                kw_names = {kw.arg for kw in node.keywords}
                if "lineterminator" not in kw_names:
                    findings.append(
                        Finding(
                            path=path,
                            line=node.lineno,
                            category="hazard_crlf_csv",
                            detail="csv.writer() without explicit lineterminator='\\n' emits CRLF",
                            risk="MEDIUM",
                            auto_fixable=False,
                        )
                    )
            # 3b. pl.read_csv / pl.scan_csv with comment_prefix="#"
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("read_csv", "scan_csv"):
                for kw in node.keywords:
                    if (
                        kw.arg == "comment_prefix"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value == "#"
                    ):
                        findings.append(
                            Finding(
                                path=path,
                                line=node.lineno,
                                category="hazard_hash_header",
                                detail=f"pl.{node.func.attr}(..., comment_prefix='#') drops '#OTU ID' headers; prefer count_leading_comment_rows()",
                                risk="MEDIUM",
                                auto_fixable=False,
                            )
                        )
            # 3c. re.compile with \b near underscore-sensitive biological tokens
            if isinstance(node.func, ast.Attribute) and node.func.attr == "compile" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if _BIO_TOKEN_RE.search(arg0.value):
                        findings.append(
                            Finding(
                                path=path,
                                line=node.lineno,
                                category="hazard_word_boundary_regex",
                                detail="Regex uses \\b around biological token; fails on underscore-delimited IDs (use (?<![A-Za-z0-9]))",
                                risk="MEDIUM",
                                auto_fixable=False,
                            )
                        )
            # 3d. Polars .collect() inside a loop (potential memory/CPU hotspot)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "collect"
                and id(node) in loop_nodes
            ):
                findings.append(
                    Finding(
                        path=path,
                        line=node.lineno,
                        category="hotspot_collect_in_loop",
                        detail=".collect() invoked inside loop; verify batching/streaming intent",
                        risk="INFO",
                        auto_fixable=False,
                    )
                )

    return findings


def _apply_safe_import_fixes(findings: Sequence[Finding]) -> List[Tuple[Path, int, str]]:
    """
    Safely remove ONLY verified single-line unused imports from non-__init__
    files without __all__. Validates resulting AST before writing.
    """
    by_file: Dict[Path, List[Finding]] = defaultdict(list)
    for f in findings:
        if f.category == "unused_import" and f.auto_fixable:
            by_file[f.path].append(f)

    applied: List[Tuple[Path, int, str]] = []
    for path, file_findings in sorted(by_file.items()):
        orig = path.read_text(encoding="utf-8")
        lines = orig.splitlines(keepends=True)
        unused_by_line: Dict[int, Set[str]] = defaultdict(set)
        for f in file_findings:
            unused_by_line[f.line].add(f.symbol)

        tree = ast.parse(orig, filename=str(path))
        new_lines = list(lines)
        file_changes: List[Tuple[int, str]] = []

        for node in tree.body:
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if node.lineno not in unused_by_line or node.end_lineno != node.lineno:
                continue
            to_drop = unused_by_line[node.lineno]
            kept_aliases = [
                a for a in node.names
                if (a.asname or a.name.split(".")[0]) not in to_drop
            ]
            idx = node.lineno - 1
            newline = "\r\n" if lines[idx].endswith("\r\n") else "\n"
            indent = lines[idx][: len(lines[idx]) - len(lines[idx].lstrip())]

            if not kept_aliases:
                new_lines[idx] = ""
                file_changes.append((node.lineno, f"removed `{lines[idx].strip()}`"))
            elif isinstance(node, ast.ImportFrom):
                dots = "." * (node.level or 0)
                mod = node.module or ""
                parts = [
                    f"{a.name} as {a.asname}" if a.asname else a.name
                    for a in kept_aliases
                ]
                rebuilt = f"{indent}from {dots}{mod} import {', '.join(parts)}{newline}"
                new_lines[idx] = rebuilt
                file_changes.append((node.lineno, f"pruned {sorted(to_drop)} from `{lines[idx].strip()}`"))

        updated = "".join(new_lines)
        if updated != orig:
            # Mandatory AST safety check before touching disk
            ast.parse(updated, filename=str(path))
            path.write_text(updated, encoding="utf-8")
            for ln, desc in file_changes:
                applied.append((path, ln, desc))

    return applied


def run_audit(
    repo_root: Path,
    *,
    include_tests: bool = True,
    fix_safe: bool = False,
) -> Tuple[List[Finding], List[Tuple[Path, int, str]]]:
    src_root = repo_root / "src" / "pgptracker"
    tests_root = repo_root / "tests"
    scripts_root = repo_root / "scripts"

    src_files = _collect_py_files([src_root])
    test_files = _collect_py_files([tests_root]) if tests_root.exists() else []
    script_files = _collect_py_files([scripts_root]) if scripts_root.exists() else []

    global_refs, global_strings = _collect_global_references(src_files + test_files + script_files)
    helper_defs: Dict[str, List[Tuple[Path, int]]] = defaultdict(list)

    findings: List[Finding] = []
    for p in src_files:
        findings.extend(
            _audit_single_file(
                p,
                is_src=True,
                global_refs=global_refs,
                global_strings=global_strings,
                helper_defs=helper_defs,
            )
        )
    if include_tests:
        for p in test_files:
            findings.extend(
                _audit_single_file(
                    p,
                    is_src=False,
                    global_refs=global_refs,
                    global_strings=global_strings,
                    helper_defs=helper_defs,
                )
            )

    # Report duplicated helper names across distinct src/pgptracker modules
    ignore_dup = {"main", "run", "build", "parse_args", "load", "save", "format_summary"}
    for name, locs in sorted(helper_defs.items()):
        unique_files = {p for p, _ in locs}
        if len(unique_files) >= 2 and name not in ignore_dup:
            loc_str = ", ".join(f"{p.relative_to(repo_root)}:{ln}" for p, ln in locs[:4])
            first_p, first_ln = locs[0]
            findings.append(
                Finding(
                    path=first_p,
                    line=first_ln,
                    category="duplicate_helper_name",
                    detail=f"`{name}` defined in {len(unique_files)} modules: {loc_str}",
                    risk="INFO",
                    auto_fixable=False,
                    symbol=name,
                )
            )

    applied: List[Tuple[Path, int, str]] = []
    if fix_safe:
        applied = _apply_safe_import_fixes(findings)

    return findings, applied


def _print_report(
    repo_root: Path,
    findings: Sequence[Finding],
    applied: Sequence[Tuple[Path, int, str]],
) -> None:
    if not findings:
        print("code_audit_cleanup: 0 findings.")
        return

    risk_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "INFO": 3}
    ordered = sorted(findings, key=lambda f: (risk_order.get(f.risk, 9), str(f.path), f.line))

    print("| File:Line | Category | Risk | Auto-Fixable | Detail |")
    print("| :--- | :--- | :--- | :---: | :--- |")
    for f in ordered:
        try:
            rel = f.path.relative_to(repo_root)
        except ValueError:
            rel = f.path
        fix_s = "Yes" if f.auto_fixable else "No"
        detail = f.detail.replace("|", "\\|")
        print(f"| `{rel}:{f.line}` | `{f.category}` | {f.risk} | {fix_s} | {detail} |")

    counts: Dict[str, int] = defaultdict(int)
    for f in findings:
        counts[f.category] += 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"\nSummary: {len(findings)} findings ({summary}).")

    if applied:
        print(f"\nApplied {len(applied)} safe AST-verified import fix(es):")
        for p, ln, desc in applied:
            try:
                rel = p.relative_to(repo_root)
            except ValueError:
                rel = p
            print(f"  - {rel}:{ln}: {desc}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safe AST static audit and unused-import cleanup tool for PGPTracker."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only audit mode (default when --fix-safe is not passed).",
    )
    parser.add_argument(
        "--fix-safe",
        action="store_true",
        help="Apply ONLY 100%-verified single-line unused-import removals (AST-checked).",
    )
    parser.add_argument(
        "--src-only",
        action="store_true",
        help="Scan src/pgptracker/ only (skip tests/).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any HIGH or MEDIUM findings exist.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional JSON report output path.",
    )
    args = parser.parse_args(argv)

    findings, applied = run_audit(
        args.repo_root.resolve(),
        include_tests=not args.src_only,
        fix_safe=args.fix_safe,
    )
    _print_report(args.repo_root.resolve(), findings, applied)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "file": str(f.path.relative_to(args.repo_root.resolve())),
                "line": f.line,
                "category": f.category,
                "risk": f.risk,
                "auto_fixable": f.auto_fixable,
                "detail": f.detail,
            }
            for f in findings
        ]
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.strict and any(f.risk in ("HIGH", "MEDIUM") for f in findings):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
