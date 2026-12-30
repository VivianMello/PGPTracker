#!/usr/bin/env python3
"""
Release readiness gate for PGPTracker v1.6.0.

Checks repository hygiene, license and attribution requirements, forbidden terms,
typography rules (zero em-dashes / en-dashes in user-facing Markdown), README
length, and optional built wheel contents.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import zipfile


REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_TRACKED_PREFIXES = (
    ".agents/",
    "scripts/check_release.py",
)
SKIP_TRACKED_EXACT = {
    "AGENTS.md",
}

FORBIDDEN_PATTERNS = [
    ("forbidden-inpi", re.compile(r"\b" + "IN" + "PI" + r"\b", re.IGNORECASE)),
    ("forbidden-kiuone", re.compile("kiu" + "one", re.IGNORECASE)),
    ("forbidden-ufpr-email", re.compile(r"@ufpr\.br", re.IGNORECASE)),
    ("forbidden-atz-typo", re.compile(r"(?<![A-Za-z])" + "Atz" + r",\s*S\.")),
    ("forbidden-old-branch", re.compile("fix/stratification" + "-asv-level")),
    ("forbidden-mit-claim", re.compile("MIT " + "License", re.IGNORECASE)),
    ("forbidden-private-bioproject", re.compile("PRJNA" + "947540", re.IGNORECASE)),
]

PRIVATE_IGNORE_ENTRIES = (
    "docs_drafts/",
    "validation_v15/",
    "validation_v16/",
    "audit_datasets/",
    "GEMINI.md",
)

BAD_TRACKED_REGEX = re.compile(
    r"(^|/)(validation_v15|validation_v16|docs_drafts|docs_draft|audit_datasets)(/|$)"
    r"|PROJECT_STATE.*\.md$"
    r"|\.(qza|fastq|fastq\.gz)$"
    r"|(^|/)GEMINI\.md$"
)


def _git_ls_files() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def check_repo() -> list[str]:
    errors: list[str] = []

    tracked = _git_ls_files()
    # Include newly created untracked docs/files expected to be staged
    candidate_paths = set(tracked)
    for extra in (
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
        "CHANGELOG.md",
    ):
        if (REPO_ROOT / extra).is_file():
            candidate_paths.add(extra)
    wiki_dir = REPO_ROOT / "docs" / "wiki"
    if wiki_dir.is_dir():
        for p in sorted(wiki_dir.glob("*.md")):
            candidate_paths.add(p.relative_to(REPO_ROOT).as_posix())

    # 1. Tracked private paths check
    for rel in tracked:
        if BAD_TRACKED_REGEX.search(rel):
            errors.append(f"Forbidden private/data file tracked in git: {rel}")

    # 2. .gitignore checks
    gitignore = REPO_ROOT / ".gitignore"
    if not gitignore.is_file():
        errors.append("Missing .gitignore")
    else:
        gi_text = gitignore.read_text(encoding="utf-8")
        for entry in PRIVATE_IGNORE_ENTRIES:
            if entry not in gi_text:
                errors.append(f".gitignore missing required entry: {entry}")

    # 3. Forbidden terms scan
    for rel in sorted(candidate_paths):
        if rel in SKIP_TRACKED_EXACT or any(rel.startswith(pref) for pref in SKIP_TRACKED_PREFIXES):
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        if path.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg", ".gif", ".ico", ".gz", ".zip"}:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pat in FORBIDDEN_PATTERNS:
            for m in pat.finditer(content):
                line_no = content.count("\n", 0, m.start()) + 1
                errors.append(f"Forbidden term ({label}) in {rel}:{line_no}: {m.group(0)!r}")

    # 4. Typography check (zero em-dashes / en-dashes in user-facing Markdown)
    md_files = ["README.md", "CHANGELOG.md", "THIRD_PARTY_NOTICES.md"]
    if wiki_dir.is_dir():
        md_files.extend(sorted(p.relative_to(REPO_ROOT).as_posix() for p in wiki_dir.glob("*.md")))
    for rel in md_files:
        path = REPO_ROOT / rel
        if not path.is_file():
            errors.append(f"Missing required release doc: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            if "\u2014" in line or "\u2013" in line:
                errors.append(f"Em-dash or en-dash found in {rel}:{idx}")

    # 5. README line count check (120-160 lines)
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        n_lines = len(readme.read_text(encoding="utf-8").splitlines())
        if not (120 <= n_lines <= 160):
            errors.append(f"README.md line count {n_lines} outside target range [120, 160]")

    # 6. LICENSE, THIRD_PARTY_NOTICES.md, and setup.py checks
    lic = REPO_ROOT / "LICENSE"
    if not lic.is_file():
        errors.append("Missing LICENSE")
    else:
        lic_text = lic.read_text(encoding="utf-8")
        if "PolyForm Noncommercial License 1.0.0" not in lic_text:
            errors.append("LICENSE does not contain 'PolyForm Noncommercial License 1.0.0'")
        if len(lic_text.encode("utf-8")) < 4500:
            errors.append("LICENSE looks truncated (< 4500 bytes)")

    tpn = REPO_ROOT / "THIRD_PARTY_NOTICES.md"
    if not tpn.is_file():
        errors.append("Missing THIRD_PARTY_NOTICES.md")
    else:
        tpn_text = tpn.read_text(encoding="utf-8")
        for token in ("PLaBAse", "EPA-ng", "AGPL-3.0", "UFPR"):
            if token not in tpn_text:
                errors.append(f"THIRD_PARTY_NOTICES.md missing required token: {token}")

    setup_py = REPO_ROOT / "setup.py"
    if setup_py.is_file():
        setup_text = setup_py.read_text(encoding="utf-8")
        if "License :: Other/Proprietary License" not in setup_text:
            errors.append("setup.py missing 'License :: Other/Proprietary License' classifier")

    return errors


def check_wheel(wheel_path: Path) -> list[str]:
    errors: list[str] = []
    if not wheel_path.is_file():
        return [f"Wheel file not found: {wheel_path}"]

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
        required = (
            "pgptracker/databases/pathways_plabase.txt",
            "pgptracker/environments/pgptracker-phylo.yml",
        )
        for req in required:
            if req not in names:
                errors.append(f"Wheel missing bundled resource: {req}")

        for name in names:
            if name.startswith("docs_drafts/") or "validation_v1" in name or name.endswith(".qza"):
                errors.append(f"Wheel contains disallowed asset: {name}")
            if any(marker in name for marker in ("bac_ref.fna", "arc_ref.fna", "ko.txt.gz")):
                errors.append(f"Wheel contains external reference database file: {name}")

        meta_names = [n for n in names if n.endswith(".dist-info/METADATA")]
        if not meta_names:
            errors.append("Wheel missing .dist-info/METADATA")
        else:
            meta_text = zf.read(meta_names[0]).decode("utf-8", errors="replace")
            m = re.search(r"^Version:\s*(.+)$", meta_text, flags=re.MULTILINE)
            if not m:
                errors.append("Wheel METADATA missing Version field")
            else:
                ver = m.group(1).strip()
                if ver.startswith("0.0.0"):
                    errors.append(f"Wheel Version is invalid placeholder: {ver}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PGPTracker v1.6.0 release readiness.")
    parser.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Optional path to a built .whl file for bundle verification.",
    )
    args = parser.parse_args()

    errors = check_repo()
    if args.wheel is not None:
        errors.extend(check_wheel(args.wheel))

    if errors:
        print(f"RELEASE CHECK FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    label = "repo + wheel" if args.wheel is not None else "repo"
    print(f"RELEASE CHECK PASSED ({label}): 0 issues found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
