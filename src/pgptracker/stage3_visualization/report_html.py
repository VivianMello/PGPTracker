"""
Standalone offline HTML gallery report for Stage 3 figures (zero external URLs).
Groups figures into clear analytical sections.
"""

from __future__ import annotations

import base64
import html
import pathlib
from typing import List, Sequence, Tuple

_SECTION_DEFS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Core PGPT Profiles (01a-01d)", ("01a_", "01b_", "01c_", "01d_", "01_")),
    ("Differential & Ordination (02-08)", ("02_", "03_", "04_", "05_", "06_", "07_", "08_")),
    ("Advanced Circular Networks & Trees (09-12)", ("09_", "10_", "11_", "12_")),
    ("Functional Redundancy & Gradients (13-14)", ("13_", "14a_", "14b_", "14_")),
]


def _classify_section(stem: str) -> str:
    for section_title, prefixes in _SECTION_DEFS:
        if any(stem.startswith(pref) for pref in prefixes):
            return section_title
    return "Other Figures"


def _render_card(p: pathlib.Path) -> str:
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    label = html.escape(p.stem)
    return (
        f'<section class="card"><h3>{label}</h3>'
        f'<img alt="{label}" src="data:image/png;base64,{b64}"/></section>'
    )


def generate_stage3_html_report(
    out_dir: pathlib.Path,
    png_paths: Sequence[pathlib.Path],
    *,
    title: str = "PGPTracker Stage 3 Figure Report",
    subtitle: str = "Offline self-contained visualization report",
) -> pathlib.Path:
    """Embed rendered PNG figures as base64 inside a single offline HTML file grouped by section."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, List[pathlib.Path]] = {}
    for p in png_paths:
        if not p.exists():
            continue
        sec = _classify_section(p.stem)
        grouped.setdefault(sec, []).append(p)

    ordered_sections = [t for t, _ in _SECTION_DEFS if t in grouped]
    if "Other Figures" in grouped:
        ordered_sections.append("Other Figures")

    blocks: List[str] = []
    for sec_title in ordered_sections:
        cards_html = "\n".join(_render_card(p) for p in grouped[sec_title])
        blocks.append(f'<div class="group"><h2>{html.escape(sec_title)}</h2>\n{cards_html}\n</div>')

    body = "\n".join(blocks) if blocks else "<p>No PNG figures generated.</p>"
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #ffffff; color: #111827; }}
header {{ border-bottom: 1px solid #e5e7eb; padding-bottom: 12px; margin-bottom: 24px; }}
h1 {{ font-size: 20px; margin: 0 0 6px 0; }}
h2 {{ font-size: 16px; margin: 24px 0 12px 0; padding-bottom: 6px; border-bottom: 1px solid #e5e7eb; color: #111827; }}
h3 {{ font-size: 13px; margin: 0 0 10px 0; color: #374151; }}
p.sub {{ font-size: 13px; color: #4b5563; margin: 0; }}
div.group {{ margin-bottom: 28px; }}
section.card {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 14px; margin-bottom: 16px; background: #ffffff; }}
img {{ max-width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<header><h1>{html.escape(title)}</h1><p class="sub">{html.escape(subtitle)}</p></header>
{body}
</body>
</html>
"""
    report_path = out_dir / "stage3_report.html"
    report_path.write_text(doc, encoding="utf-8")
    return report_path
