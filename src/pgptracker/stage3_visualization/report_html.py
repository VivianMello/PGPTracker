"""
Standalone offline HTML gallery report for Stage 3 figures (zero external URLs).
"""

from __future__ import annotations

import base64
import html
import pathlib
from typing import Sequence


def generate_stage3_html_report(
    out_dir: pathlib.Path,
    png_paths: Sequence[pathlib.Path],
    *,
    title: str = "PGPTracker Stage 3 Figure Report",
    subtitle: str = "Offline self-contained visualization report",
) -> pathlib.Path:
    """Embed rendered PNG figures as base64 inside a single offline HTML file."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cards = []
    for p in png_paths:
        if not p.exists():
            continue
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        label = html.escape(p.stem)
        cards.append(
            f'<section class="card"><h2>{label}</h2>'
            f'<img alt="{label}" src="data:image/png;base64,{b64}"/></section>'
        )

    body = "\n".join(cards) if cards else "<p>No PNG figures generated.</p>"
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
p.sub {{ font-size: 13px; color: #4b5563; margin: 0; }}
section.card {{ border: 1px solid #e5e7eb; border-radius: 6px; padding: 14px; margin-bottom: 20px; background: #ffffff; }}
h2 {{ font-size: 14px; margin: 0 0 10px 0; color: #111827; }}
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
