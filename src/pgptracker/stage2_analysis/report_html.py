"""
Offline HTML report generator and MultiQC custom-content exporter for Stage 2.

Produces a self-contained HTML report (zero external CDN dependencies; figures
embedded as base64 data URIs) summarizing KPIs, alpha/beta diversity,
differential abundance, machine learning results, and optional psutil/profiling
metrics, plus optional MultiQC ``*_mqc.tsv`` tables.
"""

from __future__ import annotations

import base64
import html
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import polars as pl

logger = logging.getLogger(__name__)


def _encode_image_base64(img_path: Path) -> Optional[str]:
    """Return a data URI for a PNG/SVG image, or None if unavailable."""
    if not img_path.exists() or not img_path.is_file():
        return None
    suffix = img_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/svg+xml" if suffix == ".svg" else None
    if mime is None:
        return None
    raw = img_path.read_bytes()
    if not raw:
        return None
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _df_to_html_table(df: pl.DataFrame, max_rows: int = 25) -> str:
    """Render a Polars DataFrame as a clean escaped HTML table."""
    if df is None or df.is_empty():
        return "<p class='muted'>No rows available.</p>"

    sub = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in sub.columns)
    rows_html: List[str] = []
    for row in sub.iter_rows():
        cells = []
        for val in row:
            if isinstance(val, float):
                cell_str = f"{val:.4g}"
            elif val is None:
                cell_str = ""
            else:
                cell_str = str(val)
            cells.append(f"<td>{html.escape(cell_str)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    note = ""
    if df.height > max_rows:
        note = f"<p class='muted'>Showing top {max_rows} of {df.height} rows.</p>"
    return (
        "<div class='table-wrap'><table>"
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        f"</table></div>{note}"
    )


def _find_figures(directory: Path, preferred_stems: Optional[Sequence[str]] = None) -> List[Path]:
    """Collect PNG figures (falling back to SVG) from a directory in deterministic order."""
    if not directory.exists():
        return []
    found: List[Path] = []
    seen_stems = set()
    if preferred_stems:
        for stem in preferred_stems:
            for ext in (".png", ".svg"):
                cand = directory / f"{stem}{ext}"
                if cand.exists():
                    found.append(cand)
                    seen_stems.add(stem)
                    break
    for ext in ("*.png", "*.svg"):
        for p in sorted(directory.glob(ext)):
            if p.stem not in seen_stems:
                found.append(p)
                seen_stems.add(p.stem)
    return found


def _render_figure_grid(figures: Sequence[Path]) -> str:
    """Render embedded figure cards."""
    cards: List[str] = []
    for fig in figures:
        uri = _encode_image_base64(fig)
        if not uri:
            continue
        title = fig.stem.replace("_", " ").title()
        cards.append(
            "<figure class='fig-card'>"
            f"<img src='{uri}' alt='{html.escape(title)}' />"
            f"<figcaption>{html.escape(title)} ({html.escape(fig.name)})</figcaption>"
            "</figure>"
        )
    if not cards:
        return "<p class='muted'>No figures generated for this section.</p>"
    return f"<div class='fig-grid'>{''.join(cards)}</div>"


def _collect_profiling_info(profiling_summary: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Collect active psutil/MemoryProfiler summary if available."""
    if profiling_summary is not None:
        return profiling_summary
    try:
        from pgptracker.utils.profiling_tools.profiler import (
            MemoryProfiler,
            get_profiling_summary,
        )
        from pgptracker.utils.profiling_tools.profile_reporter import format_pretty_report

        profiles = MemoryProfiler.get_profiles()
        if not profiles:
            return None
        summary = get_profiling_summary()
        summary["pretty_text"] = format_pretty_report()
        return summary
    except Exception:
        return None


def generate_stage2_html_report(
    output_dir: Path,
    *,
    report_path: Optional[Path] = None,
    group_col: Optional[str] = None,
    target_col: Optional[str] = None,
    ml_type: Optional[str] = None,
    n_samples: Optional[int] = None,
    n_features: Optional[int] = None,
    profiling_summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Generate a single self-contained offline HTML report for a Stage 2 run.

    Reads outputs generated in ``output_dir`` (``normalization/``, ``diversity/``,
    ``statistics/``, ``machine_learning/``) and embeds tables and PNG/SVG figures
    as base64 data URIs.

    Returns:
        Path to the written HTML report (default: ``output_dir / 'stage2_report.html'``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path) if report_path else output_dir / "stage2_report.html"

    div_dir = output_dir / "diversity"
    stats_dir = output_dir / "statistics"
    ml_dir = output_dir / "machine_learning"
    norm_dir = output_dir / "normalization"

    # Infer sample / feature counts from CLR table if not supplied
    if n_samples is None or n_features is None:
        clr_candidates = sorted(norm_dir.glob("clr_wide_N_D*.tsv")) if norm_dir.exists() else []
        if clr_candidates:
            try:
                df_clr_head = pl.read_csv(clr_candidates[0], separator="\t")
                if n_samples is None:
                    n_samples = df_clr_head.height
                if n_features is None:
                    n_features = max(0, len(df_clr_head.columns) - 1)
            except Exception as exc:
                logger.warning(f"Could not infer dimensions from {clr_candidates[0]}: {exc}")

    # Load tables if present
    alpha_df: Optional[pl.DataFrame] = None
    alpha_path = div_dir / "alpha_diversity.tsv"
    if alpha_path.exists():
        try:
            alpha_df = pl.read_csv(alpha_path, separator="\t")
        except Exception as exc:
            logger.warning(f"Could not read alpha diversity table: {exc}")

    permanova_text = ""
    perm_path = div_dir / "permanova_results.txt"
    if perm_path.exists():
        permanova_text = perm_path.read_text(encoding="utf-8", errors="replace").strip()

    stats_df: Optional[pl.DataFrame] = None
    n_sig = 0
    stats_path = stats_dir / "differential_abundance_results.tsv"
    if stats_path.exists():
        try:
            stats_df = pl.read_csv(stats_path, separator="\t")
            if "q_value" in stats_df.columns:
                n_sig = stats_df.filter(pl.col("q_value") < 0.05).height
                stats_df = stats_df.sort("q_value")
        except Exception as exc:
            logger.warning(f"Could not read differential abundance table: {exc}")

    rf_df: Optional[pl.DataFrame] = None
    rf_path = ml_dir / "random_forest_importance.tsv"
    if rf_path.exists():
        try:
            rf_df = pl.read_csv(rf_path, separator="\t")
        except Exception as exc:
            logger.warning(f"Could not read RF importance table: {exc}")

    lasso_df: Optional[pl.DataFrame] = None
    lasso_path = ml_dir / "lasso_coefficients.tsv"
    if lasso_path.exists():
        try:
            lasso_df = pl.read_csv(lasso_path, separator="\t")
        except Exception as exc:
            logger.warning(f"Could not read Lasso table: {exc}")

    boruta_df: Optional[pl.DataFrame] = None
    boruta_confirmed = 0
    boruta_path = ml_dir / "boruta_selection.tsv"
    if boruta_path.exists():
        try:
            boruta_df = pl.read_csv(boruta_path, separator="\t")
            if "Decision" in boruta_df.columns:
                boruta_confirmed = boruta_df.filter(pl.col("Decision") == "Confirmed").height
        except Exception as exc:
            logger.warning(f"Could not read Boruta table: {exc}")

    cv_summary: Optional[Dict[str, Any]] = None
    cv_path = ml_dir / "supervised_cv_summary.json"
    if cv_path.exists():
        try:
            cv_summary = json.loads(cv_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Could not read supervised CV summary: {exc}")

    prof_info = _collect_profiling_info(profiling_summary)

    # KPI cards
    kpis = [
        ("Samples", str(n_samples) if n_samples is not None else "N/A"),
        ("Features", str(n_features) if n_features is not None else "N/A"),
        ("Group Column", group_col or "N/A"),
        ("Sig. Features (q < 0.05)", str(n_sig) if stats_df is not None else "N/A"),
        ("ML Target", f"{target_col} ({ml_type})" if target_col else "Disabled"),
    ]
    if boruta_df is not None:
        kpis.append(("Boruta Confirmed", str(boruta_confirmed)))
    if prof_info and "max_peak_mb" in prof_info:
        kpis.append(("Peak RAM (psutil)", f"{prof_info['max_peak_mb']:.1f} MB"))

    kpi_html = "".join(
        "<div class='kpi'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(val)}</div>"
        "</div>"
        for label, val in kpis
    )

    # Figures per section
    div_figs = _find_figures(div_dir, ["alpha_diversity", "pca_biplot", "tsne_plot"])
    stats_figs = _find_figures(stats_dir, ["volcano_plot", "heatmap_significant"])
    ml_figs = _find_figures(ml_dir, ["rf_importance", "lasso_importance", "heatmap_ml_top20"])

    # Build optional profiling section
    profiling_section = ""
    if prof_info:
        prof_rows = []
        for k, label in (
            ("total_functions", "Profiled Functions"),
            ("total_duration", "Total Duration (s)"),
            ("max_peak_mb", "Peak RAM (MB)"),
            ("os_high_water_mark_mb", "OS High-Water Mark (MB)"),
            ("host_cpu_cores", "Host Logical CPUs"),
            ("host_ram_gb", "Host Total RAM (GB)"),
            ("recommended_ram_gb", "Recommended RAM (GB)"),
        ):
            if k in prof_info and prof_info[k] is not None:
                v = prof_info[k]
                v_str = f"{v:.2f}" if isinstance(v, float) else str(v)
                prof_rows.append(f"<tr><th>{html.escape(label)}</th><td>{html.escape(v_str)}</td></tr>")
        pretty_block = ""
        if prof_info.get("pretty_text"):
            pretty_block = f"<pre class='code-box'>{html.escape(str(prof_info['pretty_text']))}</pre>"
        profiling_section = (
            "<section id='profiling'>"
            "<h2>5. Resource &amp; Memory Profiling (psutil)</h2>"
            f"<div class='table-wrap'><table class='kv-table'><tbody>{''.join(prof_rows)}</tbody></table></div>"
            f"{pretty_block}"
            "</section>"
        )

    # Build ML sub-blocks
    ml_blocks: List[str] = []
    if cv_summary:
        cv_pretty = json.dumps(cv_summary, indent=2)
        ml_blocks.append(f"<h3>Supervised Nested-CV Summary</h3><pre class='code-box'>{html.escape(cv_pretty)}</pre>")
    if rf_df is not None:
        ml_blocks.append(f"<h3>Random Forest Top Features</h3>{_df_to_html_table(rf_df, max_rows=20)}")
    if lasso_df is not None:
        ml_blocks.append(f"<h3>LassoCV Non-Zero Coefficients</h3>{_df_to_html_table(lasso_df, max_rows=20)}")
    if boruta_df is not None:
        ml_blocks.append(f"<h3>Boruta Feature Selection</h3>{_df_to_html_table(boruta_df, max_rows=25)}")
    ml_blocks.append(f"<h3>Machine Learning Figures</h3>{_render_figure_grid(ml_figs)}")

    permanova_block = (
        f"<h3>PERMANOVA (Aitchison Distance)</h3><pre class='code-box'>{html.escape(permanova_text)}</pre>"
        if permanova_text
        else "<p class='muted'>PERMANOVA results not available.</p>"
    )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PGPTracker Stage 2 Analysis Report</title>
<style>
  :root {{
    --bg: #f7f9fc;
    --card: #ffffff;
    --ink: #1b2430;
    --muted: #5c6b7a;
    --accent: #1d6f5c;
    --border: #dfe6ee;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.5;
  }}
  header {{
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 6px solid var(--accent);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.6rem; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.92rem; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
  }}
  .kpi-label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-value {{ font-size: 1.3rem; font-weight: 700; color: var(--accent); margin-top: 4px; word-break: break-word; }}
  section {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }}
  h2 {{ margin-top: 0; border-bottom: 1px solid var(--border); padding-bottom: 8px; font-size: 1.25rem; }}
  h3 {{ font-size: 1.02rem; margin-top: 18px; color: var(--ink); }}
  .muted {{ color: var(--muted); font-size: 0.9rem; }}
  .table-wrap {{ overflow-x: auto; margin: 10px 0; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; }}
  th, td {{ border: 1px solid var(--border); padding: 6px 10px; text-align: left; }}
  thead th {{ background: #eef3f7; font-weight: 600; }}
  tbody tr:nth-child(even) {{ background: #fafcfe; }}
  .kv-table th {{ width: 260px; background: #eef3f7; }}
  .code-box {{
    background: #101820;
    color: #e6edf3;
    padding: 12px 14px;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 0.84rem;
  }}
  .fig-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 16px;
    margin-top: 12px;
  }}
  .fig-card {{
    margin: 0;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px;
    background: #fff;
  }}
  .fig-card img {{ width: 100%; height: auto; display: block; }}
  .fig-card figcaption {{ margin-top: 8px; font-size: 0.85rem; color: var(--muted); text-align: center; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.82rem; margin-top: 24px; }}
</style>
</head>
<body>
<header>
  <h1>PGPTracker &mdash; Stage 2 Analysis Report</h1>
  <p>Generated offline on {html.escape(generated_at)} &bull; Output directory: <code>{html.escape(str(output_dir))}</code></p>
</header>

<div class="kpi-grid">{kpi_html}</div>

<section id="diversity">
  <h2>1. Alpha &amp; Beta Diversity</h2>
  <h3>Alpha Diversity Table</h3>
  {_df_to_html_table(alpha_df, max_rows=25) if alpha_df is not None else "<p class='muted'>Alpha diversity table not generated.</p>"}
  {permanova_block}
  <h3>Diversity &amp; Ordination Figures</h3>
  {_render_figure_grid(div_figs)}
</section>

<section id="statistics">
  <h2>2. Differential Abundance Statistics</h2>
  <h3>Top Features (sorted by FDR q-value)</h3>
  {_df_to_html_table(stats_df, max_rows=25) if stats_df is not None else "<p class='muted'>Statistical testing was skipped or returned no results.</p>"}
  <h3>Statistical Figures</h3>
  {_render_figure_grid(stats_figs)}
</section>

<section id="ml">
  <h2>3. Machine Learning Modeling</h2>
  {"".join(ml_blocks)}
</section>

{profiling_section}

<footer>PGPTracker Stage 2 Offline Report &bull; Self-contained HTML (no external assets)</footer>
</body>
</html>
"""
    report_path.write_text(html_doc, encoding="utf-8")
    logger.info(f"Offline Stage 2 HTML report saved to: {report_path}")
    return report_path


def _write_mqc_tsv(
    df: pl.DataFrame,
    out_path: Path,
    *,
    section_id: str,
    section_name: str,
    description: str,
    plot_type: str = "table",
) -> Path:
    """Write a MultiQC custom-content TSV file with standard comment headers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_lines = [
        f"# id: '{section_id}'",
        f"# section_name: '{section_name}'",
        f"# description: '{description}'",
        "# format: 'tsv'",
        f"# plot_type: '{plot_type}'",
    ]
    tsv_body = df.write_csv(separator="\t")
    out_path.write_text("\n".join(header_lines) + "\n" + tsv_body, encoding="utf-8")
    return out_path


def export_multiqc_tables(
    output_dir: Path,
    *,
    mqc_dir: Optional[Path] = None,
    profiling_summary: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """
    Export Stage 2 summary tables in MultiQC custom-content format (``*_mqc.tsv``).

    Returns:
        List of generated ``*_mqc.tsv`` paths.
    """
    output_dir = Path(output_dir)
    mqc_dir = Path(mqc_dir) if mqc_dir else output_dir / "multiqc"
    mqc_dir.mkdir(parents=True, exist_ok=True)

    exported: List[Path] = []

    alpha_path = output_dir / "diversity" / "alpha_diversity.tsv"
    if alpha_path.exists():
        df_alpha = pl.read_csv(alpha_path, separator="\t")
        exported.append(
            _write_mqc_tsv(
                df_alpha,
                mqc_dir / "pgptracker_alpha_diversity_mqc.tsv",
                section_id="pgptracker_alpha_diversity",
                section_name="PGPTracker Alpha Diversity",
                description="Per-sample alpha diversity metrics computed in Stage 2.",
            )
        )

    stats_path = output_dir / "statistics" / "differential_abundance_results.tsv"
    if stats_path.exists():
        df_stats = pl.read_csv(stats_path, separator="\t")
        if "q_value" in df_stats.columns:
            df_stats = df_stats.sort("q_value").head(100)
        exported.append(
            _write_mqc_tsv(
                df_stats,
                mqc_dir / "pgptracker_diff_abundance_mqc.tsv",
                section_id="pgptracker_diff_abundance",
                section_name="PGPTracker Differential Abundance",
                description="Top differential abundance features sorted by FDR q-value.",
            )
        )

    rf_path = output_dir / "machine_learning" / "random_forest_importance.tsv"
    if rf_path.exists():
        df_rf = pl.read_csv(rf_path, separator="\t").head(100)
        exported.append(
            _write_mqc_tsv(
                df_rf,
                mqc_dir / "pgptracker_rf_importance_mqc.tsv",
                section_id="pgptracker_rf_importance",
                section_name="PGPTracker Random Forest Importance",
                description="Top feature importances from Stage 2 Random Forest modeling.",
            )
        )

    prof_info = _collect_profiling_info(profiling_summary)
    if prof_info:
        prof_df = pl.DataFrame(
            {
                "Metric": [
                    k
                    for k in (
                        "total_functions",
                        "total_duration",
                        "max_peak_mb",
                        "os_high_water_mark_mb",
                        "host_cpu_cores",
                        "host_ram_gb",
                        "recommended_ram_gb",
                    )
                    if k in prof_info and prof_info[k] is not None
                ],
                "Value": [
                    float(prof_info[k])
                    for k in (
                        "total_functions",
                        "total_duration",
                        "max_peak_mb",
                        "os_high_water_mark_mb",
                        "host_cpu_cores",
                        "host_ram_gb",
                        "recommended_ram_gb",
                    )
                    if k in prof_info and prof_info[k] is not None
                ],
            }
        )
        if not prof_df.is_empty():
            exported.append(
                _write_mqc_tsv(
                    prof_df,
                    mqc_dir / "pgptracker_profiling_mqc.tsv",
                    section_id="pgptracker_profiling",
                    section_name="PGPTracker Resource Profiling",
                    description="Memory and runtime summary collected via psutil/MemoryProfiler.",
                )
            )

    logger.info(f"Exported {len(exported)} MultiQC custom-content table(s) to: {mqc_dir}")
    return exported
