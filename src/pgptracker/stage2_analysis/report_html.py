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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import polars as pl

from pgptracker.utils.profiling_tools.profiler import profile_memory
from pgptracker.utils.validator import count_leading_comment_rows

logger = logging.getLogger(__name__)

_PROFILING_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("total_functions", "Profiled Functions"),
    ("total_duration", "Total Duration (s)"),
    ("total_cpu_time_s", "Total CPU Time (s)"),
    ("avg_cpu_percent", "Average CPU (%)"),
    ("avg_cores_used", "Average Cores Used"),
    ("max_peak_mb", "Peak RAM (MB)"),
    ("os_high_water_mark_mb", "OS High-Water Mark (MB)"),
    ("host_cpu_cores", "Host Logical CPUs"),
    ("host_ram_gb", "Host Total RAM (GB)"),
    ("recommended_ram_gb", "Recommended RAM (GB)"),
)
_INT_PROFILING_KEYS = frozenset(
    {"total_functions", "host_cpu_cores", "min_ram_gb", "recommended_ram_gb"}
)
_ALPHA_PREFERRED_STEMS: Tuple[str, ...] = (
    "alpha_observed_features",
    "alpha_shannon",
    "alpha_pielou_e",
    "alpha_simpson",
    "pca_biplot",
    "tsne_plot",
    "taxonomic_contribution",
)

_REPORT_CSS = """
  :root {
    --bg: #f8fafc; --card: #ffffff; --ink: #1a202c;
    --muted: #4a5568; --accent: #0072b2; --border: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px; background: var(--bg); color: var(--ink); line-height: 1.5;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  header {
    background: var(--card); border: 1px solid var(--border);
    border-left: 6px solid var(--accent); border-radius: 8px;
    padding: 20px 24px; margin-bottom: 20px;
  }
  header h1 { margin: 0 0 6px 0; font-size: 1.6rem; }
  header p { margin: 0; color: var(--muted); font-size: 0.92rem; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px; margin-bottom: 24px;
  }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }
  .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .kpi-value { font-size: 1.3rem; font-weight: 700; color: var(--accent); margin-top: 4px; word-break: break-word; }
  section {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 20px 24px; margin-bottom: 20px;
  }
  h2 { margin-top: 0; border-bottom: 1px solid var(--border); padding-bottom: 8px; font-size: 1.25rem; }
  h3 { font-size: 1.02rem; margin-top: 18px; color: var(--ink); }
  .muted { color: var(--muted); font-size: 0.9rem; }
  .table-wrap { overflow-x: auto; margin: 10px 0; }
  table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
  th, td { border: 1px solid var(--border); padding: 6px 10px; text-align: left; }
  thead th { background: #eef3f7; font-weight: 600; }
  tbody tr:nth-child(even) { background: #fafcfe; }
  .kv-table th { width: 260px; background: #eef3f7; }
  .code-box {
    background: #101820; color: #e6edf3; padding: 12px 14px;
    border-radius: 6px; overflow-x: auto; font-size: 0.84rem;
  }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin-top: 12px; }
  .fig-card { margin: 0; padding: 6px; background: #fff; }
  .fig-card img { width: 100%; height: auto; display: block; }
  .fig-card figcaption { margin-top: 8px; font-size: 0.85rem; color: var(--muted); text-align: center; }
  footer { text-align: center; color: var(--muted); font-size: 0.82rem; margin-top: 24px; }
""".strip()


_STRING_ID_COLS: Tuple[str, ...] = ("Sample", "#SampleID", "Feature", "FeatureID", "OTU/ASV_ID")


def _safe_read_tsv(path: Path, label: str) -> Optional[pl.DataFrame]:
    """Read a TSV file if present, logging a warning and returning None on failure."""
    if not path.exists():
        return None
    try:
        skip_rows = count_leading_comment_rows(path)
        header_cols = pl.read_csv(
            path,
            separator="\t",
            skip_rows=skip_rows,
            comment_prefix=None,
            n_rows=0,
        ).columns
        overrides = {c: pl.String for c in _STRING_ID_COLS if c in header_cols}
        return pl.read_csv(
            path,
            separator="\t",
            skip_rows=skip_rows,
            comment_prefix=None,
            infer_schema_length=None,
            null_values=["NA", "nan", "NaN", "null", ""],
            try_parse_dates=False,
            schema_overrides=overrides or None,
        )
    except Exception as exc:
        logger.warning("Could not read %s (%s): %s", label, path, exc)
        return None


def _format_profiling_value(key: str, value: Any) -> str:
    """Format profiling metric values cleanly, keeping integer counters as ints."""
    if key in _INT_PROFILING_KEYS:
        return str(int(round(float(value))))
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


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
    """
    Collect active psutil/MemoryProfiler summary if available.

    Uses non-overlapping duration accounting so calling report generation before
    ``run_stage2_pipeline`` exits never double-counts nested parent/child calls.
    """
    if profiling_summary is not None:
        return profiling_summary
    try:
        from pgptracker.utils.profiling_tools.profiler import (
            MemoryProfiler,
            compute_non_overlapping_duration,
            get_profiling_summary,
        )
        from pgptracker.utils.profiling_tools.profile_reporter import format_pretty_report

        profiles = MemoryProfiler.get_profiles()
        if not profiles:
            return None
        summary = dict(get_profiling_summary())
        summary["total_duration"] = round(compute_non_overlapping_duration(profiles), 2)
        summary["pretty_text"] = format_pretty_report()
        return summary
    except Exception as exc:
        logger.debug("Profiling summary unavailable for Stage 2 report: %s", exc)
        return None


@profile_memory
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
            clr_path = clr_candidates[0]
            try:
                clr_skip = count_leading_comment_rows(clr_path)
                clr_cols = pl.read_csv(
                    clr_path,
                    separator="\t",
                    skip_rows=clr_skip,
                    comment_prefix=None,
                    n_rows=0,
                ).columns
                if clr_cols:
                    if n_features is None:
                        n_features = max(0, len(clr_cols) - 1)
                    if n_samples is None:
                        df_col0 = pl.read_csv(
                            clr_path,
                            separator="\t",
                            skip_rows=clr_skip,
                            comment_prefix=None,
                            columns=[clr_cols[0]],
                            schema_overrides={clr_cols[0]: pl.String},
                            try_parse_dates=False,
                        )
                        n_samples = df_col0.height
            except Exception as exc:
                logger.warning("Could not read %s (%s): %s", "CLR table", clr_path, exc)

    alpha_df = _safe_read_tsv(div_dir / "alpha_diversity.tsv", "alpha diversity table")

    permanova_text = ""
    perm_path = div_dir / "permanova_results.txt"
    if perm_path.exists():
        permanova_text = perm_path.read_text(encoding="utf-8", errors="replace").strip()

    stats_df = _safe_read_tsv(
        stats_dir / "differential_abundance_results.tsv",
        "differential abundance table",
    )
    n_sig = 0
    if stats_df is not None and "q_value" in stats_df.columns:
        stats_df = stats_df.with_columns(pl.col("q_value").cast(pl.Float64, strict=False))
        n_sig = stats_df.filter(pl.col("q_value") < 0.05).height
        stats_df = stats_df.sort("q_value", nulls_last=True)

    rf_df = _safe_read_tsv(ml_dir / "random_forest_importance.tsv", "RF importance table")
    lasso_df = _safe_read_tsv(ml_dir / "lasso_coefficients.tsv", "Lasso table")
    boruta_df = _safe_read_tsv(ml_dir / "boruta_selection.tsv", "Boruta table")
    boruta_confirmed = (
        boruta_df.filter(pl.col("Decision") == "Confirmed").height
        if boruta_df is not None and "Decision" in boruta_df.columns
        else 0
    )

    cv_summary: Optional[Dict[str, Any]] = None
    cv_path = ml_dir / "supervised_cv_summary.json"
    if cv_path.exists():
        try:
            cv_summary = json.loads(cv_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read supervised CV summary (%s): %s", cv_path, exc)

    cv_metrics: Optional[Dict[str, Any]] = None
    cv_metrics_path = ml_dir / "cv_metrics.json"
    if cv_metrics_path.exists():
        try:
            cv_metrics = json.loads(cv_metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read CV metrics (%s): %s", cv_metrics_path, exc)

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
        kpis.append(("Peak RAM (psutil)", f"{float(prof_info['max_peak_mb']):.1f} MB"))

    kpi_html = "".join(
        "<div class='kpi'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(val)}</div>"
        "</div>"
        for label, val in kpis
    )

    # Figures per section
    div_figs = _find_figures(div_dir, _ALPHA_PREFERRED_STEMS)
    stats_figs = _find_figures(stats_dir, ["volcano_plot", "heatmap_significant"])
    ml_figs = _find_figures(
        ml_dir, ["rf_importance", "boruta_importance", "lasso_importance", "heatmap_ml_top20"]
    )

    # Build optional profiling section
    profiling_section = ""
    if prof_info:
        prof_rows = [
            f"<tr><th>{html.escape(label)}</th>"
            f"<td>{html.escape(_format_profiling_value(k, prof_info[k]))}</td></tr>"
            for k, label in _PROFILING_FIELDS
            if k in prof_info and prof_info[k] is not None
        ]
        pretty_block = (
            f"<pre class='code-box'>{html.escape(str(prof_info['pretty_text']))}</pre>"
            if prof_info.get("pretty_text")
            else ""
        )
        profiling_section = (
            "<section id='profiling'>"
            "<h2>4. Resource &amp; Memory Profiling (psutil)</h2>"
            f"<div class='table-wrap'><table class='kv-table'><tbody>{''.join(prof_rows)}</tbody></table></div>"
            f"{pretty_block}"
            "</section>"
        )

    # Build ML sub-blocks
    ml_blocks: List[str] = []
    if cv_metrics:
        ml_blocks.append(
            f"<h3>Out-of-Fold Cross-Validation Metrics</h3>"
            f"<pre class='code-box'>{html.escape(json.dumps(cv_metrics, indent=2))}</pre>"
        )
    if cv_summary:
        ml_blocks.append(
            f"<h3>Supervised Nested-CV Summary</h3>"
            f"<pre class='code-box'>{html.escape(json.dumps(cv_summary, indent=2))}</pre>"
        )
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
{_REPORT_CSS}
</style>
</head>
<body>
<header>
  <h1>PGPTracker: Stage 2 Analysis Report</h1>
  <p>Generated offline on {html.escape(generated_at)} | Output directory: <code>{html.escape(str(output_dir))}</code></p>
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

<footer>PGPTracker Stage 2 Offline Report | Self-contained HTML (no external assets)</footer>
</body>
</html>
"""
    report_path.write_text(html_doc, encoding="utf-8")
    logger.info("Offline Stage 2 HTML report saved to: %s", report_path)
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


@profile_memory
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

    df_alpha = _safe_read_tsv(output_dir / "diversity" / "alpha_diversity.tsv", "alpha diversity table")
    if df_alpha is not None:
        if {"Sample", "Metric", "Value"}.issubset(df_alpha.columns):
            df_alpha_wide = df_alpha.with_columns(pl.col("Sample").cast(pl.String)).pivot(
                on="Metric",
                index="Sample",
                values="Value",
                aggregate_function="first",
            )
            preferred_metrics = ["observed_features", "shannon", "pielou_e", "simpson"]
            ordered_cols = ["Sample"] + [
                m for m in preferred_metrics if m in df_alpha_wide.columns
            ] + [
                c for c in df_alpha_wide.columns
                if c != "Sample" and c not in preferred_metrics
            ]
            df_alpha = df_alpha_wide.select(ordered_cols).sort("Sample")
        exported.append(
            _write_mqc_tsv(
                df_alpha,
                mqc_dir / "pgptracker_alpha_diversity_mqc.tsv",
                section_id="pgptracker_alpha_diversity",
                section_name="PGPTracker Alpha Diversity",
                description="Per-sample alpha diversity metrics computed in Stage 2.",
            )
        )

    df_stats = _safe_read_tsv(
        output_dir / "statistics" / "differential_abundance_results.tsv",
        "differential abundance table",
    )
    if df_stats is not None:
        if "q_value" in df_stats.columns:
            df_stats = (
                df_stats.with_columns(pl.col("q_value").cast(pl.Float64, strict=False))
                .sort("q_value", nulls_last=True)
                .head(100)
            )
        exported.append(
            _write_mqc_tsv(
                df_stats,
                mqc_dir / "pgptracker_diff_abundance_mqc.tsv",
                section_id="pgptracker_diff_abundance",
                section_name="PGPTracker Differential Abundance",
                description="Top differential abundance features sorted by FDR q-value.",
            )
        )

    df_rf = _safe_read_tsv(
        output_dir / "machine_learning" / "random_forest_importance.tsv",
        "RF importance table",
    )
    if df_rf is not None:
        exported.append(
            _write_mqc_tsv(
                df_rf.head(100),
                mqc_dir / "pgptracker_rf_importance_mqc.tsv",
                section_id="pgptracker_rf_importance",
                section_name="PGPTracker Random Forest Importance",
                description="Top feature importances from Stage 2 Random Forest modeling.",
            )
        )

    prof_info = _collect_profiling_info(profiling_summary)
    if prof_info:
        prof_metrics = [
            (k, _format_profiling_value(k, prof_info[k]))
            for k, _ in _PROFILING_FIELDS
            if k in prof_info and prof_info[k] is not None
        ]
        if prof_metrics:
            prof_df = pl.DataFrame(
                {
                    "Metric": [k for k, _ in prof_metrics],
                    "Value": [v for _, v in prof_metrics],
                }
            )
            exported.append(
                _write_mqc_tsv(
                    prof_df,
                    mqc_dir / "pgptracker_profiling_mqc.tsv",
                    section_id="pgptracker_profiling",
                    section_name="PGPTracker Resource Profiling",
                    description="Memory and runtime summary collected via psutil/MemoryProfiler.",
                )
            )

    logger.info("Exported %d MultiQC custom-content table(s) to: %s", len(exported), mqc_dir)
    return exported
