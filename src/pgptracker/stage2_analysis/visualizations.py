# src/pgptracker/stage2_analysis/visualizations.py

from __future__ import annotations

import matplotlib
if matplotlib.get_backend().lower() != "agg":
    matplotlib.use("Agg")

from matplotlib.patches import Ellipse, Patch
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from pathlib import Path
from scipy import stats as scipy_stats
import seaborn as sns
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pgptracker.stage2_analysis.plot_funcs import (
    DEFAULT_PLOT_FORMATS,
    EXTENDED_CB_PALETTE,
    OKABE_ITO_PALETTE,
    export_figure,
    journal_figsize,
    journal_rcparams,
    label_points_no_overlap,
    publication_style,
)
from pgptracker.stage2_analysis.plot_labels import (
    SPLIT_CHAR,
    deduplicate_labels,
    format_feature_label,
    format_metric_label,
    format_pgpt_name,
    format_taxon_name,
    split_stratified_feature,
)
from pgptracker.utils.profiling_tools.profiler import profile_memory

_EXTENDED_CB_PALETTE: Tuple[str, ...] = EXTENDED_CB_PALETTE
_MARKERS: Tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")

# Neutral ink and surface tones for publication styling
_INK_DARK = "#1A202C"
_INK_MUTED = "#4A5568"
_SPINE_COLOR = "#2D3748"
_GRID_COLOR = "#E2E8F0"
_NEUTRAL_GRAY = "#A0AEC0"
_OTHER_TAXA_GRAY = "#CBD5E0"

_MPL_VERSION_TUPLE = tuple(
    int(part) for part in matplotlib.__version__.split(".")[:2] if part.isdigit()
)
_USE_BOXPLOT_ORIENTATION = _MPL_VERSION_TUPLE >= (3, 10)


def apply_publication_theme(preset: str = "elsevier_double") -> Dict[str, Any]:
    """Return stateless journal rcParams without mutating global Matplotlib state."""
    return journal_rcparams(preset=preset)


def _get_categorical_palette(n_groups: int) -> List[Any]:
    """Return a colorblind-safe categorical palette for n_groups."""
    if n_groups <= 0:
        return []
    if n_groups <= len(_EXTENDED_CB_PALETTE):
        return list(_EXTENDED_CB_PALETTE[:n_groups])
    cmap = plt.get_cmap("viridis")
    return [cmap(i / max(1, n_groups - 1)) for i in range(n_groups)]


def _style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply despine, light grid, and crisp tick styling to an axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_SPINE_COLOR)
    ax.spines["bottom"].set_color(_SPINE_COLOR)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(
            True,
            axis=grid_axis,
            color=_GRID_COLOR,
            linestyle="--",
            linewidth=0.55,
            alpha=0.8,
        )
    else:
        ax.grid(False)


def _set_title_and_subtitle(
    ax: plt.Axes,
    title: str,
    subtitle: Optional[str] = None,
) -> None:
    """Set a clean left-aligned title with optional muted subtitle scaled to active rcParams."""
    title_pt = float(plt.rcParams.get("axes.titlesize", 9.0))
    sub_pt = max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.5)
    if subtitle:
        ax.set_title(title, loc="left", fontsize=title_pt, fontweight="bold", color=_INK_DARK, pad=16)
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=sub_pt,
            color=_INK_MUTED,
        )
    else:
        ax.set_title(title, loc="left", fontsize=title_pt, fontweight="bold", color=_INK_DARK, pad=8)


def _wrap_labels(labels: Sequence[str], width: int = 15) -> List[str]:
    """Helper to wrap long text labels into multiple lines."""
    return ["\n".join(textwrap.wrap(str(lbl), width)) if str(lbl) else "" for lbl in labels]


def _draw_confidence_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: Any,
    confidence: float = 0.95,
) -> bool:
    """Draw a 2D confidence ellipse when group n >= 3 and covariance is non-degenerate."""
    valid = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[valid], y[valid]
    if xv.size < 3:
        return False

    cov = np.cov(xv, yv)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return False

    det = float(np.linalg.det(cov))
    if det <= 1e-12:
        return False

    eigvals, eigvecs = np.linalg.eigh(cov)
    if np.any(eigvals <= 0):
        return False

    chi2_val = float(scipy_stats.chi2.ppf(confidence, df=2))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    width = 2.0 * np.sqrt(chi2_val * eigvals[0])
    height = 2.0 * np.sqrt(chi2_val * eigvals[1])
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))

    ellipse_fill = Ellipse(
        xy=(float(np.mean(xv)), float(np.mean(yv))),
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        alpha=0.11,
        edgecolor="none",
        zorder=1,
    )
    ellipse_edge = Ellipse(
        xy=(float(np.mean(xv)), float(np.mean(yv))),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=1.15,
        alpha=0.72,
        zorder=2,
    )
    ax.add_patch(ellipse_fill)
    ax.add_patch(ellipse_edge)
    return True


def _format_permanova_subtitle(
    permanova_res: Optional[Dict[str, Any]],
    n_samples: int,
) -> Optional[str]:
    """Build a concise PERMANOVA subtitle string with F, R^2, and p-value."""
    if not permanova_res or not isinstance(permanova_res, dict):
        return f"n = {n_samples} samples"

    parts: List[str] = []
    f_stat = permanova_res.get("test_statistic")
    r_sq = permanova_res.get("r_squared")
    p_val = permanova_res.get("p_value")

    if f_stat is not None and np.isfinite(float(f_stat)):
        parts.append(f"F = {float(f_stat):.2f}")
    if r_sq is not None and np.isfinite(float(r_sq)):
        parts.append(f"R² = {float(r_sq):.3f}")
    if p_val is not None and np.isfinite(float(p_val)):
        pv = float(p_val)
        p_str = f"{pv:.3f}" if pv >= 0.001 else f"{pv:.2e}"
        parts.append(f"p = {p_str}")

    if not parts:
        return f"n = {n_samples} samples"
    return f"PERMANOVA: {', '.join(parts)} (n = {n_samples})"


def _filter_list_for_diversity(
    df: pl.DataFrame,
    candidate_features: List[str],
    top_n: int,
    max_per_taxon: int = 3,
) -> List[str]:
    """
    Filters a list of significant features to ensure taxonomic diversity.
    Selects top 'max_per_taxon' features from each Taxon based on variance.
    """
    if len(candidate_features) <= top_n:
        print(
            f"  [Visualizations] Warning: Input list size ({len(candidate_features)}) <= top_n ({top_n}). "
            "Diversity filter skipped."
        )
        return candidate_features

    df_cols = set(df.columns)
    valid_cols = [c for c in candidate_features if c in df_cols]
    if not valid_cols:
        return []

    mat = df.select(valid_cols).to_numpy()
    ddof = 1 if mat.shape[0] > 1 else 0
    variances = np.nanvar(mat, axis=0, ddof=ddof)
    var_df = pl.DataFrame({"Feature": valid_cols, "Variance": variances})

    if var_df.height == 0:
        return []

    sample_feat = str(var_df["Feature"][0])
    taxon_check, _ = split_stratified_feature(sample_feat, split_char=SPLIT_CHAR)
    if taxon_check is None:
        return var_df.sort("Variance", descending=True).head(top_n)["Feature"].to_list()

    var_df = var_df.with_columns(
        pl.col("Feature").str.split(SPLIT_CHAR).list.get(0).alias("Taxon")
    )

    diverse_df = (
        var_df
        .with_columns(
            pl.col("Variance").rank("ordinal", descending=True).over("Taxon").alias("Taxon_Rank")
        )
        .filter(pl.col("Taxon_Rank") <= max_per_taxon)
        .sort("Variance", descending=True)
    )

    selected_features = diverse_df["Feature"].to_list()

    if len(selected_features) < top_n:
        remaining_slots = top_n - len(selected_features)
        leftover_features = (
            var_df
            .filter(~pl.col("Feature").is_in(selected_features))
            .sort("Variance", descending=True)
            .head(remaining_slots)
            ["Feature"]
            .to_list()
        )
        selected_features.extend(leftover_features)

    return selected_features[:top_n]


@profile_memory
def plot_ordination(
    df_scores: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_col: str,
    group_col: str,
    df_loadings: Optional[pl.DataFrame] = None,
    x_col: str = "PC1",
    y_col: str = "PC2",
    title: str = "Ordination Plot",
    output_dir: Path = Path("."),
    base_name: str = "ordination",
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    variance_explained: Optional[Sequence[float]] = None,
    permanova_res: Optional[Dict[str, Any]] = None,
    show_ellipses: bool = True,
    n_loadings: int = 5,
    preset: str = "elsevier_double",
) -> None:
    """Plot 2D ordination (PCA, PCoA, or t-SNE) with 95% confidence ellipses and PERMANOVA subtitle."""
    if group_col not in df_scores.columns:
        df_plot = df_scores.join(
            metadata.select([sample_col, group_col]),
            on=sample_col,
            how="inner",
        )
    else:
        df_plot = df_scores

    df_plot = df_plot.drop_nulls(subset=[x_col, y_col, group_col])
    if df_plot.is_empty():
        print(f"Warning: No valid rows available for ordination plot '{base_name}'.")
        return

    pdf = df_plot.to_pandas()
    pdf[group_col] = pdf[group_col].astype(str)
    groups = sorted(pdf[group_col].unique().tolist())
    palette = _get_categorical_palette(len(groups))

    with publication_style(preset):
        fig, ax = plt.subplots(figsize=journal_figsize(preset, aspect=0.68), layout="constrained")
        _style_axes(ax, grid_axis="both")
        ax.axhline(0.0, color="#CBD5E0", linestyle="--", linewidth=0.7, zorder=0)
        ax.axvline(0.0, color="#CBD5E0", linestyle="--", linewidth=0.7, zorder=0)

        for idx, grp in enumerate(groups):
            sub = pdf[pdf[group_col] == grp]
            xv = sub[x_col].to_numpy(dtype=float)
            yv = sub[y_col].to_numpy(dtype=float)
            color = palette[idx]
            marker = _MARKERS[idx % len(_MARKERS)]

            if show_ellipses and len(sub) >= 3:
                _draw_confidence_ellipse(ax, xv, yv, color=color, confidence=0.95)

            ax.scatter(
                xv,
                yv,
                color=color,
                marker=marker,
                s=44,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.55,
                label=f"{grp} (n={len(sub)})",
                zorder=4,
            )

        ax.margins(0.14)
        fig.canvas.draw()
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        if df_loadings is not None and x_col == "PC1" and "PC1" in df_loadings.columns and "PC2" in df_loadings.columns:
            loadings = (
                df_loadings
                .with_columns((pl.col("PC1") ** 2 + pl.col("PC2") ** 2).alias("magnitude"))
                .sort("magnitude", descending=True)
                .head(n_loadings)
            )
            if loadings.height > 0:
                max_mag = float(np.sqrt(loadings["magnitude"].max()))
                if max_mag > 0:
                    x_half = max(abs(xlim[0]), abs(xlim[1]), 1e-6)
                    y_half = max(abs(ylim[0]), abs(ylim[1]), 1e-6)
                    scale_x = (x_half * 0.72) / max_mag
                    scale_y = (y_half * 0.72) / max_mag

                    loading_labels: List[str] = []
                    loading_x: List[float] = []
                    loading_y: List[float] = []
                    for row in loadings.iter_rows(named=True):
                        lx = float(row["PC1"]) * scale_x
                        ly = float(row["PC2"]) * scale_y
                        ax.annotate(
                            "",
                            xy=(lx, ly),
                            xytext=(0.0, 0.0),
                            arrowprops=dict(
                                arrowstyle="-|>,head_length=0.42,head_width=0.20",
                                color="#2D3748",
                                lw=1.0,
                                alpha=0.82,
                            ),
                            zorder=5,
                        )
                        loading_labels.append(format_feature_label(str(row["Feature"]), max_len=34))
                        loading_x.append(lx)
                        loading_y.append(ly)

                    label_points_no_overlap(
                        ax,
                        loading_labels,
                        loading_x,
                        loading_y,
                        fontsize=max(5.8, float(plt.rcParams.get("font.size", 7.5)) - 0.8),
                        color=_INK_DARK,
                    )

        if variance_explained is not None and len(variance_explained) >= 2:
            x_label = f"{x_col} ({float(variance_explained[0]) * 100.0:.1f}%)"
            y_label = f"{y_col} ({float(variance_explained[1]) * 100.0:.1f}%)"
        else:
            x_label = x_col
            y_label = y_col

        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        subtitle = _format_permanova_subtitle(permanova_res, n_samples=len(pdf))
        _set_title_and_subtitle(ax, title, subtitle=subtitle)

        if groups:
            ncol = 1 if len(groups) <= 12 else 2
            ax.legend(
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
                borderaxespad=0.0,
                title=group_col,
                frameon=False,
                ncol=ncol,
            )

        export_figure(fig, base_name, output_dir, formats=formats, dpi=300)


@profile_memory
def plot_alpha_diversity(
    df_alpha: pl.DataFrame,
    metadata: pl.DataFrame,
    sample_col: str,
    group_col: str,
    output_dir: Path,
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    preset: str = "elsevier_double",
) -> None:
    """
    Generate alpha diversity boxplots with jittered points, group n, and omnibus test stats.

    Uses native Matplotlib boxplot (with ``orientation='vertical'`` on Matplotlib >= 3.10)
    to avoid upstream seaborn ``vert`` deprecation warnings on Matplotlib 3.11+.
    Violins are never drawn when any group has ``n < 50``.
    """
    df_plot = df_alpha.join(
        metadata.select([sample_col, group_col]),
        on=sample_col,
        how="inner",
    ).drop_nulls(subset=[group_col, "Value"])

    if df_plot.is_empty():
        print("Warning: No valid rows available for alpha diversity plots.")
        return

    pdf = df_plot.to_pandas()
    pdf[group_col] = pdf[group_col].astype(str)
    metrics = pdf["Metric"].dropna().unique().tolist()

    with publication_style(preset):
        base_w, base_h = journal_figsize(preset, aspect=0.62)
        for metric in metrics:
            subset = pdf[pdf["Metric"] == metric]
            groups = sorted(subset[group_col].unique().tolist())
            if not groups:
                continue

            group_arrays = [
                subset.loc[subset[group_col] == grp, "Value"].dropna().to_numpy(dtype=float)
                for grp in groups
            ]
            palette = _get_categorical_palette(len(groups))

            n_groups = len(groups)
            max_lbl_len = max(len(str(g)) for g in groups)
            fig_h = base_h if n_groups <= 6 else base_h * 1.15
            fig, ax = plt.subplots(figsize=(base_w, fig_h), layout="constrained")
            _style_axes(ax, grid_axis="y")

            positions = np.arange(1, n_groups + 1, dtype=float)
            bp_kwargs: Dict[str, Any] = {
                "positions": positions,
                "widths": 0.50,
                "patch_artist": True,
                "showfliers": False,
                "medianprops": {"color": _INK_DARK, "linewidth": 1.3},
                "whiskerprops": {"color": _INK_MUTED, "linewidth": 0.9},
                "capprops": {"color": _INK_MUTED, "linewidth": 0.9},
            }
            if _USE_BOXPLOT_ORIENTATION:
                bp_kwargs["orientation"] = "vertical"
            else:
                bp_kwargs["vert"] = True

            bp = ax.boxplot(group_arrays, **bp_kwargs)
            for patch, color in zip(bp["boxes"], palette):
                patch.set_facecolor(color)
                patch.set_alpha(0.32)
                patch.set_edgecolor(color)
                patch.set_linewidth(1.0)

            rng = np.random.default_rng(42)
            for pos, vals, color in zip(positions, group_arrays, palette):
                if vals.size == 0:
                    continue
                jitter = rng.uniform(-0.14, 0.14, size=vals.size)
                ax.scatter(
                    pos + jitter,
                    vals,
                    color=color,
                    s=24,
                    alpha=0.88,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=3,
                )

            non_empty = [arr for arr in group_arrays if arr.size >= 2]
            total_n = int(sum(arr.size for arr in group_arrays))
            subtitle = f"n = {total_n} samples across {n_groups} groups"
            all_vals = np.concatenate(non_empty) if non_empty else np.array([], dtype=float)
            has_variation = (
                all_vals.size > 1
                and bool(np.any(np.isfinite(all_vals)))
                and float(np.nanmax(all_vals)) > float(np.nanmin(all_vals))
            )
            if has_variation and len(non_empty) == 2:
                try:
                    stat, pval = scipy_stats.mannwhitneyu(non_empty[0], non_empty[1], alternative="two-sided")
                    if np.isfinite(stat) and np.isfinite(pval):
                        p_str = f"{pval:.3f}" if pval >= 0.001 else f"{pval:.2e}"
                        subtitle = f"Mann-Whitney U = {stat:.1f}, p = {p_str} (n = {total_n})"
                except ValueError:
                    pass
            elif has_variation and len(non_empty) >= 3:
                try:
                    stat, pval = scipy_stats.kruskal(*non_empty)
                    if np.isfinite(stat) and np.isfinite(pval):
                        p_str = f"{pval:.3f}" if pval >= 0.001 else f"{pval:.2e}"
                        subtitle = f"Kruskal-Wallis H = {stat:.2f}, p = {p_str} (n = {total_n})"
                except ValueError:
                    pass

            metric_display = format_metric_label(str(metric))
            _set_title_and_subtitle(ax, f"Alpha Diversity: {metric_display}", subtitle=subtitle)
            ax.set_ylabel(metric_display)
            ax.set_xlabel(group_col)

            wrapped = _wrap_labels(groups, width=14)
            tick_labels = [f"{w}\n(n={arr.size})" for w, arr in zip(wrapped, group_arrays)]
            ax.set_xticks(positions)
            if n_groups > 6 or max_lbl_len > 22:
                ax.set_xticklabels(tick_labels, rotation=28, ha="right")
            else:
                ax.set_xticklabels(tick_labels, rotation=0, ha="center")

            export_figure(fig, f"alpha_{metric}", output_dir, formats=formats, dpi=300)


@profile_memory
def plot_feature_importance(
    df_importance: pl.DataFrame,
    top_n: int = 20,
    title: str = "Feature Importance",
    output_dir: Path = Path("."),
    base_name: str = "feature_importance",
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    boruta_df: Optional[pl.DataFrame] = None,
    preset: str = "elsevier_double",
) -> None:
    """Plot top N ML feature importances or signed Lasso coefficients as a sorted lollipop chart."""
    if df_importance.is_empty():
        print("Warning: No features available for feature importance plot.")
        return

    val_col = "Importance" if "Importance" in df_importance.columns else "Coefficient"
    is_signed = val_col == "Coefficient"

    df_top = (
        df_importance
        .filter(pl.col(val_col).is_not_null())
        .with_columns(pl.col(val_col).abs().alias("abs_val"))
        .sort("abs_val", descending=True)
        .head(top_n)
    )
    if df_top.is_empty():
        print("Warning: No valid importance values available.")
        return

    pdf = df_top.to_pandas().iloc[::-1].reset_index(drop=True)
    raw_feats = pdf["Feature"].astype(str).tolist()
    disp_labels = deduplicate_labels([format_feature_label(f, max_len=46) for f in raw_feats])
    vals = pdf[val_col].to_numpy(dtype=float)
    y_pos = np.arange(len(pdf), dtype=float)

    decision_map: Dict[str, str] = {}
    if boruta_df is not None and not boruta_df.is_empty() and {"Feature", "Decision"}.issubset(boruta_df.columns):
        decision_map = {
            str(r["Feature"]): str(r["Decision"])
            for r in boruta_df.select(["Feature", "Decision"]).iter_rows(named=True)
        }

    decision_colors = {
        "Confirmed": "#009E73",
        "Tentative": "#E69F00",
        "Rejected": _NEUTRAL_GRAY,
    }

    if is_signed:
        colors = ["#0072B2" if v >= 0 else "#D55E00" for v in vals]
    elif decision_map:
        colors = [decision_colors.get(decision_map.get(f, "Rejected"), "#0072B2") for f in raw_feats]
    else:
        colors = ["#0072B2"] * len(vals)

    with publication_style(preset):
        base_w, _ = journal_figsize(preset, aspect=0.62)
        fig_h = max(3.6, len(pdf) * 0.24 + 1.2)
        fig, ax = plt.subplots(figsize=(base_w, fig_h), layout="constrained")
        _style_axes(ax, grid_axis="x")

        if is_signed:
            ax.axvline(0.0, color=_SPINE_COLOR, linewidth=0.75, linestyle="-", zorder=1)

        for y, v, c in zip(y_pos, vals, colors):
            ax.hlines(y=y, xmin=0.0, xmax=v, color=c, linewidth=1.6, alpha=0.82, zorder=2)
        ax.scatter(
            vals,
            y_pos,
            color=colors,
            s=42,
            edgecolors="white",
            linewidths=0.55,
            zorder=3,
        )

        max_abs = float(np.max(np.abs(vals))) if vals.size > 0 else 1.0
        if max_abs <= 0:
            max_abs = 1.0
        pad = max_abs * 0.035
        annot_pt = max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.7)
        for y, v in zip(y_pos, vals):
            ha = "left" if v >= 0 else "right"
            offset = pad if v >= 0 else -pad
            fmt_val = f"{v:+.3f}" if is_signed else f"{v:.3f}"
            ax.text(v + offset, y, fmt_val, va="center", ha=ha, fontsize=annot_pt, color=_INK_MUTED)

        if is_signed:
            ax.set_xlim(-max_abs * 1.24, max_abs * 1.24)
            legend_handles = [
                Patch(facecolor="#0072B2", label="Positive"),
                Patch(facecolor="#D55E00", label="Negative"),
            ]
            ax.legend(handles=legend_handles, bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
        else:
            ax.set_xlim(0.0, max_abs * 1.22)
            if decision_map:
                present = [k for k in ("Confirmed", "Tentative", "Rejected") if k in set(decision_map.get(f, "Rejected") for f in raw_feats)]
                handles = [Patch(facecolor=decision_colors[k], label=k) for k in present]
                ax.legend(
                    handles=handles,
                    title="Boruta Status",
                    bbox_to_anchor=(1.02, 1.0),
                    loc="upper left",
                    frameon=False,
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(disp_labels)
        ax.set_xlabel("Lasso Coefficient" if is_signed else "Random Forest Importance")

        n_shown = len(pdf)
        subtitle = f"Top {n_shown} of {df_importance.height} features (display labels shortened; raw keys preserved in TSV)"
        _set_title_and_subtitle(ax, f"{title} (Top {n_shown})", subtitle=subtitle)

        export_figure(fig, base_name, output_dir, formats=formats, dpi=300)


@profile_memory
def plot_boruta_selection(
    df_boruta: pl.DataFrame,
    rf_df: Optional[pl.DataFrame] = None,
    top_n: int = 20,
    title: str = "Boruta Feature Selection",
    output_dir: Path = Path("."),
    base_name: str = "boruta_importance",
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    preset: str = "elsevier_double",
) -> None:
    """Plot top Boruta-ranked features colored by Confirmed / Tentative / Rejected status."""
    if df_boruta.is_empty() or not {"Feature", "Decision"}.issubset(df_boruta.columns):
        print("Warning: Boruta selection table empty or missing required columns.")
        return

    decision_counts = {
        str(row["Decision"]): int(row["len"])
        for row in df_boruta.group_by("Decision").len().iter_rows(named=True)
    }
    n_conf = decision_counts.get("Confirmed", 0)
    n_tent = decision_counts.get("Tentative", 0)
    n_rej = decision_counts.get("Rejected", 0)

    has_rf = (
        rf_df is not None
        and not rf_df.is_empty()
        and {"Feature", "Importance"}.issubset(rf_df.columns)
    )

    if has_rf:
        joined = df_boruta.join(rf_df.select(["Feature", "Importance"]), on="Feature", how="left")
        joined = joined.with_columns(pl.col("Importance").fill_null(0.0))
        decision_order = (
            pl.when(pl.col("Decision") == "Confirmed").then(0)
            .when(pl.col("Decision") == "Tentative").then(1)
            .otherwise(2)
        )
        df_top = (
            joined
            .with_columns(decision_order.alias("_ord"))
            .sort(["_ord", "Importance"], descending=[False, True])
            .head(top_n)
        )
        score_col = "Importance"
        x_label = "Random Forest Importance (colored by Boruta decision)"
    else:
        rank_col = "Rank" if "Rank" in df_boruta.columns else None
        if rank_col:
            df_top = (
                df_boruta
                .sort(rank_col, descending=False)
                .head(top_n)
                .with_columns((1.0 / pl.col(rank_col).cast(pl.Float64).clip(lower_bound=1.0)).alias("Score"))
            )
        else:
            df_top = df_boruta.head(top_n).with_columns(pl.lit(1.0).alias("Score"))
        score_col = "Score"
        x_label = "Inverse Boruta Rank (1 / Rank)"

    pdf = df_top.to_pandas().iloc[::-1].reset_index(drop=True)
    raw_feats = pdf["Feature"].astype(str).tolist()
    disp_labels = deduplicate_labels([format_feature_label(f, max_len=46) for f in raw_feats])
    vals = pdf[score_col].to_numpy(dtype=float)
    decisions = pdf["Decision"].astype(str).tolist()
    y_pos = np.arange(len(pdf), dtype=float)

    decision_colors = {
        "Confirmed": "#009E73",
        "Tentative": "#E69F00",
        "Rejected": _NEUTRAL_GRAY,
    }
    colors = [decision_colors.get(d, _NEUTRAL_GRAY) for d in decisions]

    with publication_style(preset):
        base_w, _ = journal_figsize(preset, aspect=0.62)
        fig_h = max(3.6, len(pdf) * 0.24 + 1.2)
        fig, ax = plt.subplots(figsize=(base_w, fig_h), layout="constrained")
        _style_axes(ax, grid_axis="x")

        for y, v, c in zip(y_pos, vals, colors):
            ax.hlines(y=y, xmin=0.0, xmax=v, color=c, linewidth=1.6, alpha=0.84, zorder=2)
        ax.scatter(vals, y_pos, color=colors, s=42, edgecolors="white", linewidths=0.55, zorder=3)

        max_val = float(np.max(vals)) if vals.size > 0 else 1.0
        if max_val <= 0:
            max_val = 1.0
        pad = max_val * 0.035
        annot_pt = max(5.5, float(plt.rcParams.get("font.size", 7.5)) - 0.7)
        for y, v in zip(y_pos, vals):
            ax.text(v + pad, y, f"{v:.3f}", va="center", ha="left", fontsize=annot_pt, color=_INK_MUTED)
        ax.set_xlim(0.0, max_val * 1.22)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(disp_labels)
        ax.set_xlabel(x_label)

        handles = [
            Patch(facecolor=decision_colors[k], label=f"{k} ({decision_counts.get(k, 0)})")
            for k in ("Confirmed", "Tentative", "Rejected")
            if decision_counts.get(k, 0) > 0
        ]
        if handles:
            ax.legend(
                handles=handles,
                title="Boruta Decision",
                bbox_to_anchor=(1.02, 1.0),
                loc="upper left",
                frameon=False,
            )

        subtitle = f"Confirmed: {n_conf} | Tentative: {n_tent} | Rejected: {n_rej} (showing top {len(pdf)})"
        _set_title_and_subtitle(ax, title, subtitle=subtitle)

        export_figure(fig, base_name, output_dir, formats=formats, dpi=300)


@profile_memory
def plot_volcano(
    df_stats: pl.DataFrame,
    p_val_col: str = "p_value",
    effect_col: str = "test_statistic",
    p_threshold: float = 0.05,
    output_dir: Path = Path("."),
    base_name: str = "volcano_plot",
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    top_n_labels: int = 10,
    preset: str = "elsevier_double",
) -> None:
    """
    Create a differential effect / volcano plot with BH-FDR threshold and non-overlapping labels.

    Automatically prefers ``cliffs_delta`` (2-group signed effect size) or ``epsilon_sq``
    (multi-group Kruskal-Wallis effect size) when present in ``df_stats``, placing top-hit
    labels through ``label_points_no_overlap``.
    """
    if p_val_col not in df_stats.columns:
        print(f"Warning: Column '{p_val_col}' not found in stats table.")
        return

    resolved_effect = effect_col
    if effect_col == "test_statistic":
        if "cliffs_delta" in df_stats.columns and df_stats["cliffs_delta"].is_not_null().any():
            resolved_effect = "cliffs_delta"
        elif "epsilon_sq" in df_stats.columns and df_stats["epsilon_sq"].is_not_null().any():
            resolved_effect = "epsilon_sq"

    if resolved_effect not in df_stats.columns:
        print(f"Warning: Effect column '{resolved_effect}' not found in stats table.")
        return

    df_clean = df_stats.filter(
        pl.col(p_val_col).is_not_null()
        & pl.col(p_val_col).is_not_nan()
        & (pl.col(p_val_col) >= 0.0)
        & pl.col(resolved_effect).is_not_null()
        & pl.col(resolved_effect).is_not_nan()
    )
    if df_clean.is_empty():
        print("Warning: No valid p-values available for volcano plot.")
        return

    pos_vals = df_clean.filter(pl.col(p_val_col) > 0.0)[p_val_col]
    floor_p = max(1e-300, float(pos_vals.min()) * 0.1) if pos_vals.len() > 0 else 1e-300

    df_plot = df_clean.with_columns([
        (-pl.col(p_val_col).clip(lower_bound=floor_p).log10()).alias("log_p"),
        (pl.col(p_val_col) < p_threshold).alias("Significant"),
    ])

    pdf = df_plot.to_pandas()
    n_total = len(pdf)
    n_sig = int(pdf["Significant"].sum())
    is_signed = resolved_effect == "cliffs_delta"

    with publication_style(preset):
        fig, ax = plt.subplots(figsize=journal_figsize(preset, aspect=0.66), layout="constrained")
        _style_axes(ax, grid_axis="both")

        neg_log_thresh = -np.log10(p_threshold)
        ax.axhline(
            neg_log_thresh,
            color="#718096",
            linestyle="--",
            linewidth=0.85,
            alpha=0.85,
            label=f"{'FDR q' if p_val_col == 'q_value' else 'p'} = {p_threshold:g}",
            zorder=1,
        )

        if is_signed:
            ax.axvline(0.0, color="#CBD5E0", linestyle="-", linewidth=0.75, zorder=1)
            ns = pdf[~pdf["Significant"]]
            sig_pos = pdf[pdf["Significant"] & (pdf[resolved_effect] >= 0)]
            sig_neg = pdf[pdf["Significant"] & (pdf[resolved_effect] < 0)]

            if not ns.empty:
                ax.scatter(
                    ns[resolved_effect],
                    ns["log_p"],
                    color=_NEUTRAL_GRAY,
                    s=26,
                    alpha=0.62,
                    edgecolors="white",
                    linewidths=0.35,
                    label=f"Not significant ({len(ns)})",
                    zorder=2,
                )
            if not sig_pos.empty:
                ax.scatter(
                    sig_pos[resolved_effect],
                    sig_pos["log_p"],
                    color="#0072B2",
                    s=42,
                    alpha=0.9,
                    edgecolors="white",
                    linewidths=0.45,
                    label=f"Higher in Group 1 ({len(sig_pos)})",
                    zorder=3,
                )
            if not sig_neg.empty:
                ax.scatter(
                    sig_neg[resolved_effect],
                    sig_neg["log_p"],
                    color="#D55E00",
                    s=42,
                    alpha=0.9,
                    edgecolors="white",
                    linewidths=0.45,
                    label=f"Higher in Group 2 ({len(sig_neg)})",
                    zorder=3,
                )
            ax.set_xlim(-1.08, 1.08)
            x_label = "Cliff's Delta (Effect Size)"
        else:
            ns = pdf[~pdf["Significant"]]
            sig = pdf[pdf["Significant"]]
            if n_total <= 50:
                for row in pdf.itertuples(index=False):
                    x_v = float(getattr(row, resolved_effect))
                    y_v = float(row.log_p)
                    c = "#0072B2" if row.Significant else "#CBD5E0"
                    ax.vlines(x_v, 0.0, y_v, color=c, linewidth=0.8, alpha=0.45, zorder=1)

            if not ns.empty:
                ax.scatter(
                    ns[resolved_effect],
                    ns["log_p"],
                    color=_NEUTRAL_GRAY,
                    s=24 if n_total > 100 else 34,
                    alpha=0.60,
                    edgecolors="white",
                    linewidths=0.35,
                    label=f"Not significant ({len(ns)})",
                    zorder=2,
                )
            if not sig.empty:
                ax.scatter(
                    sig[resolved_effect],
                    sig["log_p"],
                    color="#0072B2",
                    s=40 if n_total > 100 else 48,
                    alpha=0.90,
                    edgecolors="white",
                    linewidths=0.45,
                    label=f"Significant ({len(sig)})",
                    zorder=3,
                )
            x_label = (
                "Epsilon-squared (ε², Effect Size)"
                if resolved_effect == "epsilon_sq"
                else "Test Statistic"
            )

        y_max = max(float(pdf["log_p"].max()), neg_log_thresh)
        ax.set_ylim(bottom=-0.04 * max(y_max, 1.0), top=y_max * 1.22 + 0.15)
        if not is_signed:
            x_min = min(0.0, float(pdf[resolved_effect].min()))
            x_max = float(pdf[resolved_effect].max())
            x_pad = max((x_max - x_min) * 0.08, 0.05)
            ax.set_xlim(x_min - x_pad * 0.5, x_max + x_pad)

        if "Feature" in pdf.columns and top_n_labels > 0:
            if n_sig > 0:
                to_label = (
                    pdf[pdf["Significant"]]
                    .assign(_abs_eff=lambda d: d[resolved_effect].abs())
                    .sort_values(["log_p", "_abs_eff"], ascending=[False, False])
                    .head(top_n_labels)
                )
                lbl_color = _INK_DARK
            else:
                to_label = (
                    pdf.assign(_abs_eff=lambda d: d[resolved_effect].abs())
                    .sort_values(["log_p", "_abs_eff"], ascending=[False, False])
                    .head(min(5, top_n_labels))
                )
                lbl_color = _INK_MUTED

            lbl_texts = [format_feature_label(str(f), max_len=36) for f in to_label["Feature"]]
            lbl_x = to_label[resolved_effect].to_numpy(dtype=float)
            lbl_y = to_label["log_p"].to_numpy(dtype=float)
            label_points_no_overlap(
                ax,
                lbl_texts,
                lbl_x,
                lbl_y,
                fontsize=max(5.8, float(plt.rcParams.get("font.size", 7.5)) - 0.8),
                color=lbl_color,
            )

        y_label = "-log10(FDR q-value)" if p_val_col == "q_value" else "-log10(p-value)"
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        thresh_lbl = f"FDR q < {p_threshold:g}" if p_val_col == "q_value" else f"p < {p_threshold:g}"
        if n_sig == 0:
            subtitle = f"0 / {n_total} features passed {thresh_lbl} (top nominal features labeled)"
        else:
            subtitle = f"{n_sig} / {n_total} features significant at {thresh_lbl}"
        _set_title_and_subtitle(ax, "Differential Feature Abundance", subtitle=subtitle)

        ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, frameon=False)

        export_figure(fig, base_name, output_dir, formats=formats, dpi=300)


@profile_memory
def plot_heatmap(
    df_wide_N_D: pl.DataFrame,
    metadata: Optional[pl.DataFrame] = None,
    sample_col: str = "Sample",
    group_col: Optional[str] = None,
    feature_list: Optional[List[str]] = None,
    top_n_features: int = 50,
    method: str = "ward",
    metric: str = "euclidean",
    output_dir: Path = Path("."),
    base_name: str = "heatmap_clustering",
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    title: Optional[str] = None,
    z_clip: float = 2.5,
    n_significant_fdr: Optional[int] = None,
    preset: str = "elsevier_double",
) -> None:
    """
    Generate a clustered heatmap with row-wise clipped Z-score scaling, Okabe-Ito
    group annotations, shortened feature display labels, and dynamic colorbar placement.
    """
    all_feat_cols = [c for c in df_wide_N_D.columns if c != sample_col]
    candidates = feature_list if feature_list else all_feat_cols

    final_feats = _filter_list_for_diversity(
        df_wide_N_D,
        candidates,
        top_n=top_n_features,
        max_per_taxon=3,
    )

    if not final_feats:
        print("Warning: No features selected for heatmap.")
        return

    df_subset = df_wide_N_D.select([sample_col] + final_feats)
    pdf = df_subset.to_pandas().set_index(sample_col)
    if pdf.empty:
        print("Warning: Empty matrix for heatmap.")
        return

    mat = pdf.T.to_numpy(dtype=float)
    row_mean = np.nanmean(mat, axis=1, keepdims=True)
    row_std = np.nanstd(mat, axis=1, ddof=0, keepdims=True)
    z_mat = np.where(row_std > 1e-12, (mat - row_mean) / row_std, 0.0)
    z_mat = np.nan_to_num(z_mat, nan=0.0, posinf=z_clip, neginf=-z_clip)
    z_mat = np.clip(z_mat, -z_clip, z_clip)

    display_feats = deduplicate_labels(
        [format_feature_label(f, max_len=46) for f in final_feats]
    )
    z_df = pdf.T.copy()
    z_df.iloc[:, :] = z_mat
    z_df.index = display_feats

    col_colors = None
    lut: Dict[str, Any] = {}
    if metadata is not None and group_col is not None and group_col in metadata.columns:
        meta_aligned = (
            metadata.filter(pl.col(sample_col).is_in(pdf.index.tolist()))
            .to_pandas()
            .set_index(sample_col)
            .reindex(pdf.index)
        )
        if group_col in meta_aligned.columns:
            groups = sorted(meta_aligned[group_col].dropna().astype(str).unique().tolist())
            palette = _get_categorical_palette(len(groups))
            lut = dict(zip(groups, palette))
            col_colors = meta_aligned[group_col].astype(str).map(lut)

    n_samples = len(pdf.index)
    n_feats = len(final_feats)
    show_sample_names = n_samples <= 45

    with publication_style(preset, overrides={"figure.constrained_layout.use": False}):
        base_w, _ = journal_figsize(preset, aspect=0.62)
        fig_w = max(base_w, min(14.0, 6.2 + 0.09 * n_samples))
        fig_h = max(5.4, min(18.0, 2.2 + 0.22 * n_feats))

        col_dendro_ratio = min(0.16, max(0.08, 1.1 / fig_h))
        cbar_h = max(0.07, min(0.13, col_dendro_ratio * 0.85))
        cbar_y = max(0.76, 0.96 - cbar_h)

        g = sns.clustermap(
            z_df,
            method=method,
            metric=metric,
            row_cluster=n_feats >= 2,
            col_cluster=n_samples >= 2,
            col_colors=col_colors,
            cmap="RdBu_r",
            vmin=-z_clip,
            vmax=z_clip,
            center=0.0,
            robust=True,
            yticklabels=True,
            xticklabels=show_sample_names,
            figsize=(fig_w, fig_h),
            dendrogram_ratio=(0.11, col_dendro_ratio),
            colors_ratio=0.028,
            cbar_pos=(0.01, cbar_y, 0.016, cbar_h),
            cbar_kws={
                "label": f"Row Z-score (CLR, +/-{z_clip:g})",
                "orientation": "vertical",
                "ticks": [-z_clip, 0.0, z_clip],
            },
            tree_kws={"linewidths": 0.85, "colors": _SPINE_COLOR},
        )

        g.ax_heatmap.set_xlabel("")
        g.ax_heatmap.set_ylabel("")
        g.ax_heatmap.tick_params(axis="both", which="both", length=2.2)

        base_pt = float(plt.rcParams.get("font.size", 7.5))
        if show_sample_names:
            plt.setp(g.ax_heatmap.get_xticklabels(), rotation=90, fontsize=max(5.5, base_pt - 0.8), color=_INK_DARK)

        y_fontsize = base_pt if n_feats <= 25 else (max(5.8, base_pt - 0.7) if n_feats <= 40 else max(5.2, base_pt - 1.3))
        plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=y_fontsize, color=_INK_DARK)

        if g.cax is not None:
            g.cax.tick_params(labelsize=max(5.8, base_pt - 0.5), colors=_INK_DARK)
            g.cax.yaxis.label.set_size(max(6.0, base_pt - 0.2))
            g.cax.yaxis.label.set_color(_INK_DARK)

        if col_colors is not None and lut:
            handles = [Patch(facecolor=color, edgecolor="white", label=label) for label, color in lut.items()]
            ncol = 1 if len(lut) <= 7 else 2
            g.ax_col_dendrogram.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                ncol=ncol,
                frameon=False,
                title=group_col,
                fontsize=max(6.0, base_pt - 0.2),
                title_fontsize=base_pt + 0.3,
            )

        if title is not None:
            resolved_title = title.format(n=n_feats) if "{n}" in title else title
        elif n_significant_fdr == 0:
            resolved_title = (
                f"Top {n_feats} Features by Nominal p-value (0 passed FDR q < 0.05)\n"
                f"Row-Standardized CLR Abundance (Z-score clipped +/-{z_clip:g})"
            )
        elif n_significant_fdr is not None and n_significant_fdr > 0:
            resolved_title = (
                f"Top {n_feats} Features by FDR q-value ({n_significant_fdr} passed FDR q < 0.05)\n"
                f"Row-Standardized CLR Abundance (Z-score clipped +/-{z_clip:g})"
            )
        else:
            resolved_title = (
                f"Top {n_feats} Features (Diversity Filtered)\n"
                f"Row-Standardized CLR Abundance (Z-score clipped +/-{z_clip:g})"
            )

        g.figure.suptitle(
            resolved_title,
            y=1.02,
            fontsize=float(plt.rcParams.get("axes.titlesize", 9.0)) + 1.0,
            fontweight="bold",
            color=_INK_DARK,
        )

        export_figure(g.figure, base_name, output_dir, formats=formats, dpi=300, tight_bbox=True)


@profile_memory
def plot_taxonomic_contribution(
    df_raw_wide: pl.DataFrame,
    sample_col: str = "Sample",
    top_n_pgpts: int = 12,
    top_n_taxa: int = 8,
    priority_pgpts: Optional[List[str]] = None,
    title: str = "Taxonomic Contributions to Top PGPTs",
    output_dir: Path = Path("."),
    base_name: str = "taxonomic_contribution",
    formats: Sequence[str] = DEFAULT_PLOT_FORMATS,
    preset: str = "elsevier_double",
) -> bool:
    """
    Generate a 100% horizontal stacked barplot showing the top driving taxa per top PGPT.

    Designed for stratified runs whose columns follow ``Taxon|PGPT`` naming. Computes
    relative taxonomic shares from raw non-negative abundances (not CLR log-ratios).
    Returns False without writing files if the input table is unstratified.
    """
    feat_cols = [c for c in df_raw_wide.columns if c != sample_col]
    if not feat_cols:
        return False

    parsed_cols: List[Tuple[str, str, str]] = []
    for col in feat_cols:
        taxon, pgpt = split_stratified_feature(col, split_char=SPLIT_CHAR)
        if taxon is not None:
            parsed_cols.append((col, taxon, pgpt))

    if not parsed_cols:
        return False

    col_names = [p[0] for p in parsed_cols]
    mat = np.clip(df_raw_wide.select(col_names).to_numpy().astype(float), 0.0, None)
    totals = np.nansum(mat, axis=0)

    agg_rows: Dict[Tuple[str, str], float] = {}
    pgpt_totals: Dict[str, float] = {}
    all_taxa = set()
    for (_, taxon, pgpt), val in zip(parsed_cols, totals):
        v = float(val)
        if v <= 0.0 or not np.isfinite(v):
            continue
        all_taxa.add(taxon)
        agg_rows[(taxon, pgpt)] = agg_rows.get((taxon, pgpt), 0.0) + v
        pgpt_totals[pgpt] = pgpt_totals.get(pgpt, 0.0) + v

    if not pgpt_totals:
        print("Warning: All stratified abundances are zero; skipping taxonomic contribution plot.")
        return False

    selected_pgpts: List[str] = []
    if priority_pgpts:
        for p in priority_pgpts:
            if p in pgpt_totals and p not in selected_pgpts:
                selected_pgpts.append(p)
                if len(selected_pgpts) >= top_n_pgpts:
                    break
    for p, _ in sorted(pgpt_totals.items(), key=lambda kv: kv[1], reverse=True):
        if p not in selected_pgpts:
            selected_pgpts.append(p)
            if len(selected_pgpts) >= top_n_pgpts:
                break

    if not selected_pgpts:
        return False

    taxon_totals_sel: Dict[str, float] = {}
    for (taxon, pgpt), val in agg_rows.items():
        if pgpt in selected_pgpts:
            taxon_totals_sel[taxon] = taxon_totals_sel.get(taxon, 0.0) + val

    sorted_taxa = [t for t, _ in sorted(taxon_totals_sel.items(), key=lambda kv: kv[1], reverse=True)]
    top_taxa = sorted_taxa[:top_n_taxa]
    has_other = len(sorted_taxa) > top_n_taxa

    ordered_pgpts = list(reversed(selected_pgpts))
    categories = top_taxa + (["Other Taxa"] if has_other else [])
    pct_matrix = np.zeros((len(ordered_pgpts), len(categories)), dtype=float)

    for r_idx, pgpt in enumerate(ordered_pgpts):
        denom = pgpt_totals.get(pgpt, 0.0)
        if denom <= 0:
            continue
        top_sum = 0.0
        for c_idx, taxon in enumerate(top_taxa):
            share = 100.0 * agg_rows.get((taxon, pgpt), 0.0) / denom
            pct_matrix[r_idx, c_idx] = share
            top_sum += share
        if has_other:
            pct_matrix[r_idx, -1] = max(0.0, 100.0 - top_sum)

    colors = _get_categorical_palette(len(top_taxa))
    if has_other:
        colors.append(_OTHER_TAXA_GRAY)

    disp_pgpts = deduplicate_labels([format_pgpt_name(p, max_len=42) for p in ordered_pgpts])
    disp_taxa = [
        "Other Taxa" if cat == "Other Taxa" else format_taxon_name(cat, max_len=28)
        for cat in categories
    ]

    with publication_style(preset):
        base_w, _ = journal_figsize(preset, aspect=0.62)
        fig_h = max(4.0, len(ordered_pgpts) * 0.32 + 1.3)
        fig, ax = plt.subplots(figsize=(base_w, fig_h), layout="constrained")
        _style_axes(ax, grid_axis="x")

        y_pos = np.arange(len(ordered_pgpts), dtype=float)
        left = np.zeros(len(ordered_pgpts), dtype=float)

        for c_idx, (taxon_lbl, color) in enumerate(zip(disp_taxa, colors)):
            widths = pct_matrix[:, c_idx]
            ax.barh(
                y_pos,
                widths,
                left=left,
                height=0.68,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                label=taxon_lbl,
                zorder=2,
            )
            left += widths

        ax.set_yticks(y_pos)
        ax.set_yticklabels(disp_pgpts)
        ax.set_xlim(0.0, 100.0)
        ax.set_xlabel("Relative Taxonomic Contribution (%)")

        n_samples = df_raw_wide.height
        subtitle = (
            f"Top {len(top_taxa)} of {len(all_taxa)} driving taxa across {n_samples} samples "
            f"(raw abundance share per PGPT)"
        )
        _set_title_and_subtitle(ax, title, subtitle=subtitle)

        ax.legend(
            title="Driving Taxa",
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            borderaxespad=0.0,
            frameon=False,
        )

        export_figure(fig, base_name, output_dir, formats=formats, dpi=300)
    return True
