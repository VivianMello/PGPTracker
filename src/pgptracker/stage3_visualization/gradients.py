"""
Environmental gradient correlation and PCA envfit analysis:
- 14a_pca_envfit_biplot: PCA ordination with projected environmental gradient vectors
  (OLS R^2 and F-test significance, scaled by sqrt(R^2)).
- 14b_gradient_pgpt_heatmap: Diverging Spearman r heatmap (numeric metadata x top PGPTs)
  marking q_FDR < 0.05 cells.
Also exports stage3_environmental_gradients.tsv.
"""

from __future__ import annotations

import logging
import math
import pathlib
import re
from typing import Dict, List, Optional, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from scipy.stats import f as f_dist
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from pgptracker.stage3_visualization.labels import clean_habitat_label, format_pgpt_name
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CMAP_DIVERGING,
    COL_AMBER,
    COL_SLATE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    RULE_HAIRLINE,
    assign_group_style,
    journal_figsize,
    preset_fonts,
    save_figure,
)

logger = logging.getLogger(__name__)

_ID_COL_RE = re.compile(r"(?:^|_)(?:sample|id|barcode|primer|seq|accession|sra|biosample|run)(?:$|_)", re.I)


def detect_numeric_metadata_cols(
    meta_df: Optional[pd.DataFrame],
    numeric_cols: Optional[Sequence[str]] = None,
    *,
    min_non_null: int = 3,
) -> List[str]:
    """
    Auto-detect valid numeric metadata columns (excluding IDs, barcodes, and constants
    with < 2 unique values or < min_non_null finite entries), or validate explicit numeric_cols.
    """
    if meta_df is None or meta_df.empty:
        return []

    candidates = list(numeric_cols) if numeric_cols else list(meta_df.columns)
    valid: List[str] = []
    for col in candidates:
        if col not in meta_df.columns:
            continue
        if numeric_cols is None and _ID_COL_RE.search(str(col)):
            continue
        series = pd.to_numeric(meta_df[col], errors="coerce")
        # Require at least half of non-null original values to be numeric when auto-detecting
        orig_non_null = meta_df[col].notna().sum()
        num_non_null = int(np.isfinite(series.to_numpy(dtype=float)).sum())
        if numeric_cols is None and (orig_non_null == 0 or num_non_null / orig_non_null < 0.8):
            continue
        if num_non_null < min_non_null:
            continue
        uniq = series.dropna().nunique()
        if uniq < 2:
            continue
        valid.append(str(col))
    return valid


def compute_environmental_gradients(
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    numeric_cols: Sequence[str],
) -> pd.DataFrame:
    """
    Compute pairwise Spearman r, p_value, and BH-FDR q_value between every numeric
    metadata column and every CLR PGPT row (dropping NaNs pairwise).
    """
    cols = ["Variable", "Feature", "Display_Name", "n", "spearman_r", "p_value", "q_value"]
    if clr_df is None or clr_df.empty or meta_df is None or not numeric_cols:
        return pd.DataFrame(columns=cols)

    common_samples = [c for c in clr_df.columns if c in meta_df.index]
    if len(common_samples) < 3:
        return pd.DataFrame(columns=cols)

    rows: List[Dict[str, object]] = []
    for var in numeric_cols:
        y_all = pd.to_numeric(meta_df.loc[common_samples, var], errors="coerce").to_numpy(dtype=float)
        for feat in clr_df.index:
            x_all = pd.to_numeric(clr_df.loc[feat, common_samples], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(x_all) & np.isfinite(y_all)
            n = int(mask.sum())
            if n < 3 or np.std(x_all[mask]) == 0.0 or np.std(y_all[mask]) == 0.0:
                continue
            res = spearmanr(x_all[mask], y_all[mask])
            rv = float(res.statistic)
            pv = float(res.pvalue)
            if np.isfinite(rv) and np.isfinite(pv):
                rows.append({
                    "Variable": str(var),
                    "Feature": str(feat),
                    "Display_Name": format_pgpt_name(str(feat)),
                    "n": n,
                    "spearman_r": rv,
                    "p_value": pv,
                })

    if not rows:
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(out["p_value"].to_numpy(dtype=float), method="fdr_bh")
    out["q_value"] = q_vals
    out = out.sort_values(["q_value", "p_value"], ascending=[True, True]).reset_index(drop=True)
    return out


def compute_envfit_vectors(
    pca_scores_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    numeric_cols: Sequence[str],
    pc_cols: tuple[str, str] = ("PC1", "PC2"),
) -> pd.DataFrame:
    """
    Compute vegan envfit-style OLS projection of each numeric metadata variable onto
    (PC1, PC2) after dropping NaN rows. Returns unit vector components (vec_x, vec_y),
    R2, F-statistic, p_value, and BH-FDR q_value.
    """
    cols = ["Variable", "n", "vec_x", "vec_y", "r_squared", "f_stat", "p_value", "q_value"]
    if pca_scores_df is None or pca_scores_df.empty or meta_df is None or not numeric_cols:
        return pd.DataFrame(columns=cols)

    df = pca_scores_df.copy()
    if "Sample" in df.columns:
        df = df.set_index("Sample")
    elif "#SampleID" in df.columns:
        df = df.set_index("#SampleID")
    df.index = df.index.astype(str)

    if pc_cols[0] not in df.columns or pc_cols[1] not in df.columns:
        return pd.DataFrame(columns=cols)

    meta = meta_df.copy()
    meta.index = meta.index.astype(str)
    common = [s for s in df.index if s in meta.index]
    if len(common) < 4:
        return pd.DataFrame(columns=cols)

    coords_all = df.loc[common, list(pc_cols)].to_numpy(dtype=float)
    rows: List[Dict[str, object]] = []

    for var in numeric_cols:
        if var not in meta.columns:
            continue
        y_all = pd.to_numeric(meta.loc[common, var], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(y_all) & np.isfinite(coords_all).all(axis=1)
        n = int(mask.sum())
        if n < 4:
            continue
        X = coords_all[mask]
        y = y_all[mask]
        if np.std(y) == 0.0:
            continue

        # Centered OLS: y ~ b1*PC1 + b2*PC2 + b0
        Xc = X - X.mean(axis=0)
        yc = y - y.mean()
        beta, _, _, _ = np.linalg.lstsq(Xc, yc, rcond=None)
        y_hat = Xc @ beta
        ss_tot = float(np.sum(yc ** 2))
        ss_res = float(np.sum((yc - y_hat) ** 2))
        if ss_tot <= 0.0:
            continue
        r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))

        # Unit vector pointing in direction of steepest increase
        norm = float(np.linalg.norm(beta))
        if norm > 0.0:
            vx, vy = float(beta[0] / norm), float(beta[1] / norm)
        else:
            vx, vy = 0.0, 0.0

        # Overall F-test with k=2 predictors
        k = 2
        df_res = n - k - 1
        if df_res > 0 and ss_res > 0.0:
            f_stat = float(((ss_tot - ss_res) / k) / (ss_res / df_res))
            p_val = float(f_dist.sf(f_stat, k, df_res))
        elif ss_res == 0.0 and r2 >= 1.0 - 1e-12:
            f_stat = float("inf")
            p_val = 0.0
        else:
            f_stat = 0.0
            p_val = 1.0

        rows.append({
            "Variable": str(var),
            "n": n,
            "vec_x": vx,
            "vec_y": vy,
            "r_squared": r2,
            "f_stat": f_stat,
            "p_value": p_val,
        })

    if not rows:
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(out["p_value"].to_numpy(dtype=float), method="fdr_bh")
    out["q_value"] = q_vals
    out = out.sort_values("r_squared", ascending=False).reset_index(drop=True)
    return out


def build_environmental_gradients(
    clr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    pca_scores_df: Optional[pd.DataFrame] = None,
    pca_variance_df: Optional[pd.DataFrame] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    max_pgpts: int = 20,
    stem_biplot: str = "14a_pca_envfit_biplot",
    stem_heatmap: str = "14b_gradient_pgpt_heatmap",
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """
    Compute environmental gradient correlations and export:
    - stage3_environmental_gradients.tsv
    - 14a_pca_envfit_biplot (when pca_scores_df is available)
    - 14b_gradient_pgpt_heatmap
    Skips cleanly with a log note and returns [] if zero valid numeric columns exist.
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_cols = detect_numeric_metadata_cols(meta_df, numeric_cols=numeric_cols)
    if not valid_cols:
        logger.info("Skipping environmental gradients (0 valid numeric metadata columns).")
        return []

    grad_df = compute_environmental_gradients(clr_df, meta_df, valid_cols)
    if grad_df.empty:
        logger.info("Skipping environmental gradients (no valid pairwise correlations).")
        return []

    grad_df.to_csv(out_dir / "stage3_environmental_gradients.tsv", sep="\t", index=False)

    fonts = preset_fonts(journal)
    written: List[pathlib.Path] = []

    # 14a: PCA envfit biplot
    if pca_scores_df is not None and not pca_scores_df.empty:
        envfit_df = compute_envfit_vectors(pca_scores_df, meta_df, valid_cols)
        if not envfit_df.empty:
            written += _plot_pca_envfit(
                pca_scores_df, meta_df, group_col, envfit_df, out_dir,
                pca_variance_df=pca_variance_df,
                stem=stem_biplot, fonts=fonts, journal=journal, formats=formats, dpi=dpi,
            )

    # 14b: Diverging Spearman correlation heatmap
    written += _plot_gradient_heatmap(
        grad_df, out_dir,
        max_pgpts=max_pgpts,
        stem=stem_heatmap, fonts=fonts, journal=journal, formats=formats, dpi=dpi,
    )
    return written


def _plot_pca_envfit(
    pca_scores_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    envfit_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    pca_variance_df: Optional[pd.DataFrame],
    stem: str,
    fonts: Dict[str, float],
    journal: str,
    formats: Sequence[str],
    dpi: int,
) -> List[pathlib.Path]:
    df = pca_scores_df.copy()
    if "Sample" in df.columns:
        df = df.set_index("Sample")
    elif "#SampleID" in df.columns:
        df = df.set_index("#SampleID")
    df.index = df.index.astype(str)

    meta = meta_df.copy()
    meta.index = meta.index.astype(str)
    common = [s for s in df.index if s in meta.index]
    coords = df.loc[common, ["PC1", "PC2"]]
    grps = meta.loc[common, group_col].astype(str) if group_col in meta.columns else pd.Series(["All"] * len(common), index=common)

    unique_groups = sorted(grps.dropna().unique().tolist())
    g_styles = assign_group_style(unique_groups)

    w_in, h_in = journal_figsize(journal, aspect=0.72)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
    ax.set_facecolor(BG_WHITE)
    ax.axhline(0, color=RULE_HAIRLINE, lw=0.7, zorder=1)
    ax.axvline(0, color=RULE_HAIRLINE, lw=0.7, zorder=1)

    for grp in unique_groups:
        mask = grps == grp
        st = g_styles[grp]
        ax.scatter(
            coords.loc[mask, "PC1"], coords.loc[mask, "PC2"],
            s=36, c=st["color"], marker=st["marker"],
            edgecolors=BG_WHITE, lw=0.5, alpha=0.86,
            label=clean_habitat_label(grp), zorder=3,
        )

    # Scale envfit arrows proportionally to sqrt(R2) relative to axis bounds so none clip off-screen
    x_half = max(float(np.abs(coords["PC1"]).max()), 1.0)
    y_half = max(float(np.abs(coords["PC2"]).max()), 1.0)
    arrow_scale = 0.68 * min(x_half, y_half)

    texts = []
    max_ax_x = x_half
    max_ax_y = y_half
    for row in envfit_df.itertuples():
        length = math.sqrt(max(0.0, float(row.r_squared))) * arrow_scale
        dx, dy = float(row.vec_x) * length, float(row.vec_y) * length
        max_ax_x = max(max_ax_x, abs(dx) * 1.15)
        max_ax_y = max(max_ax_y, abs(dy) * 1.15)
        is_sig = float(row.q_value) < 0.05
        col = COL_AMBER if is_sig else COL_SLATE
        ax.annotate(
            "",
            xy=(dx, dy),
            xytext=(0.0, 0.0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": col,
                "lw": 1.4 if is_sig else 0.9,
                "alpha": 0.92 if is_sig else 0.65,
            },
            zorder=4,
        )
        lbl = f"{row.Variable} (R²={row.r_squared:.2f}{'*' if is_sig else ''})"
        texts.append(
            ax.text(dx * 1.08, dy * 1.08, lbl, fontsize=max(5.6, fonts["tick_pt"] - 0.7),
                    color=INK_PRIMARY if is_sig else INK_SECONDARY,
                    weight="bold" if is_sig else "normal", zorder=5)
        )
    ax.set_xlim(min(float(coords["PC1"].min()), -max_ax_x * 0.25) - 0.08 * x_half, max(float(coords["PC1"].max()), max_ax_x) + 0.14 * x_half)
    ax.set_ylim(min(float(coords["PC2"].min()), -max_ax_y) - 0.12 * y_half, max(float(coords["PC2"].max()), max_ax_y) + 0.12 * y_half)
    if texts:
        try:
            adjust_text(texts, ax=ax, expand=(1.15, 1.2))
        except Exception:
            pass

    pc1_pct = pc2_pct = None
    if pca_variance_df is not None and not pca_variance_df.empty:
        var_col = next((c for c in pca_variance_df.columns if "var" in c.lower() or "prop" in c.lower()), None)
        if var_col and len(pca_variance_df) >= 2:
            v1, v2 = float(pca_variance_df[var_col].iloc[0]), float(pca_variance_df[var_col].iloc[1])
            scale = 100.0 if max(v1, v2) <= 1.0 else 1.0
            pc1_pct, pc2_pct = v1 * scale, v2 * scale

    ax.set_xlabel(f"PC1 ({pc1_pct:.1f}%)" if pc1_pct is not None else "PC1", fontsize=fonts["label_pt"], color=INK_PRIMARY)
    ax.set_ylabel(f"PC2 ({pc2_pct:.1f}%)" if pc2_pct is not None else "PC2", fontsize=fonts["label_pt"], color=INK_PRIMARY)
    ax.tick_params(labelsize=fonts["tick_pt"], colors=INK_SECONDARY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE_HAIRLINE)
    ax.spines["bottom"].set_color(RULE_HAIRLINE)

    n_sig = int((envfit_df["q_value"] < 0.05).sum())
    fig.text(0.03, 0.98, "PCA ordination with environmental gradient vectors",
             fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.925,
             f"Arrow length proportional to sqrt(R²); orange arrows indicate q_FDR < 0.05 ({n_sig}/{len(envfit_df)} variables)",
             fontsize=max(6.2, fonts["base_pt"] - 0.6), color=INK_SECONDARY, ha="left", va="top")

    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.15),
        ncol=min(5, max(2, len(unique_groups))), frameon=False,
        fontsize=max(5.5, fonts["legend_pt"] - 0.5), labelcolor=INK_SECONDARY,
    )
    fig.subplots_adjust(top=0.84, bottom=0.22, left=0.10, right=0.96)
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def _plot_gradient_heatmap(
    grad_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    max_pgpts: int,
    stem: str,
    fonts: Dict[str, float],
    journal: str,
    formats: Sequence[str],
    dpi: int,
) -> List[pathlib.Path]:
    # Select top PGPTs ranked by strongest |spearman_r| across variables
    top_feats = (
        grad_df.assign(_abs_r=grad_df["spearman_r"].abs())
        .groupby("Feature")["_abs_r"]
        .max()
        .sort_values(ascending=False)
        .head(max_pgpts)
        .index.tolist()
    )
    sub = grad_df[grad_df["Feature"].isin(top_feats)].copy()
    r_mat = sub.pivot_table(index="Feature", columns="Variable", values="spearman_r", aggfunc="first").reindex(top_feats)
    q_mat = sub.pivot_table(index="Feature", columns="Variable", values="q_value", aggfunc="first").reindex(top_feats)

    display_rows = [format_pgpt_name(f) for f in r_mat.index]
    n_rows, n_cols = r_mat.shape
    aspect = min(1.05, max(0.48, 0.042 * n_rows + 0.24))
    w_in, h_in = journal_figsize(journal, aspect=aspect)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)

    norm = mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    im = ax.imshow(r_mat.to_numpy(dtype=float), cmap=CMAP_DIVERGING, norm=norm, aspect="auto")

    # Crisp significance markers for q_FDR < 0.05
    q_vals = q_mat.to_numpy(dtype=float)
    r_vals = r_mat.to_numpy(dtype=float)
    for i in range(n_rows):
        for j in range(n_cols):
            if np.isfinite(q_vals[i, j]) and q_vals[i, j] < 0.05:
                txt_col = BG_WHITE if abs(r_vals[i, j]) >= 0.55 else INK_PRIMARY
                ax.text(j, i, "*", ha="center", va="center", color=txt_col,
                        fontsize=max(7.0, fonts["base_pt"] + 0.8), weight="bold")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([str(c) for c in r_mat.columns], rotation=28, ha="right",
                       fontsize=max(5.8, fonts["tick_pt"] - 0.3), color=INK_PRIMARY)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(display_rows, fontsize=max(5.5, fonts["tick_pt"] - 0.5), color=INK_PRIMARY)

    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color=BG_WHITE, linestyle="-", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)

    cb = fig.colorbar(im, ax=ax, shrink=0.72, pad=0.03)
    cb.ax.tick_params(labelsize=max(5.5, fonts["tick_pt"] - 0.6), color=INK_MUTED, labelcolor=INK_SECONDARY)
    cb.outline.set_edgecolor(RULE_HAIRLINE)
    cb.set_label("Spearman r", fontsize=max(6.0, fonts["tick_pt"] - 0.2), color=INK_PRIMARY)

    n_sig = int((sub["q_value"] < 0.05).sum())
    fig.text(0.03, 0.98, "Environmental gradient correlations with PGPTs",
             fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.925,
             f"Top {n_rows} PGPTs vs {n_cols} numeric metadata variables (* denotes q_FDR < 0.05; {n_sig} significant pairs)",
             fontsize=max(6.2, fonts["base_pt"] - 0.6), color=INK_SECONDARY, ha="left", va="top")

    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.28, right=0.91)
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
