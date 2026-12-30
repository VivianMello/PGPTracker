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
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.patches import ConnectionPatch
from scipy.stats import f as f_dist
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from pgptracker.stage3_visualization.labels import (
    LV2_META,
    format_metadata_var,
    format_pgpt_name,
    get_lv2_category,
    load_plabase_lv3_to_lv2,
    format_unique_group_labels,
)
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CMAP_DIVERGING,
    COL_AMBER,
    COL_MAGENTA,
    COL_SLATE,
    COL_TURQUOISE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    JOURNAL_PRESETS,
    RULE_HAIRLINE,
    ZOOM_EDGE,
    ZOOM_FILL,
    assign_group_style,
    compute_legend_ncols,
    journal_figsize,
    preset_fonts,
    save_figure,
)

logger = logging.getLogger(__name__)

_ID_COL_RE = re.compile(
    r"(?:^|_)(?:sample|id|barcode|primer|seq|accession|sra|biosample|run|"
    r"replicate|rep|batch|plot|block|index|well|plate|lane|"
    r"base_count|read_count)(?:$|_)",
    re.I,
)


def detect_numeric_metadata_cols(
    meta_df: Optional[pd.DataFrame],
    numeric_cols: Optional[Sequence[str]] = None,
    *,
    min_non_null: int = 10,
) -> List[str]:
    """
    Auto-detect valid numeric metadata columns (excluding IDs, technical replicates,
    barcodes, constants with < 2 unique values, or < min_non_null finite entries),
    or validate explicit numeric_cols.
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
        # Require at least 80% of non-null original values to be numeric when auto-detecting
        orig_non_null = meta_df[col].notna().sum()
        num_non_null = int(np.isfinite(series.to_numpy(dtype=float)).sum())
        if numeric_cols is None and (orig_non_null == 0 or num_non_null / orig_non_null < 0.8):
            continue
        min_req = min_non_null if numeric_cols is None else 3
        if num_non_null < min_req:
            logger.info("Skipping metadata column '%s' (n=%d < %d).", col, num_non_null, min_req)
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
    *,
    min_n: int = 10,
) -> pd.DataFrame:
    """
    Compute vegan envfit-style OLS projection of each numeric metadata variable onto
    (PC1, PC2) after dropping NaN rows. Skips variables with fewer than min_n valid
    observations (default 10) to avoid overfitting 2-predictor OLS (e.g. n=4 -> df_res=1).
    Returns unit vector components (vec_x, vec_y), R2, F-statistic, p_value, and BH-FDR q_value.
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
    if len(common) < max(4, min_n):
        return pd.DataFrame(columns=cols)

    coords_all = df.loc[common, list(pc_cols)].to_numpy(dtype=float)
    rows: List[Dict[str, object]] = []

    for var in numeric_cols:
        if var not in meta.columns:
            continue
        y_all = pd.to_numeric(meta.loc[common, var], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(y_all) & np.isfinite(coords_all).all(axis=1)
        n = int(mask.sum())
        if n < max(4, min_n):
            logger.info("Skipping envfit OLS for '%s' (n=%d < %d).", var, n, max(4, min_n))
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
                clr_df=clr_df,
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
    clr_df: Optional[pd.DataFrame] = None,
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
    grps = (
        meta.loc[common, group_col].astype(str)
        if group_col in meta.columns
        else pd.Series(["All"] * len(common), index=common)
    )

    # Canonical group order matches ordination.py (03) and trees.py (12)
    unique_groups = sorted(grps.dropna().unique().tolist())
    emp_pref = [
        "dry lake",
        "agricultural soil",
        "plant-associated habitat",
        "biofilter",
        "extreme high temperature habitat",
    ]
    if all(g in unique_groups for g in emp_pref):
        unique_groups = emp_pref + [g for g in unique_groups if g not in emp_pref]
    g_styles = assign_group_style(unique_groups)

    # Detect outlier compression along PC1 (same rule as ordination.py)
    plot_df = coords.copy()
    plot_df["_grp"] = grps
    group_medians = plot_df.groupby("_grp")["PC1"].median()
    core_span = max(1e-6, float(plot_df["PC1"].quantile(0.90) - plot_df["PC1"].quantile(0.10)))
    full_span = max(1e-6, float(plot_df["PC1"].max() - plot_df["PC1"].min()))
    outlier_groups = [
        g for g in unique_groups
        if abs(float(group_medians[g]) - float(plot_df["PC1"].median())) > 2.2 * core_span
    ]
    use_zoom = bool(outlier_groups) and (full_span > 2.5 * core_span)

    # Extract % variance from pca_variance_df (or compute from clr_df for legacy Stage 2 runs)
    pc1_pct = pc2_pct = None
    if pca_variance_df is not None and not pca_variance_df.empty and len(pca_variance_df) >= 2:
        var_col = (
            "explained_variance_ratio"
            if "explained_variance_ratio" in pca_variance_df.columns
            else next((c for c in pca_variance_df.columns if "var" in c.lower() or "prop" in c.lower()), None)
        )
        if var_col is not None:
            v1, v2 = float(pca_variance_df[var_col].iloc[0]), float(pca_variance_df[var_col].iloc[1])
            scale = 100.0 if max(v1, v2) <= 1.0 else 1.0
            pc1_pct, pc2_pct = v1 * scale, v2 * scale
    elif clr_df is not None and not clr_df.empty:
        try:
            from sklearn.decomposition import PCA as _PCA

            common_clr = [s for s in common if s in clr_df.columns]
            if len(common_clr) >= 2 and clr_df.shape[0] >= 2:
                _pca = _PCA(n_components=2, random_state=42).fit(clr_df[common_clr].T.to_numpy(dtype=float))
                pc1_pct = float(_pca.explained_variance_ratio_[0]) * 100.0
                pc2_pct = float(_pca.explained_variance_ratio_[1]) * 100.0
        except Exception:
            pass

    w_in, h_in = journal_figsize(journal, aspect=0.62 if use_zoom else 0.72)
    if use_zoom:
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(w_in, h_in), facecolor=BG_WHITE,
            gridspec_kw={"width_ratios": [1.0, 1.32], "wspace": 0.24},
        )
    else:
        fig, ax_a = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
        ax_b = ax_a

    # Core zoom bounds
    core_df = plot_df[~plot_df["_grp"].isin(outlier_groups)] if use_zoom else plot_df
    c_xmin, c_xmax = float(core_df["PC1"].min()), float(core_df["PC1"].max())
    c_ymin, c_ymax = float(core_df["PC2"].min()), float(core_df["PC2"].max())
    pad_x = max(0.35, (c_xmax - c_xmin) * 0.22)
    pad_y = max(0.25, (c_ymax - c_ymin) * 0.14)
    zx0, zx1 = c_xmin - pad_x, c_xmax + pad_x
    zy0, zy1 = c_ymin - pad_y, c_ymax + pad_y

    if use_zoom:
        ax_a.add_patch(
            mpatches.Rectangle(
                (zx0, zy0), zx1 - zx0, zy1 - zy0,
                facecolor=ZOOM_FILL, edgecolor=ZOOM_EDGE, lw=0.75, ls="--", alpha=0.75, zorder=0,
            )
        )

    unique_labels = format_unique_group_labels(unique_groups, max_chars=24)
    for grp in unique_groups:
        mask = grps == grp
        st = g_styles[grp]
        n_g = int(mask.sum())
        ax_a.scatter(
            coords.loc[mask, "PC1"], coords.loc[mask, "PC2"],
            s=32, c=st["color"], marker=st["marker"],
            edgecolors=BG_WHITE, lw=0.45, alpha=0.88,
            label=f"{unique_labels[grp]} (n={n_g})", zorder=3,
        )
        if use_zoom and grp not in outlier_groups:
            ax_b.scatter(
                coords.loc[mask, "PC1"], coords.loc[mask, "PC2"],
                s=36, c=st["color"], marker=st["marker"],
                edgecolors=BG_WHITE, lw=0.45, alpha=0.88, zorder=3,
            )

    if use_zoom:
        for grp in outlier_groups:
            ot = plot_df[plot_df["_grp"] == grp]
            note = f"{unique_labels[grp]} (n={len(ot)})"
            ax_a.text(
                float(ot["PC1"].mean()), float(ot["PC2"].max()) + 0.35,
                note, ha="center", va="bottom",
                fontsize=max(5.5, fonts["label_pt"] - 0.8),
                color=g_styles[grp]["color"], weight="medium",
            )

    # Project envfit vectors onto target panel (ax_b when zoomed)
    target_ax = ax_b if use_zoom else ax_a
    x_span = (zx1 - zx0) if use_zoom else max(float(coords["PC1"].max() - coords["PC1"].min()), 1.0)
    y_span = (zy1 - zy0) if use_zoom else max(float(coords["PC2"].max() - coords["PC2"].min()), 1.0)
    arrow_scale = 0.42 * min(x_span, y_span)

    cx0 = (zx0 + zx1) / 2.0 if use_zoom else 0.0
    cy0 = (zy0 + zy1) / 2.0 if use_zoom else 0.0

    texts = []
    for row in envfit_df.itertuples():
        length = math.sqrt(max(0.0, float(row.r_squared))) * arrow_scale
        dx, dy = float(row.vec_x) * length, float(row.vec_y) * length
        is_sig = float(row.q_value) < 0.05
        col = COL_AMBER if is_sig else COL_SLATE
        target_ax.annotate(
            "",
            xy=(cx0 + dx, cy0 + dy),
            xytext=(cx0, cy0),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.38,head_width=0.20",
                "color": col,
                "lw": 1.35 if is_sig else 0.85,
                "alpha": 0.92 if is_sig else 0.65,
            },
            zorder=4,
        )
        disp = format_metadata_var(row.Variable, n=int(row.n))
        lbl = f"{disp}\nR²={row.r_squared:.2f}{'*' if is_sig else ''}"
        texts.append(
            target_ax.text(
                cx0 + dx * 1.12, cy0 + dy * 1.12, lbl,
                fontsize=max(5.0, fonts["tick_pt"] - 1.2),
                color=INK_PRIMARY if is_sig else INK_SECONDARY,
                weight="bold" if is_sig else "normal",
                bbox={"boxstyle": "round,pad=0.14", "fc": BG_WHITE, "ec": "none", "alpha": 0.85},
                zorder=6,
            )
        )

    all_axes = (ax_a, ax_b) if use_zoom else (ax_a,)
    for ax in all_axes:
        ax.set_facecolor(BG_WHITE)
        ax.axhline(0, color=RULE_HAIRLINE, lw=0.65, ls=":", zorder=0)
        ax.axvline(0, color=RULE_HAIRLINE, lw=0.65, ls=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(INK_MUTED)
        ax.spines["bottom"].set_color(INK_MUTED)
        ax.tick_params(labelsize=fonts["tick_pt"], colors=INK_SECONDARY)

    pc1_lbl = f"PC1 ({pc1_pct:.1f}% variance)" if pc1_pct is not None else "PC1"
    pc2_lbl = f"PC2 ({pc2_pct:.1f}% variance)" if pc2_pct is not None else "PC2"

    if use_zoom:
        full_pad_x = max(0.6, full_span * 0.08)
        ax_a.set_xlim(float(plot_df["PC1"].min()) - full_pad_x, max(zx1 + 0.35, float(plot_df["PC1"].max()) + 0.5))
        ax_a.set_ylim(min(zy0 - 0.25, float(plot_df["PC2"].min()) - 0.35), max(zy1 + 0.35, float(plot_df["PC2"].max()) + 0.45))
        ax_a.set_xlabel(pc1_lbl, fontsize=fonts["label_pt"], color=INK_PRIMARY)
        ax_a.set_ylabel(pc2_lbl, fontsize=fonts["label_pt"], color=INK_PRIMARY)
        ax_a.set_title(f"a   Full ordination space (n = {len(plot_df)})", loc="left",
                       fontsize=fonts["label_pt"] + 0.4, weight="bold", color=INK_PRIMARY)

        ax_b.set_xlim(zx0 - 0.18 * x_span, zx1 + 0.26 * x_span)
        ax_b.set_ylim(zy0 - 0.14 * y_span, zy1 + 0.14 * y_span)
        ax_b.set_xlabel(pc1_lbl, fontsize=fonts["label_pt"], color=INK_PRIMARY)
        ax_b.set_ylabel("", fontsize=fonts["label_pt"], color=INK_PRIMARY)
        var_word = "variable" if len(envfit_df) == 1 else "variables"
        ax_b.set_title(f"b   Core zoom + envfit vectors ({len(envfit_df)} {var_word})", loc="left",
                       fontsize=fonts["label_pt"] + 0.4, weight="bold", color=INK_PRIMARY)
        for y_box, y_axb in ((zy1, 1.0), (zy0, 0.0)):
            fig.add_artist(
                ConnectionPatch(
                    xyA=(zx1, y_box), coordsA=ax_a.transData,
                    xyB=(0.0, y_axb), coordsB=ax_b.transAxes,
                    color="#94A3B8", lw=0.75, ls=":", clip_on=False, zorder=1,
                )
            )
    else:
        ax_a.set_xlim(float(coords["PC1"].min()) - 0.18 * x_span, float(coords["PC1"].max()) + 0.22 * x_span)
        ax_a.set_ylim(float(coords["PC2"].min()) - 0.18 * y_span, float(coords["PC2"].max()) + 0.18 * y_span)
        ax_a.set_xlabel(pc1_lbl, fontsize=fonts["label_pt"], color=INK_PRIMARY)
        ax_a.set_ylabel(pc2_lbl, fontsize=fonts["label_pt"], color=INK_PRIMARY)

    if texts:
        try:
            adjust_text(
                texts,
                x=coords["PC1"].to_numpy(dtype=float),
                y=coords["PC2"].to_numpy(dtype=float),
                ax=target_ax,
                arrowprops={"arrowstyle": "-", "color": INK_MUTED, "lw": 0.45, "alpha": 0.75},
                expand=(1.25, 1.40),
                force_text=(0.60, 0.75),
                force_static=(0.35, 0.45),
                ensure_inside_axes=True,
                iter_lim=200,
            )
        except Exception:
            pass

    n_sig = int((envfit_df["q_value"] < 0.05).sum())
    fig.text(0.03, 0.98, "PCA ordination with environmental gradient vectors",
             fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.925,
             f"Arrow length proportional to sqrt(R²); orange arrows indicate q_FDR < 0.05 ({n_sig}/{len(envfit_df)} variables)",
             fontsize=max(6.2, fonts["base_pt"] - 0.6), color=INK_SECONDARY, ha="left", va="top")

    handles, labels_leg = ax_a.get_legend_handles_labels()
    leg_fs = max(5.5, fonts["legend_pt"] - 0.5)
    leg_ncols = compute_legend_ncols(
        labels_leg,
        max_width_mm=JOURNAL_PRESETS[journal]["width_mm"] - 14.0,
        font_pt=leg_fs,
        min_cols=1,
        max_cols=5,
    )
    n_leg_rows = math.ceil(len(labels_leg) / leg_ncols) if labels_leg else 1
    fig.legend(
        handles, labels_leg,
        loc="lower center", bbox_to_anchor=(0.5, 0.015),
        ncol=leg_ncols, frameon=False,
        fontsize=leg_fs, labelcolor=INK_SECONDARY,
        handletextpad=0.3, columnspacing=1.0,
    )
    fig.subplots_adjust(top=0.82, bottom=0.19 + 0.035 * max(0, n_leg_rows - 1), left=0.09, right=0.97)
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
    top_max_r = (
        grad_df.assign(_abs_r=grad_df["spearman_r"].abs())
        .groupby("Feature")["_abs_r"]
        .max()
        .sort_values(ascending=False)
        .head(max_pgpts)
    )
    lv3_map = load_plabase_lv3_to_lv2()
    lv2_order = {k: i for i, k in enumerate(LV2_META.keys())}
    feat_meta = pd.DataFrame({
        "Feature": top_max_r.index,
        "max_r": top_max_r.values,
        "Lv2": [get_lv2_category(f, lv3_map) for f in top_max_r.index],
    })
    feat_meta["_ord"] = feat_meta["Lv2"].map(lambda k: lv2_order.get(k, len(lv2_order)))
    feat_meta = feat_meta.sort_values(["_ord", "max_r"], ascending=[True, False]).reset_index(drop=True)
    top_feats = feat_meta["Feature"].tolist()

    sub = grad_df[grad_df["Feature"].isin(top_feats)].copy()
    r_mat = sub.pivot_table(index="Feature", columns="Variable", values="spearman_r", aggfunc="first").reindex(top_feats)
    q_mat = sub.pivot_table(index="Feature", columns="Variable", values="q_value", aggfunc="first").reindex(top_feats)
    var_n = sub.groupby("Variable")["n"].max().to_dict() if "n" in sub.columns else {}

    display_rows = [format_pgpt_name(f) for f in r_mat.index]
    display_cols = [format_metadata_var(str(c), n=int(var_n[c]) if c in var_n else None) for c in r_mat.columns]
    n_rows, n_cols = r_mat.shape
    n_sig = int((sub["q_value"] < 0.05).sum())
    var_word = "variable" if n_cols == 1 else "variables"
    pair_word = "pair" if n_sig == 1 else "pairs"

    if n_cols == 1:
        r_vals = r_mat.iloc[:, 0].to_numpy(dtype=float)
        q_vals = q_mat.iloc[:, 0].to_numpy(dtype=float)
        order = np.argsort(r_vals)
        r_vals = r_vals[order]
        q_vals = q_vals[order]
        disp_ordered = [display_rows[i] for i in order]

        aspect = min(1.02, max(0.54, 0.042 * n_rows + 0.24))
        w_in, h_in = journal_figsize(journal, aspect=aspect)
        fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
        y_pos = np.arange(n_rows, dtype=float)
        pt_cols = [COL_TURQUOISE if v >= 0 else COL_MAGENTA for v in r_vals]

        ax.axvline(0.0, color=INK_MUTED, lw=0.8, ls="--", zorder=1)
        ax.hlines(y_pos, 0.0, r_vals, color=COL_SLATE, lw=1.1, alpha=0.75, zorder=2)
        ax.scatter(r_vals, y_pos, s=36, c=pt_cols, edgecolors=BG_WHITE, linewidths=0.45, zorder=3)

        for yi, rv, qv in zip(y_pos, r_vals, q_vals):
            star = "*" if (np.isfinite(qv) and qv < 0.05) else ""
            ha = "left" if rv >= 0 else "right"
            offset = 0.035 if rv >= 0 else -0.035
            ax.text(
                rv + offset, yi, f"{rv:+.2f}{star}",
                ha=ha, va="center",
                fontsize=max(5.2, fonts["tick_pt"] - 0.8),
                color=INK_PRIMARY if star else INK_SECONDARY,
                weight="bold" if star else "normal",
            )

        ax.set_xlim(-1.12, 1.12)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(disp_ordered, fontsize=max(5.6, fonts["tick_pt"] - 0.4), color=INK_PRIMARY)
        ax.set_xlabel(f"Spearman r vs {display_cols[0]}", fontsize=fonts["label_pt"], color=INK_PRIMARY)
        ax.tick_params(axis="x", labelsize=fonts["tick_pt"], color=INK_MUTED, labelcolor=INK_SECONDARY)
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(INK_MUTED)

        fig.text(0.03, 0.98, f"Environmental gradient correlations: {display_cols[0]}",
                 fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
        fig.text(0.03, 0.925,
                 f"Top {n_rows} PGPTs vs 1 numeric variable (* denotes q_FDR < 0.05; {n_sig} significant {pair_word})",
                 fontsize=max(6.0, fonts["base_pt"] - 0.7), color=INK_SECONDARY, ha="left", va="top")
        fig.subplots_adjust(top=0.86, bottom=0.14, left=0.30, right=0.96)
        written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
        plt.close(fig)
        return written

    aspect = min(1.08, max(0.50, 0.044 * n_rows + 0.28))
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

    # Subtle horizontal dividers between PLaBAse Lv2 category blocks
    lv2_seq = feat_meta["Lv2"].tolist()
    for i in range(1, n_rows):
        if lv2_seq[i] != lv2_seq[i - 1]:
            ax.axhline(i - 0.5, color=INK_SECONDARY, lw=0.75, alpha=0.55, zorder=3)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(display_cols, rotation=28, ha="right",
                       fontsize=max(5.6, fonts["tick_pt"] - 0.4), color=INK_PRIMARY)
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

    fig.text(0.03, 0.98, "Environmental gradient correlations with PGPTs",
             fontsize=fonts["title_pt"], weight="bold", color=INK_PRIMARY, ha="left", va="top")
    fig.text(0.03, 0.925,
             f"Top {n_rows} PGPTs (grouped by PLaBAse Lv2) vs {n_cols} numeric {var_word} (* denotes q_FDR < 0.05; {n_sig} significant {pair_word})",
             fontsize=max(6.0, fonts["base_pt"] - 0.7), color=INK_SECONDARY, ha="left", va="top")

    fig.subplots_adjust(top=0.84, bottom=0.22, left=0.28, right=0.91)
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
