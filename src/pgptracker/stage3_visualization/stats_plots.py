"""
Statistical companion figures: alpha diversity (boxplot+jitter or raincloud when all n >= 50),
volcano plot with adjustText, ML importance horizontal lollipop, and optional bumplot rank shifts.
"""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from pgptracker.stage3_visualization.labels import format_pgpt_name, format_unique_group_labels, wrap_group_label
from pgptracker.stage3_visualization.tokens import (
    BG_WHITE,
    CATEGORICAL_PALETTE,
    COL_AMBER,
    COL_MAGENTA,
    COL_SLATE,
    COL_TURQUOISE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    RULE_HAIRLINE,
    assign_group_style,
    journal_figsize,
    preset_fonts,
    save_figure,
)


def plot_alpha_diversity(
    alpha_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    out_dir: pathlib.Path,
    *,
    metric: str = "shannon",
    stem: str | None = None,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """Render alpha diversity using orientation='vertical' (zero vert warnings)."""
    fonts = preset_fonts(journal)
    adf = alpha_df.copy()
    if {"Metric", "Value"}.issubset(adf.columns):
        sample_col = "Sample" if "Sample" in adf.columns else adf.columns[0]
        adf = adf[adf["Metric"].astype(str) == str(metric)]
        if adf.empty:
            return []
        adf = adf.set_index(sample_col)[["Value"]].rename(columns={"Value": metric})
    else:
        adf = adf.set_index("Sample") if "Sample" in adf.columns else adf
        if metric not in adf.columns:
            return []

    joined = adf[[metric]].join(meta_df[[group_col]], how="inner").dropna()
    if joined.empty:
        return []

    groups = sorted(joined[group_col].astype(str).unique().tolist())
    emp_pref = [
        "dry lake",
        "agricultural soil",
        "plant-associated habitat",
        "biofilter",
        "extreme high temperature habitat",
    ]
    if all(g in groups for g in emp_pref):
        groups = emp_pref + [g for g in groups if g not in emp_pref]
    styles = assign_group_style(groups)
    arrays = [joined.loc[joined[group_col].astype(str) == g, metric].to_numpy(dtype=float) for g in groups]
    use_raincloud = all(len(a) >= 50 for a in arrays)

    w_in, h_in = journal_figsize(journal, aspect=0.58)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
    positions = np.arange(len(groups), dtype=float)
    rng = np.random.default_rng(42)

    if use_raincloud:
        vp = ax.violinplot(arrays, positions=positions, widths=0.55, showmeans=False, showmedians=False, showextrema=False, orientation="vertical")
        for body, g in zip(vp["bodies"], groups):
            # Clip left half to form clean half-violin
            verts = body.get_paths()[0].vertices
            xc = float(np.mean(verts[:, 0]))
            verts[:, 0] = np.clip(verts[:, 0], xc, np.inf)
            body.set_facecolor(styles[g]["color"])
            body.set_edgecolor("none")
            body.set_alpha(0.35)

    bp = ax.boxplot(
        arrays,
        positions=positions,
        widths=0.28 if use_raincloud else 0.42,
        patch_artist=True,
        showfliers=False,
        orientation="vertical",
        medianprops={"color": INK_PRIMARY, "lw": 1.1},
        whiskerprops={"color": INK_SECONDARY, "lw": 0.8},
        capprops={"color": INK_SECONDARY, "lw": 0.8},
        boxprops={"linewidth": 0.8},
    )
    for patch, g in zip(bp["boxes"], groups):
        patch.set_facecolor(styles[g]["color"])
        patch.set_alpha(0.28)
        patch.set_edgecolor(styles[g]["color"])

    for pos, arr, g in zip(positions, arrays, groups):
        jitter = rng.uniform(-0.14, -0.04, size=len(arr)) if use_raincloud else rng.uniform(-0.12, 0.12, size=len(arr))
        ax.scatter(
            pos + jitter, arr, s=16, c=styles[g]["color"],
            edgecolors=BG_WHITE, linewidths=0.35, alpha=0.82, zorder=4,
        )

    ax.set_xticks(positions)
    wrap_w = 14 if len(groups) >= 5 else 18
    alpha_label_map = format_unique_group_labels(groups, max_chars=24)
    ax.set_xticklabels(
        [f"{wrap_group_label(alpha_label_map[g], width=wrap_w, max_lines=2)}\n(n={len(a)})" for g, a in zip(groups, arrays)],
        fontsize=max(5.8, fonts["label_pt"] - (0.9 if len(groups) >= 5 else 0.3)),
        color=INK_PRIMARY,
    )
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=fonts["label_pt"], color=INK_PRIMARY)
    ax.tick_params(axis="y", labelsize=fonts["tick_pt"], color=INK_MUTED, labelcolor=INK_SECONDARY)
    ax.tick_params(which="minor", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK_MUTED)
    ax.spines["bottom"].set_color(RULE_HAIRLINE)

    non_empty = [arr for arr in arrays if arr.size >= 2 and np.all(np.isfinite(arr))]
    total_n = int(sum(arr.size for arr in arrays))
    subtitle = f"n = {total_n} samples across {len(groups)} groups"
    if len(non_empty) >= 2:
        all_vals = np.concatenate(non_empty)
        has_variation = all_vals.size > 1 and float(np.nanmax(all_vals)) > float(np.nanmin(all_vals))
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

    ax.set_title(
        f"Alpha diversity ({metric.replace('_', ' ').title()})",
        fontsize=fonts["title_pt"] - 1.0, weight="bold", color=INK_PRIMARY, loc="left", pad=16,
    )
    ax.text(
        0.0, 1.02, subtitle,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=max(6.0, fonts["base_pt"] - 0.8), color=INK_SECONDARY,
    )

    fig.tight_layout()
    written = save_figure(fig, out_dir, stem or f"05_alpha_{metric}", formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def plot_volcano(
    da_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    stem: str = "06_volcano_pgpt",
    q_thresh: float = 0.05,
    top_labels: int = 8,
    group_names: Optional[Tuple[str, str]] = None,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """Volcano plot of effect size vs -log10(q_FDR) with adjustText label repulsion."""
    fonts = preset_fonts(journal)
    eff_col = "epsilon_sq" if "epsilon_sq" in da_df.columns else (
        "cliffs_delta" if "cliffs_delta" in da_df.columns else None
    )
    if eff_col is None or da_df.empty:
        return []

    df = da_df.copy()
    df["x"] = df[eff_col].astype(float)
    df["y"] = -np.log10(np.clip(df["q_value"].astype(float), 1e-300, 1.0))
    df["sig"] = df["q_value"].astype(float) < q_thresh
    df["display"] = df["Feature"].map(format_pgpt_name)

    w_in, h_in = journal_figsize(journal, aspect=0.60)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)

    ns = df[~df["sig"]]
    sg = df[df["sig"]]
    if not ns.empty:
        ax.scatter(ns["x"], ns["y"], s=24, c="#94A3B8", alpha=0.65, edgecolors=BG_WHITE, linewidths=0.3, label=f"q_FDR >= {q_thresh}")
    if not sg.empty:
        if eff_col == "cliffs_delta":
            sg_pos = sg[sg["x"] >= 0]
            sg_neg = sg[sg["x"] < 0]
            if group_names is not None and len(group_names) == 2:
                g1, g2 = str(group_names[0]), str(group_names[1])
                pos_lbl = f"Higher in {g1} (n={len(sg_pos)})"
                neg_lbl = f"Higher in {g2} (n={len(sg_neg)})"
            else:
                pos_lbl = f"Cliff's delta >= 0 (n={len(sg_pos)})"
                neg_lbl = f"Cliff's delta < 0 (n={len(sg_neg)})"
            if not sg_pos.empty:
                ax.scatter(sg_pos["x"], sg_pos["y"], s=32, c=COL_TURQUOISE, alpha=0.90, edgecolors=BG_WHITE, linewidths=0.4, label=pos_lbl)
            if not sg_neg.empty:
                ax.scatter(sg_neg["x"], sg_neg["y"], s=32, c=COL_MAGENTA, alpha=0.90, edgecolors=BG_WHITE, linewidths=0.4, label=neg_lbl)
        else:
            ax.scatter(sg["x"], sg["y"], s=32, c=COL_TURQUOISE, alpha=0.90, edgecolors=BG_WHITE, linewidths=0.4, label=f"q_FDR < {q_thresh} (n={len(sg)})")

    q_line_y = -np.log10(q_thresh)
    threshold_objs = [ax.axhline(q_line_y, color=COL_AMBER, ls="--", lw=0.85, zorder=1)]
    if eff_col == "cliffs_delta":
        threshold_objs.append(ax.axvline(0.0, color=RULE_HAIRLINE, ls=":", lw=0.75, zorder=0))

    to_lbl = df.assign(_absx=df["x"].abs()).sort_values(["y", "_absx"], ascending=[False, False]).head(top_labels)
    y_max = max(1.6, float(df["y"].max()))
    y_min = float(df["y"].min())
    ax.set_ylim(max(0.0, y_min - 0.35), y_max * 1.22)

    # Check if top labels are tightly clustered vertically (e.g., BH step-up ties)
    y_vals = to_lbl["y"].to_numpy()
    if len(y_vals) >= 3 and (np.max(y_vals) - np.min(y_vals)) < 0.08 * y_max:
        x_lo, x_hi = float(df["x"].min()), float(df["x"].max())
        x_span = max(0.2, x_hi - x_lo)
        # Place clean stacked callout list to the left of the tied cluster
        anchor_x = x_lo + 0.50 * x_span
        y_top = min(y_max * 1.08, q_line_y - 0.08) if sg.empty else y_max * 1.08
        y_bot = max(max(0.0, y_min - 0.15), y_top - 0.65) if sg.empty else y_max * 0.42
        ys = np.linspace(y_top, y_bot, len(to_lbl))
        for yi, r in zip(ys, to_lbl.itertuples()):
            ax.annotate(
                r.display,
                xy=(float(r.x), float(r.y)),
                xytext=(anchor_x, float(yi)),
                ha="right",
                va="center",
                fontsize=fonts["tick_pt"] - 0.7,
                color=INK_PRIMARY,
                bbox={"boxstyle": "round,pad=0.10", "fc": BG_WHITE, "ec": "none", "alpha": 0.85},
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.45, alpha=0.75, shrinkA=2, shrinkB=2),
            )
    else:
        texts = [
            ax.text(
                float(r.x),
                float(r.y),
                r.display,
                fontsize=fonts["tick_pt"] - 0.6,
                color=INK_PRIMARY,
                bbox={"boxstyle": "round,pad=0.10", "fc": BG_WHITE, "ec": "none", "alpha": 0.82},
                zorder=5,
            )
            for r in to_lbl.itertuples()
        ]
        try:
            from adjustText import adjust_text

            if texts:
                adjust_text(
                    texts,
                    x=df["x"].to_numpy(dtype=float),
                    y=df["y"].to_numpy(dtype=float),
                    objects=threshold_objs,
                    ax=ax,
                    expand=(1.30, 1.50),
                    force_text=(0.70, 0.95),
                    force_static=(0.50, 0.75),
                    ensure_inside_axes=True,
                    iter_lim=250,
                    arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.5),
                )
        except ImportError:
            pass

    if eff_col == "epsilon_sq":
        ax.set_xlabel("Kruskal-Wallis epsilon²", fontsize=fonts["label_pt"])
    elif group_names is not None and len(group_names) == 2:
        ax.set_xlabel(f"Cliff's delta ({group_names[0]} > {group_names[1]} -> +)", fontsize=fonts["label_pt"])
    else:
        ax.set_xlabel("Cliff's delta", fontsize=fonts["label_pt"])
    ax.set_ylabel("-log10(q_FDR)", fontsize=fonts["label_pt"])
    ax.tick_params(labelsize=fonts["tick_pt"], color=INK_MUTED, labelcolor=INK_SECONDARY)
    ax.tick_params(which="minor", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK_MUTED)
    ax.spines["bottom"].set_color(INK_MUTED)
    ax.legend(frameon=False, fontsize=fonts["legend_pt"], loc="best")
    title = (
        f"Differential PGPT abundance (0 passed FDR q < {q_thresh})"
        if sg.empty
        else f"Differential PGPT abundance ({len(sg)}/{len(df)} q_FDR < {q_thresh})"
    )
    ax.set_title(title, fontsize=fonts["title_pt"] - 1.0, weight="bold", color=INK_PRIMARY, loc="left", pad=8)

    fig.tight_layout()
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def plot_ml_lollipop(
    imp_df: pd.DataFrame,
    out_dir: pathlib.Path,
    *,
    stem: str = "07_ml_importance_lollipop",
    top_n: int = 15,
    title: str = "Top ML-ranked PGPT features",
    boruta_df: Optional[pd.DataFrame] = None,
    cv_metrics: Optional[Dict[str, Any]] = None,
    ml_target_col: Optional[str] = None,
    group_col: Optional[str] = None,
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """Horizontal lollipop chart for Random Forest / Lasso feature importances."""
    if imp_df is None or imp_df.empty:
        return []
    fonts = preset_fonts(journal)
    val_col = "Importance" if "Importance" in imp_df.columns else (
        "Coefficient" if "Coefficient" in imp_df.columns else imp_df.columns[-1]
    )
    df = imp_df.copy()
    df["_val"] = df[val_col].astype(float)
    df["_abs"] = df["_val"].abs()
    df = df.sort_values("_abs", ascending=False).head(top_n).iloc[::-1]

    # Resolve Boruta decision mapping if available
    decision_map: Dict[str, str] = {}
    n_conf = n_tent = n_rej = 0
    if boruta_df is not None and not boruta_df.empty:
        feat_c = next(
            (c for c in ("Feature", "feature", "PGPT", "pgpt") if c in boruta_df.columns),
            boruta_df.columns[0],
        )
        dec_c = next(
            (c for c in ("Decision", "decision", "Status", "status") if c in boruta_df.columns),
            None,
        )
        if dec_c is not None:
            for _, row in boruta_df.iterrows():
                raw_d = str(row[dec_c]).strip().lower()
                if raw_d in ("confirmed", "true", "1", "yes"):
                    norm_d = "Confirmed"
                    n_conf += 1
                elif raw_d == "tentative":
                    norm_d = "Tentative"
                    n_tent += 1
                else:
                    norm_d = "Rejected"
                    n_rej += 1
                decision_map[str(row[feat_c]).strip()] = norm_d

    decision_colors = {
        "Confirmed": COL_TURQUOISE,
        "Tentative": COL_AMBER,
        "Rejected": COL_SLATE,
    }
    has_boruta = bool(decision_map)
    is_signed = val_col == "Coefficient"

    w_in, h_in = journal_figsize(journal, aspect=0.66)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
    y = np.arange(len(df), dtype=float)
    if has_boruta and not is_signed:
        row_decisions = [decision_map.get(str(f).strip(), "Rejected") for f in df["Feature"]]
        colors = [decision_colors[d] for d in row_decisions]
    else:
        row_decisions = []
        colors = [COL_TURQUOISE if v >= 0 else COL_MAGENTA for v in df["_val"]]

    ax.hlines(y, 0.0, df["_val"], color=COL_SLATE, lw=1.1, alpha=0.8, zorder=2)
    ax.scatter(df["_val"], y, s=36, c=colors, edgecolors=BG_WHITE, linewidths=0.45, zorder=3)
    if (df["_val"] < 0).any():
        ax.axvline(0.0, color=INK_MUTED, lw=0.7, ls="--", zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([format_pgpt_name(f) for f in df["Feature"]], fontsize=fonts["label_pt"] - 0.3, color=INK_PRIMARY)
    ax.set_xlabel(val_col.replace("_", " "), fontsize=fonts["label_pt"])
    ax.tick_params(axis="x", labelsize=fonts["tick_pt"], color=INK_MUTED, labelcolor=INK_SECONDARY)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(which="minor", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK_MUTED)

    if has_boruta and not is_signed:
        present = [k for k in ("Confirmed", "Tentative", "Rejected") if k in set(row_decisions)]
        if present:
            handles = [
                plt.Line2D(
                    [0], [0], marker="o", linestyle="None", markersize=5.5,
                    markerfacecolor=decision_colors[k], markeredgecolor=BG_WHITE, label=k,
                )
                for k in present
            ]
            ax.legend(handles=handles, title="Boruta", title_fontsize=fonts["legend_pt"] - 0.4,
                      frameon=False, fontsize=fonts["legend_pt"] - 0.4, loc="lower right")

    # Build informative subtitle with target, OOF CV metrics, Boruta counts, and warnings
    sub_parts: List[str] = []
    warnings: List[str] = []
    if ml_target_col:
        sub_parts.append(f"Target: {ml_target_col}")
        if group_col and str(ml_target_col).strip() != str(group_col).strip():
            warnings.append("[WARNING: ML target != plot group_col]")
    roc_auc_val: Optional[float] = None
    if isinstance(cv_metrics, dict):
        m = cv_metrics.get("metrics") if isinstance(cv_metrics.get("metrics"), dict) else {}
        bal_acc = m.get("balanced_accuracy")
        roc_auc = m.get("roc_auc")
        if bal_acc is not None and np.isfinite(float(bal_acc)):
            sub_parts.append(f"bal_acc={float(bal_acc):.3f}")
        if roc_auc is not None and np.isfinite(float(roc_auc)):
            roc_auc_val = float(roc_auc)
            sub_parts.append(f"ROC-AUC={roc_auc_val:.3f}")
    if has_boruta:
        sub_parts.append(f"Boruta: {n_conf}/{n_tent}/{n_rej} (C/T/R)")

    low_skill = (roc_auc_val is not None and roc_auc_val < 0.60)
    no_boruta_conf = has_boruta and n_conf == 0
    if low_skill or no_boruta_conf:
        warnings.append("[low predictive skill / no Boruta biomarkers]")

    subtitle_line = " | ".join(sub_parts)
    if warnings:
        subtitle_line = (subtitle_line + "\n" + " ".join(warnings)).strip()

    sub_fs = max(5.8, fonts["base_pt"] - 1.0)
    if not subtitle_line:
        title_pad = 10.0
    else:
        n_sub_lines = subtitle_line.count("\n") + 1
        title_pad = 10.0 + n_sub_lines * (sub_fs * 1.32)
    ax.set_title(title, fontsize=fonts["title_pt"] - 1.0, weight="bold", color=INK_PRIMARY, loc="left", pad=title_pad)
    if subtitle_line:
        ax.text(
            0.0, 1.015, subtitle_line,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=sub_fs,
            color=COL_MAGENTA if warnings else INK_SECONDARY,
            linespacing=1.22,
        )

    fig.tight_layout()
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written


def plot_rank_turnover_bumplot(
    rank_df: pd.DataFrame,
    x_col: str,
    y_columns: Sequence[str],
    out_dir: pathlib.Path,
    *,
    stem: str = "08_rank_turnover_bumplot",
    title: str = "PGPT rank shifts across conditions",
    journal: str = "elsevier_double",
    formats: Sequence[str] = ("pdf", "svg", "png"),
    dpi: int = 300,
) -> List[pathlib.Path]:
    """Optional rank-turnover bump plot using bumplot (verified v0.3 API)."""
    if len(y_columns) < 2 or rank_df.empty:
        return []
    fonts = preset_fonts(journal)
    w_in, h_in = journal_figsize(journal, aspect=0.52)
    fig, ax = plt.subplots(figsize=(w_in, h_in), facecolor=BG_WHITE)
    colors = [CATEGORICAL_PALETTE[i % len(CATEGORICAL_PALETTE)] for i in range(len(y_columns))]

    try:
        from bumplot import bumplot

        bumplot(
            x=x_col,
            y_columns=list(y_columns),
            data=rank_df,
            colors=colors,
            plot_kwargs={"lw": 1.6},
            scatter_kwargs={"s": 32},
            ax=ax,
            invert_y_axis=True,
        )
    except ImportError:
        for col, color in zip(y_columns, colors):
            ax.plot(rank_df[x_col], rank_df[col], marker="o", lw=1.6, ms=5, color=color, label=col)
        ax.invert_yaxis()

    ax.set_ylabel("Rank (1 = strongest)", fontsize=fonts["label_pt"])
    ax.tick_params(labelsize=fonts["tick_pt"], color=INK_MUTED, labelcolor=INK_SECONDARY)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, fontsize=fonts["title_pt"] - 1.0, weight="bold", color=INK_PRIMARY, loc="left", pad=8)
    fig.tight_layout()
    written = save_figure(fig, out_dir, stem, formats=formats, dpi=dpi)
    plt.close(fig)
    return written
