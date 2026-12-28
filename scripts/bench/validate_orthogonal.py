#!/usr/bin/env python3
"""
Compare PGPTracker 16S functional predictions against an external numeric
reference table (e.g., qPCR copy numbers or shotgun metagenome KO abundances).

Supports:
- Wide D_N prediction tables (features as rows, samples as columns), such as
  unstratified PGPT tables or ``pred_metagenome_unstrat.tsv.gz`` (KO subset).
- Reference TSVs with ``#SampleID`` (or custom sample ID column) as rows and
  numeric feature columns (e.g., qPCR targets or shotgun KOs).
- Optional paired transforms: ``none`` (default), ``log10``, or ``clr``
  (computed across matched features per sample with pseudocount).
- Reports ``n``, Spearman ``rho``/``p``, Kendall ``tau``/``p``, and
  Benjamini-Hochberg ``q`` values for both Spearman and Kendall tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl
from scipy.stats import kendalltau, spearmanr

# Ensure repository root is importable when executed as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.common import validate_callable_signature  # noqa: E402


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving NaNs."""
    arr = np.asarray(p_values, dtype=np.float64)
    q = np.full(arr.shape, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(arr))
    m = valid_idx.size
    if m == 0:
        return q.tolist()

    order = np.argsort(arr[valid_idx])
    sorted_p = arr[valid_idx[order]]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = sorted_p * m / ranks
    # Enforce monotonicity from largest to smallest p-value
    adj_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    adj_q = np.clip(adj_q, 0.0, 1.0)
    q[valid_idx[order]] = adj_q
    return q.tolist()


def _detect_sample_id_col(columns: Sequence[str], requested: Optional[str] = None) -> str:
    if requested:
        if requested not in columns:
            raise ValueError(
                f"Sample ID column '{requested}' not found in reference table "
                f"(available: {list(columns)})."
            )
        return requested
    for candidate in ("#SampleID", "Sample", "sample_id", "#sample-id", "SampleID"):
        if candidate in columns:
            return candidate
    return columns[0]


def _load_predictions_wide_dn(
    pred_path: Path,
    *,
    feature_col: Optional[str] = None,
    features_subset: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str], np.ndarray]:
    """
    Load a wide D_N (features x samples) TSV or TSV.GZ prediction table.

    Returns ``(feature_names, sample_ids, matrix[n_samples, n_features])``.
    """
    df = pl.read_csv(
        pred_path,
        separator="\t",
        infer_schema_length=10000,
        null_values=["NA", "nan", "NaN", "null", ""],
    )
    if df.height == 0 or len(df.columns) < 2:
        raise ValueError(f"Prediction table is empty or malformed: {pred_path}")

    f_col = feature_col if feature_col and feature_col in df.columns else df.columns[0]
    if feature_col and feature_col not in df.columns:
        raise ValueError(
            f"Feature column '{feature_col}' not found in {pred_path} "
            f"(available: {df.columns[:10]})."
        )

    if features_subset is not None:
        subset_set = set(features_subset)
        df = df.filter(pl.col(f_col).cast(pl.String).is_in(subset_set))
        if df.height == 0:
            raise ValueError("No requested features matched the prediction table.")

    sample_ids = [c for c in df.columns if c != f_col]
    feature_names = df.get_column(f_col).cast(pl.String).to_list()
    mat_df = df.select([pl.col(s).cast(pl.Float64) for s in sample_ids])
    # Transpose from (n_features, n_samples) -> (n_samples, n_features)
    matrix = mat_df.to_numpy().T.astype(np.float64, copy=False)
    return feature_names, sample_ids, matrix


def _load_reference_table(
    ref_path: Path,
    *,
    sample_id_col: Optional[str] = None,
) -> Tuple[List[str], List[str], np.ndarray]:
    """
    Load an external numeric reference TSV with samples as rows and numeric
    features as columns.

    Returns ``(feature_names, sample_ids, matrix[n_samples, n_features])``.
    """
    df = pl.read_csv(
        ref_path,
        separator="\t",
        infer_schema_length=10000,
        null_values=["NA", "nan", "NaN", "null", ""],
    )
    if df.height == 0 or len(df.columns) < 2:
        raise ValueError(f"Reference table is empty or malformed: {ref_path}")

    id_col = _detect_sample_id_col(df.columns, sample_id_col)
    sample_ids = df.get_column(id_col).cast(pl.String).to_list()
    feature_names = [c for c in df.columns if c != id_col]
    mat_df = df.select([pl.col(f).cast(pl.Float64) for f in feature_names])
    matrix = mat_df.to_numpy().astype(np.float64, copy=False)
    return feature_names, sample_ids, matrix


def _apply_paired_transform(
    matrix: np.ndarray,
    transform: str,
    pseudocount: float,
) -> np.ndarray:
    if transform == "none":
        return matrix
    if transform == "log10":
        return np.log10(np.maximum(matrix, 0.0) + pseudocount)
    if transform == "clr":
        shifted = np.maximum(matrix, 0.0) + pseudocount
        log_mat = np.log(shifted)
        row_means = np.nanmean(log_mat, axis=1, keepdims=True)
        return log_mat - row_means
    raise ValueError(f"Unsupported transform '{transform}'; expected none, log10, or clr.")


def compare_orthogonal(
    pred_path: Path,
    ref_path: Path,
    *,
    pred_feature_col: Optional[str] = None,
    ref_sample_id_col: Optional[str] = None,
    features: Optional[Sequence[str]] = None,
    transform: str = "none",
    pseudocount: float = 1e-6,
    min_samples: int = 3,
) -> pl.DataFrame:
    """
    Compare PGPTracker predictions against an external reference TSV matched
    by sample ID and shared feature names.

    Returns a Polars DataFrame with columns:
    ``feature, transform, n, spearman_rho, spearman_p, spearman_q, kendall_tau, kendall_p, kendall_q``.
    """
    if pseudocount <= 0:
        raise ValueError(f"pseudocount must be > 0, got {pseudocount}.")

    pred_feats, pred_samples, pred_mat = _load_predictions_wide_dn(
        Path(pred_path),
        feature_col=pred_feature_col,
        features_subset=features,
    )
    ref_feats, ref_samples, ref_mat = _load_reference_table(
        Path(ref_path),
        sample_id_col=ref_sample_id_col,
    )

    pred_sample_idx = {s: i for i, s in enumerate(pred_samples)}
    ref_sample_idx = {s: i for i, s in enumerate(ref_samples)}
    shared_samples = sorted(set(pred_sample_idx) & set(ref_sample_idx))
    if not shared_samples:
        raise ValueError(
            "Zero overlapping sample IDs between predictions "
            f"({len(pred_samples)}) and reference ({len(ref_samples)})."
        )

    pred_feat_idx = {f: i for i, f in enumerate(pred_feats)}
    ref_feat_idx = {f: i for i, f in enumerate(ref_feats)}
    shared_features = sorted(set(pred_feat_idx) & set(ref_feat_idx))
    if features is not None:
        shared_features = [f for f in features if f in pred_feat_idx and f in ref_feat_idx]
    if not shared_features:
        raise ValueError(
            "Zero overlapping feature names between predictions "
            f"({len(pred_feats)}) and reference ({len(ref_feats)})."
        )

    p_s_idx = [pred_sample_idx[s] for s in shared_samples]
    r_s_idx = [ref_sample_idx[s] for s in shared_samples]
    p_f_idx = [pred_feat_idx[f] for f in shared_features]
    r_f_idx = [ref_feat_idx[f] for f in shared_features]

    P = pred_mat[np.ix_(p_s_idx, p_f_idx)]
    R = ref_mat[np.ix_(r_s_idx, r_f_idx)]

    if transform == "clr" and len(shared_features) < 2:
        raise ValueError("CLR transform requires at least 2 shared features.")

    P_t = _apply_paired_transform(P, transform, pseudocount)
    R_t = _apply_paired_transform(R, transform, pseudocount)

    rows: List[Dict[str, object]] = []
    spearman_ps: List[float] = []
    kendall_ps: List[float] = []

    for j, feat in enumerate(shared_features):
        x = P_t[:, j]
        y = R_t[:, j]
        valid = np.isfinite(x) & np.isfinite(y)
        n = int(valid.sum())
        if n < min_samples:
            rows.append(
                {
                    "feature": feat,
                    "transform": transform,
                    "n": n,
                    "spearman_rho": float("nan"),
                    "spearman_p": float("nan"),
                    "kendall_tau": float("nan"),
                    "kendall_p": float("nan"),
                }
            )
            spearman_ps.append(float("nan"))
            kendall_ps.append(float("nan"))
            continue

        sp = spearmanr(x[valid], y[valid])
        kd = kendalltau(x[valid], y[valid])
        sp_rho = float(sp.statistic)
        sp_p = float(sp.pvalue)
        kd_tau = float(kd.statistic)
        kd_p = float(kd.pvalue)

        rows.append(
            {
                "feature": feat,
                "transform": transform,
                "n": n,
                "spearman_rho": sp_rho,
                "spearman_p": sp_p,
                "kendall_tau": kd_tau,
                "kendall_p": kd_p,
            }
        )
        spearman_ps.append(sp_p)
        kendall_ps.append(kd_p)

    sp_qs = benjamini_hochberg(spearman_ps)
    kd_qs = benjamini_hochberg(kendall_ps)
    for row, sq, kq in zip(rows, sp_qs, kd_qs):
        row["spearman_q"] = float(sq)
        row["kendall_q"] = float(kq)

    return pl.DataFrame(rows).select(
        [
            "feature",
            "transform",
            "n",
            "spearman_rho",
            "spearman_p",
            "spearman_q",
            "kendall_tau",
            "kendall_p",
            "kendall_q",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate PGPTracker 16S predictions (unstratified PGPT or "
            "pred_metagenome_unstrat.tsv.gz KO subset) against an external "
            "numeric reference TSV (qPCR or shotgun) matched by #SampleID."
        )
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to wide D_N PGPTracker predictions TSV or TSV.GZ.",
    )
    parser.add_argument(
        "--reference",
        required=True,
        help="Path to external numeric reference TSV (samples as rows, features as columns).",
    )
    parser.add_argument(
        "--pred-feature-col",
        default=None,
        help="Feature ID column name in --predictions (default: first column).",
    )
    parser.add_argument(
        "--ref-sample-id-col",
        default=None,
        help="Sample ID column name in --reference (default: auto-detect #SampleID / Sample / first column).",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=None,
        help="Optional subset of feature names (e.g., ko:K02588 ko:K01083) to compare.",
    )
    parser.add_argument(
        "--transform",
        choices=("none", "log10", "clr"),
        default="none",
        help="Optional paired transform applied before correlation (default: none).",
    )
    parser.add_argument(
        "--pseudocount",
        type=float,
        default=1e-6,
        help="Positive pseudocount for log10/clr transforms (default: 1e-6).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=3,
        help="Minimum matched non-null samples required to compute correlations (default: 3).",
    )
    parser.add_argument(
        "--output-tsv",
        default=None,
        help="Optional path to write per-feature correlation summary TSV.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write JSON summary metadata and rows.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    validate_callable_signature(
        compare_orthogonal,
        required_params=("pred_path", "ref_path"),
    )

    res_df = compare_orthogonal(
        pred_path=Path(args.predictions),
        ref_path=Path(args.reference),
        pred_feature_col=args.pred_feature_col,
        ref_sample_id_col=args.ref_sample_id_col,
        features=args.features,
        transform=args.transform,
        pseudocount=args.pseudocount,
        min_samples=args.min_samples,
    )

    if args.output_tsv:
        out_tsv = Path(args.output_tsv)
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        res_df.write_csv(out_tsv, separator="\t")

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "predictions": str(args.predictions),
            "reference": str(args.reference),
            "transform": args.transform,
            "pseudocount": args.pseudocount,
            "n_features": res_df.height,
            "results": res_df.to_dicts(),
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(res_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
