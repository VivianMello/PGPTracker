#!/usr/bin/env python3
"""Verify mass conservation between stratified (--keep-unclassified) and unstratified PGPT tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import polars as pl


def check_mass_conservation(
    unstrat_tsv: Path,
    strat_keep_unclassified_tsv: Path,
    *,
    strat_classified_only_tsv: Optional[Path] = None,
    tax_level: str = "Family",
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """
    Verify that summing ``strat_pgpt --keep-unclassified`` across taxa matches
    the unstratified PGPT abundance table within ``tol`` (default ``1e-6``).
    """
    unstrat_tsv = Path(unstrat_tsv)
    strat_keep_unclassified_tsv = Path(strat_keep_unclassified_tsv)

    df_unstrat = pl.read_csv(unstrat_tsv, separator="\t")
    pgpt_col_u = df_unstrat.columns[0]
    sample_cols_u = df_unstrat.columns[1:]

    df_ku = pl.read_csv(strat_keep_unclassified_tsv, separator="\t")
    if len(df_ku.columns) < 4:
        raise ValueError(
            f"Expected at least 4 columns in stratified table '{strat_keep_unclassified_tsv}', "
            f"got {df_ku.columns}."
        )
    tax_col, pgpt_col_s, samp_col, val_col = df_ku.columns[:4]

    ku_agg = (
        df_ku.group_by([pgpt_col_s, samp_col])
        .agg(pl.col(val_col).cast(pl.Float64).sum().alias("_sum"))
        .pivot(values="_sum", index=pgpt_col_s, on=samp_col, aggregate_function="sum")
        .fill_null(0.0)
    )

    unstrat_pgpts = set(df_unstrat.get_column(pgpt_col_u).cast(pl.String).to_list())
    ku_pgpts = set(ku_agg.get_column(pgpt_col_s).cast(pl.String).to_list())
    common_pgpts = sorted(unstrat_pgpts & ku_pgpts)

    ku_sample_cols = [c for c in ku_agg.columns if c != pgpt_col_s]
    common_samples = sorted(set(sample_cols_u) & set(ku_sample_cols))

    if not common_pgpts or not common_samples:
        raise ValueError(
            f"No overlapping PGPTs ({len(common_pgpts)}) or samples ({len(common_samples)}) "
            f"between '{unstrat_tsv}' and '{strat_keep_unclassified_tsv}'."
        )

    order_df = pl.DataFrame({"_pgpt": common_pgpts})
    u_aligned = order_df.join(
        df_unstrat.rename({pgpt_col_u: "_pgpt"}).with_columns(pl.col("_pgpt").cast(pl.String)),
        on="_pgpt",
        how="left",
    ).select(common_samples).fill_null(0.0).to_numpy().astype(np.float64)

    k_aligned = order_df.join(
        ku_agg.rename({pgpt_col_s: "_pgpt"}).with_columns(pl.col("_pgpt").cast(pl.String)),
        on="_pgpt",
        how="left",
    ).select(common_samples).fill_null(0.0).to_numpy().astype(np.float64)

    diff = np.abs(u_aligned - k_aligned)
    max_abs_err = float(diff.max()) if diff.size else 0.0
    total_unstrat = float(u_aligned.sum())
    total_ku = float(k_aligned.sum())

    unclass_label = f"Unclassified_{tax_level}"
    unclass_sum = float(
        df_ku.filter(pl.col(tax_col).cast(pl.String) == unclass_label)
        .select(pl.col(val_col).cast(pl.Float64).sum())
        .item()
        or 0.0
    )
    unclass_pct = (100.0 * unclass_sum / total_ku) if total_ku > 0.0 else 0.0

    result: Dict[str, Any] = {
        "unstrat_tsv": str(unstrat_tsv),
        "strat_keep_unclassified_tsv": str(strat_keep_unclassified_tsv),
        "tax_level": tax_level,
        "tolerance": float(tol),
        "max_abs_error": max_abs_err,
        "passed": bool(max_abs_err <= tol and len(common_pgpts) == len(unstrat_pgpts) and len(common_samples) == len(sample_cols_u)),
        "total_unstrat": total_unstrat,
        "total_strat_keep_unclassified": total_ku,
        "unclassified_label": unclass_label,
        "unclassified_pct": round(unclass_pct, 4),
        "n_unstrat_pgpts": len(unstrat_pgpts),
        "n_common_pgpts": len(common_pgpts),
        "n_unstrat_samples": len(sample_cols_u),
        "n_common_samples": len(common_samples),
    }

    if strat_classified_only_tsv is not None:
        co_path = Path(strat_classified_only_tsv)
        df_co = pl.read_csv(co_path, separator="\t")
        co_val_col = df_co.columns[3]
        total_co = float(df_co.select(pl.col(co_val_col).cast(pl.Float64).sum()).item() or 0.0)
        result["strat_classified_only_tsv"] = str(co_path)
        result["total_strat_classified_only"] = total_co
        result["classified_only_pct_of_unstrat"] = (
            round(100.0 * total_co / total_unstrat, 4) if total_unstrat > 0.0 else 0.0
        )

    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify mass conservation between stratified (--keep-unclassified) and unstratified PGPT tables."
    )
    parser.add_argument("--unstrat", required=True, help="Path to unstratified_pgpt_<Lv>_abundances.tsv")
    parser.add_argument("--strat-keep-unclassified", required=True, help="Path to <tax>_stratified_pgpt.tsv from --keep-unclassified")
    parser.add_argument("--strat-classified-only", default=None, help="Optional path to classified-only stratified TSV")
    parser.add_argument("--tax-level", default="Family", help="Taxonomic level label (default: Family)")
    parser.add_argument("--tol", type=float, default=1e-6, help="Maximum allowed absolute error (default: 1e-6)")
    args = parser.parse_args(argv)

    res = check_mass_conservation(
        Path(args.unstrat),
        Path(args.strat_keep_unclassified),
        strat_classified_only_tsv=Path(args.strat_classified_only) if args.strat_classified_only else None,
        tax_level=args.tax_level,
        tol=args.tol,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
