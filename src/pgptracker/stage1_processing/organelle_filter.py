"""
Organellar and non-prokaryotic ASV filtering for Stage 1 processing.

Matches Mitochondria, Chloroplast, and Eukaryota tokens case-insensitively
with ASCII letter boundaries across QIIME 2 / Greengenes2 taxonomy strings.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from pgptracker.utils.validator import ASV_ID_CANDIDATES, count_leading_comment_rows

logger = logging.getLogger(__name__)

ORGANELLE_SUMMARY_FILENAME = "organelle_filter_summary.json"

ORGANELLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Mitochondria", re.compile(r"(?<![A-Za-z])mitochondria(?![A-Za-z])", re.IGNORECASE)),
    ("Chloroplast", re.compile(r"(?<![A-Za-z])chloroplast(?![A-Za-z])", re.IGNORECASE)),
    ("Eukaryota", re.compile(r"(?<![A-Za-z])eukaryota(?![A-Za-z])", re.IGNORECASE)),
)
ORGANELLE_CATEGORIES: Tuple[str, ...] = tuple(name for name, _ in ORGANELLE_PATTERNS)


def classify_organelle_taxon(taxon: Optional[str]) -> Optional[str]:
    """
    Return the matched organellar/non-prokaryotic category or ``None``.

    Priority is mutually exclusive: ``Mitochondria`` -> ``Chloroplast`` -> ``Eukaryota``.
    """
    if not taxon:
        return None
    for category, pattern in ORGANELLE_PATTERNS:
        if pattern.search(taxon):
            return category
    return None


def load_organelle_map(taxonomy_tsv: Path) -> Dict[str, str]:
    """
    Load ``taxonomy.tsv`` and return ``{asv_id: category}`` for organellar ASVs.
    """
    taxonomy_tsv = Path(taxonomy_tsv)
    if not taxonomy_tsv.exists():
        raise FileNotFoundError(f"Taxonomy file not found: {taxonomy_tsv}")

    skip_rows = count_leading_comment_rows(taxonomy_tsv)
    header_cols = pl.read_csv(
        taxonomy_tsv,
        separator="\t",
        has_header=True,
        skip_rows=skip_rows,
        comment_prefix=None,
        n_rows=0,
    ).columns
    str_candidates = set(ASV_ID_CANDIDATES) | {"Taxon", "taxonomy"}
    overrides = {c: pl.String for c in header_cols if c in str_candidates}
    lf = pl.scan_csv(
        taxonomy_tsv,
        separator="\t",
        has_header=True,
        skip_rows=skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=["NA", "nan", "NaN", ""],
        try_parse_dates=False,
        schema_overrides=overrides or None,
    )
    cols = lf.collect_schema().names()
    id_col = next((c for c in ASV_ID_CANDIDATES if c in cols), None)
    if id_col is None:
        raise ValueError(
            f"Could not find a valid ID column in taxonomy file '{taxonomy_tsv}'. "
            f"Expected one of: {ASV_ID_CANDIDATES}, found: {cols}"
        )
    tax_col = next((c for c in ("Taxon", "taxonomy") if c in cols), None)
    if tax_col is None:
        raise ValueError(
            f"Could not find taxonomy column ('Taxon' or 'taxonomy') in '{taxonomy_tsv}'. "
            f"Found: {cols}"
        )

    df_tax = (
        lf.select([pl.col(id_col).cast(pl.String).alias("_asv_id"), pl.col(tax_col).cast(pl.String).alias("_taxon")])
        .collect()
    )
    organelle_map: Dict[str, str] = {}
    for asv_id, taxon in df_tax.iter_rows():
        if asv_id is None:
            continue
        cat = classify_organelle_taxon(taxon)
        if cat is not None:
            organelle_map[str(asv_id)] = cat
    return organelle_map


def _row_finite_abundance_sums(df: pl.DataFrame, sample_cols: Sequence[str]) -> np.ndarray:
    """Return per-row sum of finite numeric abundances across ``sample_cols``."""
    if df.height == 0 or not sample_cols:
        return np.zeros(df.height, dtype=np.float64)
    mat = (
        df.select([pl.col(c).cast(pl.Float64, strict=False) for c in sample_cols])
        .to_numpy()
    )
    finite_mat = np.where(np.isfinite(mat), mat, 0.0)
    return np.sum(finite_mat, axis=1, dtype=np.float64)


def filter_organelles_df(
    df: pl.DataFrame,
    id_col: str,
    sample_cols: Sequence[str],
    organelle_map: Dict[str, str],
    *,
    keep_organelles: bool = False,
    context: str = "Stage 1",
) -> Tuple[pl.DataFrame, Dict[str, Any]]:
    """
    Filter organellar/non-prokaryotic ASVs from a normalized Polars DataFrame.

    Raises ``ValueError`` if filtering removes 100% of ASVs from a non-empty table.
    """
    total_asvs_before = int(df.height)
    row_sums = _row_finite_abundance_sums(df, sample_cols)
    total_abun_before = float(np.sum(row_sums))

    asv_ids = df.get_column(id_col).cast(pl.String).to_list() if total_asvs_before > 0 else []
    row_cats: List[Optional[str]] = [organelle_map.get(aid) for aid in asv_ids]

    detected_counts: Dict[str, int] = {cat: 0 for cat in ORGANELLE_CATEGORIES}
    detected_abun: Dict[str, float] = {cat: 0.0 for cat in ORGANELLE_CATEGORIES}
    for cat, abun in zip(row_cats, row_sums):
        if cat is not None:
            detected_counts[cat] += 1
            detected_abun[cat] += float(abun)

    def _pct(val: float) -> float:
        return round((100.0 * val / total_abun_before), 4) if total_abun_before > 0.0 else 0.0

    detected_by_category: Dict[str, Dict[str, Any]] = {
        cat: {
            "asv_count": detected_counts[cat],
            "norm_abundance": round(detected_abun[cat], 6),
            "norm_abundance_pct": _pct(detected_abun[cat]),
        }
        for cat in ORGANELLE_CATEGORIES
    }

    if keep_organelles:
        df_out = df
        total_asvs_after = total_asvs_before
        total_abun_after = total_abun_before
        total_asvs_removed = 0
        total_abun_removed = 0.0
        by_category = {
            cat: {"asv_count": 0, "norm_abundance": 0.0, "norm_abundance_pct": 0.0}
            for cat in ORGANELLE_CATEGORIES
        }
        n_detected = sum(detected_counts.values())
        if n_detected > 0:
            msg = (
                f"[{context}] Organelle filtering disabled (--keep-organelles): "
                f"retained {n_detected} detected organellar/non-prokaryotic ASV(s) "
                f"(Mitochondria={detected_counts['Mitochondria']}, "
                f"Chloroplast={detected_counts['Chloroplast']}, "
                f"Eukaryota={detected_counts['Eukaryota']})."
            )
            logger.info(msg)
            print(f"     -> {msg}")
    else:
        keep_mask = [cat is None for cat in row_cats]
        df_out = df.filter(pl.Series(keep_mask, dtype=pl.Boolean))
        total_asvs_after = int(df_out.height)
        total_asvs_removed = total_asvs_before - total_asvs_after
        total_abun_removed = sum(detected_abun.values())
        total_abun_after = max(0.0, total_abun_before - total_abun_removed)
        by_category = detected_by_category

        if total_asvs_before > 0 and total_asvs_after == 0:
            raise ValueError(
                f"[{context}] Organelle/non-prokaryotic filtering removed all "
                f"{total_asvs_before} ASV(s) "
                f"(Mitochondria={detected_counts['Mitochondria']}, "
                f"Chloroplast={detected_counts['Chloroplast']}, "
                f"Eukaryota={detected_counts['Eukaryota']}). "
                "Verify input taxonomy or rerun with --keep-organelles to retain them."
            )

        parts = [
            f"{cat}: {detected_counts[cat]} ASV(s) ({_pct(detected_abun[cat]):.2f}% norm reads)"
            for cat in ORGANELLE_CATEGORIES
        ]
        msg = (
            f"[{context}] Organelle filter removed {total_asvs_removed}/{total_asvs_before} ASV(s) "
            f"({_pct(total_abun_removed):.2f}% normalized read share). "
            + "; ".join(parts)
        )
        logger.info(msg)
        print(f"     -> {msg}")

    summary: Dict[str, Any] = {
        "enabled": not keep_organelles,
        "keep_organelles": bool(keep_organelles),
        "total_asvs_before": total_asvs_before,
        "total_asvs_after": total_asvs_after,
        "total_asvs_removed": total_asvs_removed,
        "total_norm_abundance_before": round(total_abun_before, 6),
        "total_norm_abundance_after": round(total_abun_after, 6),
        "total_norm_abundance_removed": round(total_abun_removed, 6),
        "total_norm_abundance_removed_pct": _pct(total_abun_removed),
        "by_category": by_category,
        "detected_by_category": detected_by_category,
    }
    return df_out, summary


def write_organelle_summary(summary: Dict[str, Any], output_dir: Path) -> Path:
    """Write ``organelle_filter_summary.json`` into ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / ORGANELLE_SUMMARY_FILENAME
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path
