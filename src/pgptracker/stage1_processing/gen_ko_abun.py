"""
Metagenome functional abundance aggregation for PGPTracker (Polars implementation).

Implements the published metagenome prediction formulation (Douglas et al., 2020):
1. Filter ASVs by maximum Nearest Sequenced Taxon Index (NSTI <= max_nsti).
2. Normalize raw ASV counts per sample by predicted marker gene copy numbers
   (e.g., 16S rRNA copy number): ``N_{i,s} = round(A_{i,s} / m_i, 2)``.
3. Aggregate unstratified functional (KO) abundances per sample as the sum over
   ASVs of normalized abundance multiplied by predicted KO copy number:
   ``F_{k,s} = sum_i N_{i,s} * G_{i,k}``.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import gc
import gzip
import logging

import polars as pl

from pgptracker.utils.env_manager import run_tool_command
from pgptracker.utils.profiling_tools.profiler import profile_memory
from pgptracker.utils.validator import (
    ASV_ID_CANDIDATES,
    count_leading_comment_rows as _count_leading_comment_rows,
    validate_output_file as _validate_output,
)

logger = logging.getLogger(__name__)


def _validate_unique_ids(
    lf: pl.LazyFrame,
    id_col: str,
    file_desc: str,
    file_path: Path,
    *,
    nsti_col: Optional[str] = None,
    max_nsti: Optional[float] = None,
) -> pl.DataFrame:
    """
    Collect the ID column (and optionally ``metadata_NSTI`` in the same scan)
    and verify there are no duplicate ASV/feature IDs before inner joins
    (preventing silent Cartesian multiplication).

    When ``nsti_col`` and ``max_nsti`` are provided, filters the returned ID
    DataFrame in memory after validating uniqueness across all rows, avoiding
    a second full gzip decompression of wide tables such as ``KO_predicted.tsv.gz``.
    """
    select_exprs = [pl.col(id_col).cast(pl.String)]
    if nsti_col is not None:
        select_exprs.append(pl.col(nsti_col))

    ids_df = lf.select(select_exprs).collect()
    total = ids_df.height
    unique_ids = ids_df.select(id_col).unique()
    if unique_ids.height != total:
        dups = (
            ids_df.group_by(id_col)
            .len()
            .filter(pl.col("len") > 1)
            .sort(id_col)
            .head(5)[id_col]
            .to_list()
        )
        raise ValueError(
            f"Duplicate ASV/feature ID(s) detected in {file_desc} ('{file_path}'): "
            f"{total - unique_ids.height} duplicate row(s), e.g. {dups}. "
            "Deduplicate input IDs before running metagenome aggregation."
        )
    if nsti_col is not None and max_nsti is not None:
        return ids_df.filter(pl.col(nsti_col) <= max_nsti).select(id_col)
    return unique_ids


@profile_memory
def _filter_by_nsti_polars(
    lf: pl.LazyFrame,
    max_nsti: float,
    id_col: str,
) -> pl.LazyFrame:
    """
    Filter a LazyFrame to retain ASVs with ``metadata_NSTI <= max_nsti`` and
    drop auxiliary phylogenetic metadata columns (Douglas et al., 2020).
    """
    column_names = lf.collect_schema().names()

    if "metadata_NSTI" in column_names:
        lf = lf.filter(pl.col("metadata_NSTI") <= max_nsti)

    meta_cols = [
        c
        for c in column_names
        if c.startswith("metadata_") or c == "closest_reference_genome"
    ]
    if meta_cols:
        lf = lf.drop(meta_cols)

    return lf


@profile_memory
def _normalize_by_marker_polars(
    lf_table: pl.LazyFrame,
    lf_marker: pl.LazyFrame,
    sample_cols: List[str],
    id_col: str,
) -> pl.LazyFrame:
    """
    Normalize ASV abundances per sample by predicted marker gene copy numbers,
    rounded to 2 decimal places (Douglas et al., 2020).

    Zero marker copies are NOT silently converted to 1: division by zero yields
    IEEE-754 ``inf`` (for positive counts) or ``NaN`` (for ``0 / 0``, including
    all-zero samples when a zero-marker ASV is present in the table), which
    triggers explicit warnings and optional ``strict_finite`` guards downstream.
    """
    marker_column_names = lf_marker.collect_schema().names()
    marker_col = [c for c in marker_column_names if c != id_col][0]

    lf_marker = lf_marker.select(
        pl.col(id_col),
        pl.col(marker_col).cast(pl.Float64).alias("marker_copies"),
    )

    lf_norm = lf_table.join(lf_marker, on=id_col, how="inner")

    norm_expressions = [
        (pl.col(s).cast(pl.Float64) / pl.col("marker_copies")).round(2).alias(s)
        for s in sample_cols
    ]

    lf_norm = lf_norm.with_columns(norm_expressions)
    return lf_norm.select([id_col] + sample_cols)


def _compute_unstrat_ko_df(
    lf_func: pl.LazyFrame,
    lf_norm: pl.LazyFrame,
    ko_cols: List[str],
    sample_cols: List[str],
    id_col: str,
) -> pl.DataFrame:
    """
    Compute unstratified functional abundance matrix (KO x Sample) using a
    single streaming aggregation pass (Douglas et al., 2020):
    ``F_{k,s} = sum_i N_{i,s} * G_{i,k}``.

    Non-finite propagation semantics:
    - Non-finite ``copy_num`` values (``NaN``/``inf``) in ``KO_predicted.tsv.gz``
      are retained rather than silently dropped, so they propagate into the
      aggregated KO x Sample matrix (triggering warnings and optional
      ``strict_finite`` rejection).
    - Non-finite normalized abundances (e.g., ``0.0 / 0.0 = NaN`` or
      ``count / 0.0 = inf`` when ``marker_copies == 0``) are likewise retained;
      an all-zero sample containing a zero-marker ASV therefore evaluates to
      ``NaN`` (not ``0.0``) for KOs carried by that ASV, whereas all-zero
      samples without zero-marker ASVs evaluate to ``0.0``.
    """
    if not ko_cols or not sample_cols:
        schema: Dict[str, pl.DataType] = {"function": pl.String}
        for s in sample_cols:
            schema[s] = pl.Float64
        return pl.DataFrame(schema=schema)

    lf_func_long = (
        lf_func.select([id_col] + ko_cols)
        .unpivot(
            index=id_col,
            on=ko_cols,
            variable_name="function",
            value_name="copy_num",
        )
        .with_columns(pl.col("copy_num").cast(pl.Float64))
        .filter(
            pl.col("copy_num").is_nan()
            | pl.col("copy_num").is_infinite()
            | (pl.col("copy_num") > 0)
        )
    )

    lf_norm_long = (
        lf_norm.select([id_col] + sample_cols)
        .unpivot(
            index=id_col,
            on=sample_cols,
            variable_name="sample",
            value_name="abundance",
        )
        .with_columns(pl.col("abundance").cast(pl.Float64))
        .filter(
            pl.col("abundance").is_nan()
            | pl.col("abundance").is_infinite()
            | (pl.col("abundance") > 0)
        )
    )

    lf_joined = lf_norm_long.join(lf_func_long, on=id_col, how="inner")

    lf_contrib = lf_joined.with_columns(
        (pl.col("abundance") * pl.col("copy_num")).alias("unstrat_abun")
    )

    # Single streaming materialization
    df_agg = (
        lf_contrib.group_by(["function", "sample"])
        .agg(pl.col("unstrat_abun").sum())
        .collect(engine="streaming")
    )

    if df_agg.is_empty():
        empty_schema: Dict[str, pl.DataType] = {"function": pl.String}
        for s in sample_cols:
            empty_schema[s] = pl.Float64
        return pl.DataFrame(schema=empty_schema)

    df_pivot = df_agg.pivot(
        values="unstrat_abun",
        index="function",
        on="sample",
        aggregate_function="sum",
    ).fill_null(0.0)

    # Ensure all input sample columns exist (e.g., empty/all-zero samples)
    missing_samples = [s for s in sample_cols if s not in df_pivot.columns]
    if missing_samples:
        df_pivot = df_pivot.with_columns(
            [pl.lit(0.0).alias(s) for s in missing_samples]
        )

    return df_pivot.select(["function"] + sample_cols)


@profile_memory
def _unstrat_funcs_only_by_samples_polars(
    lf_func: pl.LazyFrame,
    lf_norm: pl.LazyFrame,
    ko_cols: List[str],
    sample_cols: List[str],
    id_col: str,
) -> pl.LazyFrame:
    """
    Generate the unstratified KO x Sample abundance table using Polars
    (Douglas et al., 2020 formulation). Returns a LazyFrame for callers
    expecting lazy chaining.
    """
    df_pivot = _compute_unstrat_ko_df(
        lf_func=lf_func,
        lf_norm=lf_norm,
        ko_cols=ko_cols,
        sample_cols=sample_cols,
        id_col=id_col,
    )
    return df_pivot.lazy()


@profile_memory
def run_metagenome_pipeline(
    table_path: Path,
    marker_path: Path,
    ko_predicted_path: Path,
    output_dir: Path,
    max_nsti: float = 1.7,
    *,
    strict_finite: bool = False,
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Normalize ASV abundances by marker copy numbers and compute unstratified
    functional (KO) abundances per sample in Polars (Douglas et al., 2020).

    Args:
        table_path: Path to feature table (``.biom`` or ``.tsv``/``.tsv.gz``).
        marker_path: Path to marker/NSTI table (``marker_nsti_predicted.tsv.gz``).
        ko_predicted_path: Path to predicted KO table (``KO_predicted.tsv.gz``).
        output_dir: Base output directory (writes under ``KO_metagenome_out/``).
        max_nsti: Maximum NSTI cutoff for retaining ASVs (default: ``1.7``).
        strict_finite: If ``True``, raise ``ValueError`` when non-finite
            (``inf``/``NaN``) values caused by ``marker_copies == 0`` would
            propagate into the unstratified KO x Sample output matrix.
        conda_env: Optional explicit conda environment fallback for ``biom``.
        tmp_dir: Optional disk-backed temporary directory propagated to ``biom``.

    Returns:
        Dictionary with paths ``'seqtab_norm'`` and ``'pred_metagenome_unstrat'``.
    """
    table_path = Path(table_path)
    marker_path = Path(marker_path)
    ko_predicted_path = Path(ko_predicted_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    metagenome_out_dir = output_dir / "KO_metagenome_out"
    metagenome_out_dir.mkdir(parents=True, exist_ok=True)

    seqtab_norm_path = metagenome_out_dir / "seqtab_norm.tsv.gz"
    pred_unstrat_path = metagenome_out_dir / "pred_metagenome_unstrat.tsv.gz"

    # --- BIOM Conversion Step (PATH-first biom, no hardcoded conda run) ---
    if table_path.suffix == ".biom":
        table_tsv_path = table_path.with_suffix(".tsv")
        print("     -> Converting BIOM to TSV for Polars processing...")
        convert_cmd = [
            "biom",
            "convert",
            "-i",
            str(table_path),
            "-o",
            str(table_tsv_path),
            "--to-tsv",
        ]
        run_tool_command(
            convert_cmd,
            check=True,
            conda_env=conda_env,
            tmp_dir=tmp_dir,
        )
        table_path_to_load = table_tsv_path
    else:
        table_path_to_load = table_path

    print("     -> Loading tables with Polars (Lazy)...")
    table_skip_rows = _count_leading_comment_rows(table_path_to_load)
    lf_table = pl.scan_csv(
        table_path_to_load,
        separator="\t",
        skip_rows=table_skip_rows,
        comment_prefix=None,
        try_parse_dates=False,
    )
    marker_skip_rows = _count_leading_comment_rows(marker_path)
    lf_marker = pl.scan_csv(
        marker_path,
        separator="\t",
        skip_rows=marker_skip_rows,
        comment_prefix=None,
        try_parse_dates=False,
    )
    func_skip_rows = _count_leading_comment_rows(ko_predicted_path)
    lf_func = pl.scan_csv(
        ko_predicted_path,
        separator="\t",
        skip_rows=func_skip_rows,
        comment_prefix=None,
        try_parse_dates=False,
    )

    table_schema = lf_table.collect_schema()
    marker_schema = lf_marker.collect_schema()
    func_schema = lf_func.collect_schema()

    id_cols: List[str] = []
    schema_info: List[Tuple[pl.Schema, str, Path]] = [
        (table_schema, "table file", table_path_to_load),
        (marker_schema, "marker file", marker_path),
        (func_schema, "function file", ko_predicted_path),
    ]

    for schema, file_desc, offending_path in schema_info:
        column_names = schema.names()
        asv_col = next((c for c in ASV_ID_CANDIDATES if c in column_names), None)
        if asv_col is None:
            raise pl.exceptions.ColumnNotFoundError(
                f"Could not find a valid ASV_ID column in {file_desc} ('{offending_path}'). "
                f"Expected one of: {ASV_ID_CANDIDATES}"
            )
        id_cols.append(asv_col)

    id_col_table, id_col_marker, id_col_func = id_cols

    lf_table = lf_table.rename({id_col_table: "ASV_ID"}).with_columns(
        pl.col("ASV_ID").cast(pl.String)
    )
    lf_marker = lf_marker.rename({id_col_marker: "ASV_ID"}).with_columns(
        pl.col("ASV_ID").cast(pl.String)
    )
    lf_func = lf_func.rename({id_col_func: "ASV_ID"}).with_columns(
        pl.col("ASV_ID").cast(pl.String)
    )
    id_col = "ASV_ID"

    # Validate duplicate IDs BEFORE filtering/joins (single scan per file,
    # reusing the NSTI-filtered IDs so KO_predicted.tsv.gz is not decompressed twice).
    print(f"     -> Validating IDs and filtering ASVs by NSTI <= {max_nsti}...")
    asvs_table_df = _validate_unique_ids(lf_table, id_col, "table file", table_path_to_load)
    asvs_marker_df = _validate_unique_ids(
        lf_marker,
        id_col,
        "marker file",
        marker_path,
        nsti_col="metadata_NSTI" if "metadata_NSTI" in marker_schema.names() else None,
        max_nsti=max_nsti,
    )
    asvs_func_df = _validate_unique_ids(
        lf_func,
        id_col,
        "function file",
        ko_predicted_path,
        nsti_col="metadata_NSTI" if "metadata_NSTI" in func_schema.names() else None,
        max_nsti=max_nsti,
    )

    # Filter by NSTI and drop metadata columns lazily (Douglas et al., 2020)
    lf_marker_filt = _filter_by_nsti_polars(lf_marker, max_nsti, id_col)
    lf_func_filt = _filter_by_nsti_polars(lf_func, max_nsti, id_col)

    common_asvs_df = (
        asvs_table_df.join(asvs_marker_df, on=id_col, how="inner")
        .join(asvs_func_df, on=id_col, how="inner")
    )
    del asvs_marker_df, asvs_func_df, asvs_table_df

    if common_asvs_df.height == 0:
        raise ValueError(
            f"Zero overlapping ASVs remained across table ('{table_path_to_load}'), "
            f"marker ('{marker_path}'), and function ('{ko_predicted_path}') "
            f"after NSTI <= {max_nsti} filtering."
        )

    common_asvs_lf = common_asvs_df.lazy()

    lf_table_common = lf_table.join(common_asvs_lf, on=id_col, how="inner")
    lf_marker_common = lf_marker_filt.join(common_asvs_lf, on=id_col, how="inner")
    lf_func_common = lf_func_filt.join(common_asvs_lf, on=id_col, how="inner")

    sample_cols = [c for c in table_schema.names() if c != id_col_table]
    ko_cols = [c for c in func_schema.names() if c.startswith("ko:")]

    # Marker copy-number normalization (collected once)
    lf_norm_plan = _normalize_by_marker_polars(
        lf_table_common, lf_marker_common, sample_cols, id_col
    )
    df_norm = lf_norm_plan.collect(engine="streaming")

    # Explicit alert when marker_copies == 0 produces inf/NaN (never silently coerce 0 -> 1)
    if sample_cols and df_norm.height > 0:
        non_finite_mask = pl.any_horizontal(
            [pl.col(s).is_infinite() | pl.col(s).is_nan() for s in sample_cols]
        )
        n_non_finite = int(df_norm.select(non_finite_mask.sum()).item() or 0)
        if n_non_finite > 0:
            msg = (
                f"Detected {n_non_finite} ASV(s) with inf/NaN normalized abundances "
                "caused by marker_copies == 0."
            )
            logger.warning(msg)
            print(f"     -> [Warning] {msg}")

    del lf_table_common, lf_marker_common, lf_norm_plan, common_asvs_lf
    gc.collect()

    df_norm_to_save = df_norm.rename({id_col: "normalized"})
    with gzip.open(seqtab_norm_path, "wb") as f:
        df_norm_to_save.write_csv(f, separator="\t")

    _validate_output(seqtab_norm_path, "Polars Normalization", "normalized sequence table")
    print(f"     -> Normalized table saved: {seqtab_norm_path.name}")

    # Unstratified KO aggregation (single streaming collect — no redundant second collect)
    print("     -> Generating unstratified KO predictions...")
    df_unstrat = _compute_unstrat_ko_df(
        lf_func=lf_func_common,
        lf_norm=df_norm.lazy(),
        ko_cols=ko_cols,
        sample_cols=sample_cols,
        id_col=id_col,
    )

    if sample_cols and df_unstrat.height > 0:
        unstrat_nf_mask = pl.any_horizontal(
            [pl.col(s).is_infinite() | pl.col(s).is_nan() for s in sample_cols]
        )
        n_unstrat_nf = int(df_unstrat.select(unstrat_nf_mask.sum()).item() or 0)
        if n_unstrat_nf > 0:
            nf_msg = (
                f"Non-finite (inf/NaN) values propagated to {n_unstrat_nf} KO row(s) "
                "in the unstratified KO x sample table (from marker_copies == 0 or non-finite KO predictions)."
            )
            logger.warning(nf_msg)
            print(f"     -> [Warning] {nf_msg}")
            if strict_finite:
                raise ValueError(nf_msg)

    del lf_func_common, df_norm
    gc.collect()

    with gzip.open(pred_unstrat_path, "wb") as f:
        df_unstrat.write_csv(f, separator="\t")

    _validate_output(
        pred_unstrat_path,
        "Polars Unstratified",
        "unstratified metagenome predictions",
    )
    print(f"     -> Unstratified predictions saved: {pred_unstrat_path.name}")

    return {
        "seqtab_norm": seqtab_norm_path,
        "pred_metagenome_unstrat": pred_unstrat_path,
    }
