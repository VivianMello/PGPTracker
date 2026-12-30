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
from typing import Any, Dict, List, Optional, Sequence, Tuple
import gc
import gzip
import io
import logging

import numpy as np
import polars as pl

from pgptracker.stage1_processing.organelle_filter import (
    filter_organelles_df,
    load_organelle_map,
    write_organelle_summary,
)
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


_DEFAULT_KO_ASV_CHUNK_SIZE = 1500
_DEFAULT_KO_STREAM_CHUNK_BYTES = 48 * 1024 * 1024  # ~48 MiB uncompressed text (~1,100-1,500 ASVs)


def _accumulate_ko_chunk(
    acc: np.ndarray,
    has_contrib: np.ndarray,
    G_chunk: np.ndarray,
    N_chunk: np.ndarray,
) -> None:
    """
    Accumulate ``G_chunk.T @ N_chunk`` in float64 while preserving exact
    non-finite (``NaN``/``inf``) propagation and zero-exclusion semantics.

    Entries with ``<= 0`` are excluded (treated as absent, so ``0 * NaN`` or
    ``0 * inf`` does not contaminate unrelated KOs). Non-finite values in
    ``G_chunk`` or ``N_chunk`` propagate strictly to KOs/samples with an
    active partner entry.
    """
    if G_chunk.shape[0] == 0 or G_chunk.shape[1] == 0 or N_chunk.shape[1] == 0:
        return

    g_finite = np.isfinite(G_chunk)
    n_finite = np.isfinite(N_chunk)

    if g_finite.all() and n_finite.all():
        G_work = np.maximum(G_chunk, 0.0) if np.any(G_chunk < 0.0) else G_chunk
        N_work = np.maximum(N_chunk, 0.0) if np.any(N_chunk < 0.0) else N_chunk
        active_rows = (N_work > 0.0).any(axis=1)
        if np.any(active_rows):
            has_contrib |= (G_work[active_rows] > 0.0).any(axis=0)
            acc += G_work.T @ N_work
        return

    # Slow path: separate finite rows (fast BLAS) from rows with NaN/inf
    row_has_nf = (~g_finite).any(axis=1) | (~n_finite).any(axis=1)
    clean_idx = np.flatnonzero(~row_has_nf)
    if clean_idx.size > 0:
        G_clean = G_chunk[clean_idx]
        N_clean = N_chunk[clean_idx]
        if np.any(G_clean < 0.0):
            G_clean = np.maximum(G_clean, 0.0)
        if np.any(N_clean < 0.0):
            N_clean = np.maximum(N_clean, 0.0)
        active_clean = (N_clean > 0.0).any(axis=1)
        if np.any(active_clean):
            has_contrib |= (G_clean[active_clean] > 0.0).any(axis=0)
            acc += G_clean.T @ N_clean

    nf_idx = np.flatnonzero(row_has_nf)
    for r in nf_idx:
        g_row = G_chunk[r]
        n_row = N_chunk[r]
        keep_g = np.isnan(g_row) | np.isinf(g_row) | (g_row > 0.0)
        keep_n = np.isnan(n_row) | np.isinf(n_row) | (n_row > 0.0)
        k_idx = np.flatnonzero(keep_g)
        s_idx = np.flatnonzero(keep_n)
        if k_idx.size > 0 and s_idx.size > 0:
            acc[np.ix_(k_idx, s_idx)] += np.outer(g_row[k_idx], n_row[s_idx])
            has_contrib[k_idx] = True


def _build_unstrat_df_from_accumulator(
    acc: np.ndarray,
    has_contrib: np.ndarray,
    ko_cols: Sequence[str],
    sample_cols: Sequence[str],
) -> pl.DataFrame:
    """Materialize the final KO x Sample Polars DataFrame from float64 accumulator arrays."""
    empty_schema: Dict[str, pl.DataType] = {"function": pl.String}
    for s in sample_cols:
        empty_schema[s] = pl.Float64

    kept_idx = np.flatnonzero(has_contrib)
    if kept_idx.size == 0 or not sample_cols:
        return pl.DataFrame(schema=empty_schema)

    kept_kos = [ko_cols[i] for i in kept_idx]
    data: Dict[str, object] = {"function": kept_kos}
    sub_acc = acc[kept_idx, :]
    for s_i, s_name in enumerate(sample_cols):
        data[s_name] = sub_acc[:, s_i]
    return pl.DataFrame(data)


@profile_memory
def _compute_unstrat_ko_df(
    lf_func: pl.LazyFrame,
    lf_norm: pl.LazyFrame,
    ko_cols: List[str],
    sample_cols: List[str],
    id_col: str,
    chunk_size: int = _DEFAULT_KO_ASV_CHUNK_SIZE,
) -> pl.DataFrame:
    """
    Compute unstratified functional abundance matrix (KO x Sample) using
    chunked ASV float64 matrix multiplication (Douglas et al., 2020):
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

    df_norm = lf_norm.select(
        [pl.col(id_col).cast(pl.String)]
        + [pl.col(s).cast(pl.Float64) for s in sample_cols]
    ).collect(engine="streaming")

    if df_norm.height == 0:
        return _build_unstrat_df_from_accumulator(
            np.empty((len(ko_cols), len(sample_cols)), dtype=np.float64),
            np.zeros(len(ko_cols), dtype=bool),
            ko_cols,
            sample_cols,
        )

    norm_ids = df_norm.get_column(id_col).to_list()
    asv_to_idx = {asv_id: idx for idx, asv_id in enumerate(norm_ids)}
    N_mat = df_norm.select(sample_cols).to_numpy().astype(np.float64, copy=False)

    acc = np.zeros((len(ko_cols), len(sample_cols)), dtype=np.float64)
    has_contrib = np.zeros(len(ko_cols), dtype=bool)
    step = max(int(chunk_size), 1)

    for start in range(0, len(norm_ids), step):
        batch_ids = norm_ids[start : start + step]
        chunk_df = (
            lf_func.filter(pl.col(id_col).cast(pl.String).is_in(batch_ids))
            .select(
                [pl.col(id_col).cast(pl.String)]
                + [pl.col(k).cast(pl.Float64) for k in ko_cols]
            )
            .collect(engine="streaming")
        )
        if chunk_df.height == 0:
            continue
        chunk_ids = chunk_df.get_column(id_col).to_list()
        n_rows_idx = [asv_to_idx[a] for a in chunk_ids]
        G_chunk = chunk_df.select(ko_cols).to_numpy(order="fortran").astype(
            np.float64, copy=False
        )
        N_chunk = N_mat[n_rows_idx]
        _accumulate_ko_chunk(acc, has_contrib, G_chunk, N_chunk)
        del chunk_df, G_chunk, N_chunk

    return _build_unstrat_df_from_accumulator(acc, has_contrib, ko_cols, sample_cols)


@profile_memory
def _stream_ko_predicted_and_accumulate(
    ko_predicted_path: Path,
    func_skip_rows: int,
    id_col_func: str,
    ko_cols: List[str],
    has_func_nsti: bool,
    max_nsti: float,
    df_norm_tm: pl.DataFrame,
    sample_cols: List[str],
    id_col: str,
    chunk_bytes: int = _DEFAULT_KO_STREAM_CHUNK_BYTES,
) -> Tuple[pl.DataFrame, List[int]]:
    """
    Stream ``KO_predicted.tsv(.gz)`` once in bounded uncompressed byte chunks,
    validating duplicate ASV IDs across all rows, applying ``metadata_NSTI <= max_nsti``,
    aligning matching ASVs against ``df_norm_tm``, and accumulating float64
    ``G_chunk.T @ N_chunk`` without full table unpivot/join blow-up.

    Returns:
        Tuple of ``(df_unstrat, matched_norm_row_indices)``.
    """
    norm_ids = df_norm_tm.get_column(id_col).cast(pl.String).to_list()
    asv_to_idx = {asv_id: idx for idx, asv_id in enumerate(norm_ids)}
    N_mat = (
        df_norm_tm.select(sample_cols).to_numpy().astype(np.float64, copy=False)
        if sample_cols and df_norm_tm.height > 0
        else np.empty((df_norm_tm.height, 0), dtype=np.float64)
    )

    acc = np.zeros((len(ko_cols), len(sample_cols)), dtype=np.float64)
    has_contrib = np.zeros(len(ko_cols), dtype=bool)
    seen_func_ids: set[str] = set()
    matched_norm_indices: List[int] = []

    is_gz = ko_predicted_path.suffix.lower() == ".gz"
    opener = gzip.open if is_gz else open

    with opener(ko_predicted_path, "rb") as fh:
        for _ in range(func_skip_rows):
            fh.readline()
        header_bytes = fh.readline()
        if not header_bytes:
            return (
                _build_unstrat_df_from_accumulator(acc, has_contrib, ko_cols, sample_cols),
                matched_norm_indices,
            )

        header_cols = header_bytes.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
        ko_set = set(ko_cols)
        chunk_schema: Dict[str, pl.DataType] = {}
        for col in header_cols:
            if col == id_col_func:
                chunk_schema[col] = pl.String
            elif col in ko_set or col == "metadata_NSTI":
                chunk_schema[col] = pl.Float64
            else:
                chunk_schema[col] = pl.String

        select_cols = [id_col_func] + (["metadata_NSTI"] if has_func_nsti else []) + ko_cols

        while True:
            block = fh.read(chunk_bytes)
            if not block:
                break
            if not block.endswith(b"\n"):
                rest = fh.readline()
                if rest:
                    block += rest

            chunk_df = pl.read_csv(
                io.BytesIO(header_bytes + block),
                separator="\t",
                schema=chunk_schema,
                columns=select_cols,
                null_values=["NA"],
                comment_prefix=None,
                try_parse_dates=False,
            )
            del block
            if chunk_df.height == 0:
                continue

            # Validate uniqueness across ALL rows of KO_predicted before NSTI filtering
            raw_ids = chunk_df.get_column(id_col_func).to_list()
            dup_list: List[str] = []
            for aid in raw_ids:
                if aid in seen_func_ids:
                    dup_list.append(aid)
                else:
                    seen_func_ids.add(aid)
            if dup_list:
                sample_dups = sorted(set(dup_list))[:5]
                raise ValueError(
                    f"Duplicate ASV/feature ID(s) detected in function file ('{ko_predicted_path}'): "
                    f"{len(dup_list)} duplicate row(s), e.g. {sample_dups}. "
                    "Deduplicate input IDs before running metagenome aggregation."
                )

            if has_func_nsti:
                nsti_vals = chunk_df.get_column("metadata_NSTI").to_numpy()
                nsti_pass = np.isfinite(nsti_vals) & (nsti_vals <= max_nsti)
            else:
                nsti_pass = None

            g_rows: List[int] = []
            n_rows_idx: List[int] = []
            for r_i, aid in enumerate(raw_ids):
                if nsti_pass is not None and not nsti_pass[r_i]:
                    continue
                n_idx = asv_to_idx.get(aid)
                if n_idx is not None:
                    g_rows.append(r_i)
                    n_rows_idx.append(n_idx)

            if not g_rows:
                del chunk_df
                continue

            matched_norm_indices.extend(n_rows_idx)
            if ko_cols and sample_cols:
                if len(g_rows) == len(raw_ids):
                    G_sub = chunk_df.select(ko_cols).to_numpy(order="fortran").astype(
                        np.float64, copy=False
                    )
                else:
                    G_sub = (
                        chunk_df[g_rows]
                        .select(ko_cols)
                        .to_numpy(order="fortran")
                        .astype(np.float64, copy=False)
                    )
                N_sub = N_mat[n_rows_idx]
                _accumulate_ko_chunk(acc, has_contrib, G_sub, N_sub)
                del G_sub, N_sub
            del chunk_df

    df_unstrat = _build_unstrat_df_from_accumulator(acc, has_contrib, ko_cols, sample_cols)
    return df_unstrat, matched_norm_indices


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
    taxonomy_tsv: Optional[Path] = None,
    keep_organelles: bool = False,
    conda_env: Optional[str] = None,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, Any]:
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
        taxonomy_tsv: Optional QIIME 2 taxonomy TSV used to filter organellar
            and non-prokaryotic ASVs before KO aggregation.
        keep_organelles: If ``True``, retain Mitochondria/Chloroplast/Eukaryota
            ASVs while still logging detected counts and normalized read share.
        conda_env: Optional explicit conda environment fallback for ``biom``.
        tmp_dir: Optional disk-backed temporary directory propagated to ``biom``.

    Returns:
        Dictionary with paths ``'seqtab_norm'``, ``'pred_metagenome_unstrat'``,
        and optional ``'organelle_filter_summary'`` (when ``taxonomy_tsv`` is provided).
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
    table_opener = gzip.open if table_path_to_load.suffix.lower() == ".gz" else open
    with table_opener(table_path_to_load, "rt", encoding="utf-8", errors="replace") as fh:
        for _ in range(table_skip_rows):
            fh.readline()
        table_header_line = fh.readline().rstrip("\r\n")
    table_col_names = table_header_line.split("\t") if table_header_line else []
    table_id_col = next((c for c in ASV_ID_CANDIDATES if c in table_col_names), None)
    table_overrides = (
        {
            c: (pl.String if c == table_id_col else pl.Float64)
            for c in table_col_names
        }
        if table_id_col is not None
        else None
    )
    lf_table = pl.scan_csv(
        table_path_to_load,
        separator="\t",
        skip_rows=table_skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=["NA", "nan", "NaN"],
        try_parse_dates=False,
        schema_overrides=table_overrides,
    )
    marker_skip_rows = _count_leading_comment_rows(marker_path)
    marker_opener = gzip.open if marker_path.suffix.lower() == ".gz" else open
    with marker_opener(marker_path, "rt", encoding="utf-8", errors="replace") as fh:
        for _ in range(marker_skip_rows):
            fh.readline()
        marker_header_line = fh.readline().rstrip("\r\n")
    marker_col_names = marker_header_line.split("\t") if marker_header_line else []
    marker_id_col = next((c for c in ASV_ID_CANDIDATES if c in marker_col_names), None)
    marker_overrides = (
        {
            c: (
                pl.String
                if c == marker_id_col or c == "closest_reference_genome"
                else pl.Float64
            )
            for c in marker_col_names
        }
        if marker_id_col is not None
        else None
    )
    lf_marker = pl.scan_csv(
        marker_path,
        separator="\t",
        skip_rows=marker_skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=["NA", "nan", "NaN"],
        try_parse_dates=False,
        schema_overrides=marker_overrides,
    )
    func_skip_rows = _count_leading_comment_rows(ko_predicted_path)
    func_opener = gzip.open if ko_predicted_path.suffix.lower() == ".gz" else open
    with func_opener(ko_predicted_path, "rt", encoding="utf-8", errors="replace") as fh:
        for _ in range(func_skip_rows):
            fh.readline()
        func_header_line = fh.readline().rstrip("\r\n")
    func_col_names = func_header_line.split("\t") if func_header_line else []

    table_schema = lf_table.collect_schema()
    marker_schema = lf_marker.collect_schema()

    id_cols: List[str] = []
    schema_info: List[Tuple[List[str], str, Path]] = [
        (table_schema.names(), "table file", table_path_to_load),
        (marker_schema.names(), "marker file", marker_path),
        (func_col_names, "function file", ko_predicted_path),
    ]

    for column_names, file_desc, offending_path in schema_info:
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
    id_col = "ASV_ID"

    # Validate duplicate IDs BEFORE filtering/joins on table and marker.
    # KO_predicted is validated, NSTI-filtered, intersected, and accumulated
    # in a single streaming pass below so its gzip stream is decompressed once.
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

    # Filter marker by NSTI and drop metadata columns lazily (Douglas et al., 2020)
    lf_marker_filt = _filter_by_nsti_polars(lf_marker, max_nsti, id_col)

    tm_asvs_df = asvs_table_df.join(asvs_marker_df, on=id_col, how="inner")
    del asvs_marker_df, asvs_table_df

    if tm_asvs_df.height == 0:
        raise ValueError(
            f"Zero overlapping ASVs remained across table ('{table_path_to_load}'), "
            f"marker ('{marker_path}'), and function ('{ko_predicted_path}') "
            f"after NSTI <= {max_nsti} filtering."
        )

    tm_asvs_lf = tm_asvs_df.lazy()
    lf_table_tm = lf_table.join(tm_asvs_lf, on=id_col, how="inner")
    lf_marker_tm = lf_marker_filt.join(tm_asvs_lf, on=id_col, how="inner")

    sample_cols = [c for c in table_schema.names() if c != id_col_table]
    ko_cols = [c for c in func_col_names if c.startswith("ko:")]
    if not ko_cols:
        raise ValueError(
            f"Zero KO columns (prefix 'ko:') found in function prediction file "
            f"'{ko_predicted_path}'. Found columns: {func_col_names[:10]}"
        )
    has_func_nsti = "metadata_NSTI" in func_col_names

    # Marker copy-number normalization (collected once for table x marker overlap)
    lf_norm_plan = _normalize_by_marker_polars(
        lf_table_tm, lf_marker_tm, sample_cols, id_col
    )
    df_norm_tm = lf_norm_plan.collect(engine="streaming")
    del lf_table_tm, lf_marker_tm, lf_norm_plan, tm_asvs_lf, tm_asvs_df

    organelle_summary: Optional[Dict[str, Any]] = None
    if taxonomy_tsv is not None:
        organelle_map = load_organelle_map(Path(taxonomy_tsv))
        df_norm_tm, organelle_summary = filter_organelles_df(
            df_norm_tm,
            id_col=id_col,
            sample_cols=sample_cols,
            organelle_map=organelle_map,
            keep_organelles=keep_organelles,
            context="run_metagenome_pipeline",
        )
        write_organelle_summary(organelle_summary, output_dir)

    # Single streaming pass over KO_predicted.tsv(.gz): duplicate check + NSTI + chunked BLAS matmul
    print("     -> Generating unstratified KO predictions (chunked float64 accumulation)...")
    df_unstrat, matched_norm_indices = _stream_ko_predicted_and_accumulate(
        ko_predicted_path=ko_predicted_path,
        func_skip_rows=func_skip_rows,
        id_col_func=id_col_func,
        ko_cols=ko_cols,
        has_func_nsti=has_func_nsti,
        max_nsti=max_nsti,
        df_norm_tm=df_norm_tm,
        sample_cols=sample_cols,
        id_col=id_col,
    )

    if not matched_norm_indices:
        raise ValueError(
            f"Zero overlapping ASVs remained across table ('{table_path_to_load}'), "
            f"marker ('{marker_path}'), and function ('{ko_predicted_path}') "
            f"after NSTI <= {max_nsti} filtering."
        )

    # Restrict normalized table to exact 3-way intersection (table x marker x KO_predicted)
    matched_idx_sorted = sorted(matched_norm_indices)
    df_norm = df_norm_tm[matched_idx_sorted]
    del df_norm_tm, matched_norm_indices, matched_idx_sorted
    gc.collect()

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

    df_norm_to_save = df_norm.rename({id_col: "normalized"})
    with gzip.open(seqtab_norm_path, "wb") as f:
        df_norm_to_save.write_csv(f, separator="\t")

    _validate_output(seqtab_norm_path, "Polars Normalization", "normalized sequence table")
    print(f"     -> Normalized table saved: {seqtab_norm_path.name}")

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

    del df_norm
    gc.collect()

    if df_unstrat.height == 0:
        raise ValueError(
            f"Zero non-zero KO abundances produced across all samples from "
            f"'{table_path_to_load}' and '{ko_predicted_path}'. "
            "Verify that the feature table contains positive abundances."
        )

    with gzip.open(pred_unstrat_path, "wb") as f:
        df_unstrat.write_csv(f, separator="\t")

    _validate_output(
        pred_unstrat_path,
        "Polars Unstratified",
        "unstratified metagenome predictions",
    )
    print(f"     -> Unstratified predictions saved: {pred_unstrat_path.name}")

    result: Dict[str, Any] = {
        "seqtab_norm": seqtab_norm_path,
        "pred_metagenome_unstrat": pred_unstrat_path,
    }
    if organelle_summary is not None:
        result["organelle_filter_summary"] = organelle_summary
    return result
