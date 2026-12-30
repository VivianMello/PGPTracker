"""
Input file validators for PGPTracker CLI.

This module provides centralized validation logic for input files,
checking existence, format compatibility, and output verification.
"""

from dataclasses import dataclass, field
import gzip
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Sequence, Set, Union
import numpy as np
import polars as pl
from pgptracker.utils.profiling_tools.profiler import profile_memory

ASV_ID_CANDIDATES: List[str] = [
    "OTU/ASV_ID",
    "#OTU/ASV_ID",
    "ASV_ID",
    "#ASV_ID",
    "OTU_ID",
    "#OTU ID",
    "Feature ID",
    "feature-id",
    "sequence",
    "normalized",
]

_HASH_HEADER_CANDIDATES: Set[str] = set(ASV_ID_CANDIDATES) | {
    "#SampleID",
    "#Sample_ID",
    "#sample-id",
    "#sample_id",
}


def count_leading_comment_rows(path: Path, separator: str = "\t") -> int:
    """
    Count leading '#' comment lines in a tabular file (e.g., BIOM's
    '# Constructed from biom file') without swallowing a header line
    that starts with '#' (e.g., '#OTU ID\\tS1\\tS2' or '#SampleID\\tGroup')
    or a plain TSV/CSV header.
    """
    path = Path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    skip_rows = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if separator in line:
                first_col = line.split(separator, 1)[0].strip()
                if first_col in _HASH_HEADER_CANDIDATES:
                    break
            skip_rows += 1
    return skip_rows


_count_leading_comment_rows = count_leading_comment_rows


def _detect_separator(path: Path) -> str:
    """Detect ',' vs '\\t' for .csv(.gz) files; default to '\\t' for TSV/other files."""
    name_lower = path.name.lower()
    if not (name_lower.endswith(".csv") or name_lower.endswith(".csv.gz")):
        return "\t"
    opener = gzip.open if name_lower.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                first_tab = line.split("\t", 1)[0].strip()
                first_comma = line.split(",", 1)[0].strip()
                if first_tab in _HASH_HEADER_CANDIDATES:
                    return "\t"
                if first_comma in _HASH_HEADER_CANDIDATES:
                    return ","
                continue
            return "\t" if line.count("\t") > line.count(",") else ","
    return ","


def _read_tabular_file(
    path: Path,
    string_cols: Optional[Sequence[str]] = None,
) -> pl.DataFrame:
    """Read a TSV/CSV (optionally .gz) while safely skipping leading '#' comment lines."""
    sep = _detect_separator(path)
    skip_rows = count_leading_comment_rows(path, separator=sep)
    schema_overrides: Optional[Dict[str, pl.DataType]] = None
    if string_cols:
        header_cols = pl.read_csv(
            path,
            separator=sep,
            skip_rows=skip_rows,
            comment_prefix=None,
            n_rows=0,
        ).columns
        matched = {col: pl.String for col in string_cols if col in header_cols}
        if matched:
            schema_overrides = matched
    return pl.read_csv(
        path,
        separator=sep,
        skip_rows=skip_rows,
        comment_prefix=None,
        infer_schema_length=None,
        null_values=["NA", "nan", "NaN", "null", ""],
        try_parse_dates=False,
        schema_overrides=schema_overrides,
    )


class ValidationError(Exception):
    """Custom exception for input validation errors."""
    pass

def _validate_file(path: Path, file_type: str, valid_extensions: List[str]) -> List[str]:
    """
    Helper function to validate a single file's existence and extension.
    """
    errors = []
    
    if not path.exists():
        errors.append(f"{file_type} file not found: {path}")
    elif not path.is_file():
        errors.append(f"{file_type} path is not a file: {path}")
    elif path.stat().st_size == 0:
        errors.append(f"{file_type} file is empty: {path}")
    elif path.suffix not in valid_extensions:
        ext_list = ", ".join(valid_extensions)
        errors.append(
            f"Invalid {file_type.lower()} format: {path.suffix}\n"
            f" Expected: {ext_list}"
        )
    
    return errors

def validate_output_file(
    path: Path,
    tool_name: str,
    file_description: str
) -> None:
    """
    Validates that a tool's output file exists and is not empty.
    
    Args:
        path: Path to the output file.
        tool_name: Name of the tool (e.g., "PICRUSt2").
        file_description: Description (e.g., "phylogenetic tree").
        
    Raises:
        FileNotFoundError: If file doesn't exist.
        RuntimeError: If file is empty.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{tool_name} did not create {file_description}: {path}"
        )

    if path.stat().st_size == 0:
        raise RuntimeError(
            f"{tool_name} created empty {file_description}: {path}"
        )

def validate_inputs(
    rep_seqs: str,
    feature_table: str,
    output_dir: str
) -> Dict[str, Any]:
    """
    Validates all pipeline input files and prepares the output directory.
    
    Checks:
    - Existence and non-empty status.
    - Valid extensions (.qza, .fna, .biom).
    - Format compatibility (sequences and table must match ecosystem).
    
    Returns:
        dict: Validated paths and detected formats.
    """
    errors = []

    seq_path = Path(rep_seqs)
    table_path = Path(feature_table)
    out_path = Path(output_dir)
    
    # 1. Individual File Validation
    errors.extend(_validate_file(
        seq_path,
        "Sequences",
        ['.qza', '.fna', '.fasta', '.fa']
    ))
    
    errors.extend(_validate_file(
        table_path,
        "Feature table",
        ['.qza', '.biom']
    ))
    
    # 2. Cross-Validation (Format Compatibility)
    if seq_path.exists() and table_path.exists():
        seq_is_qza = seq_path.suffix == '.qza'
        table_is_qza = table_path.suffix == '.qza'
        
        # Rule: Both must be .qza OR both must be standard formats
        if seq_is_qza != table_is_qza:
            errors.append(
                "Format mismatch: inputs must be consistent.\n"
                f"  Sequences: {seq_path.suffix}\n"
                f"  Table: {table_path.suffix}\n"
                "  Valid pairs: (.qza + .qza) OR (.fna/.fasta + .biom)"
            )
    
    if errors:
        error_msg = "Input validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValidationError(error_msg)
    
    # 3. Output Preparation
    out_path.mkdir(parents=True, exist_ok=True)

    return {
        'sequences': seq_path,
        'table': table_path,
        'output': out_path,
        'seq_format': 'qza' if seq_path.suffix == '.qza' else 'fasta',
        'table_format': 'qza' if table_path.suffix == '.qza' else 'biom'
    }

def find_asv_column(df: Union[pl.DataFrame, pl.LazyFrame]) -> str:
    # Handle both DataFrame and LazyFrame
    if isinstance(df, pl.LazyFrame):
        cols = df.collect_schema().names()
    else:
        cols = df.columns

    asv_col = next((c for c in ASV_ID_CANDIDATES if c in cols), None)
    
    if asv_col is None:
        raise ValueError(f"ASV column not found. Expected one of: {ASV_ID_CANDIDATES}")
        
    return asv_col


def compute_file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hexadecimal MD5 digest for a file."""
    hasher = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file using streaming I/O."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def parse_md5_file(md5_path: Path) -> Dict[str, str]:
    """
    Parse a standard checksum file (``<md5>  <filename>`` per line) into
    a mapping of ``filename -> md5_hex``.
    """
    mapping: Dict[str, str] = {}
    for raw_line in md5_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            digest, fname = parts[0].strip().lower(), parts[1].strip().lstrip("*")
            mapping[fname] = digest
            mapping[Path(fname).name] = digest
    return mapping


@dataclass
class ValidationReport:
    """Structured result for ``pgptracker validate``."""

    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)
    strict: bool = False

    @property
    def passed(self) -> bool:
        """
        In default mode (strict=False), validation is non-blocking (warnings only).
        In --strict mode (strict=True), fails ONLY on objective errors
        (missing/empty file, invalid MD5, zero ID intersection, missing required columns).
        """
        if self.strict:
            return len(self.errors) == 0
        return True

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def format_summary(self) -> str:
        lines: List[str] = []
        if self.strict:
            mode_label = "STRICT"
        elif self.errors or self.warnings:
            mode_label = "WARNING (non-blocking)"
        else:
            mode_label = "OK (non-blocking)"
        lines.append(f"PGPTracker Validation Report [{mode_label}]")
        lines.append("=" * 60)

        if self.info:
            lines.append("Info:")
            for msg in self.info:
                lines.append(f"  [INFO] {msg}")

        if self.warnings:
            lines.append("Warnings (informational, non-blocking):")
            for msg in self.warnings:
                lines.append(f"  [WARN] {msg}")

        if self.errors:
            tag = "[ERROR]" if self.strict else "[WARN/ISSUE]"
            header = "Objective Errors (blocking in --strict):" if self.strict else "Issues Detected (non-blocking without --strict):"
            lines.append(header)
            for msg in self.errors:
                lines.append(f"  {tag} {msg}")

        status = "PASSED" if self.passed else "FAILED"
        lines.append("-" * 60)
        lines.append(
            f"Status: {status} | Errors: {len(self.errors)} | Warnings: {len(self.warnings)}"
        )
        return "\n".join(lines)


def _check_file_exists_nonempty(path: Path, label: str, report: ValidationReport) -> bool:
    if not path.exists():
        report.errors.append(f"{label} file not found: {path}")
        return False
    if not path.is_file():
        report.errors.append(f"{label} path is not a file: {path}")
        return False
    if path.stat().st_size == 0:
        report.errors.append(f"{label} file is empty: {path}")
        return False
    return True


def _check_md5_if_expected(
    path: Path,
    expected_md5: Optional[Dict[str, str]],
    report: ValidationReport,
) -> None:
    if not expected_md5:
        return
    expected = expected_md5.get(str(path)) or expected_md5.get(path.name)
    if not expected:
        return
    actual = compute_file_md5(path)
    if actual != expected.strip().lower():
        report.errors.append(
            f"MD5 mismatch for {path.name}: expected {expected.strip().lower()}, got {actual}"
        )
    else:
        report.info.append(f"MD5 verified for {path.name} ({actual[:12]}...)")


def _check_proportion_warning(
    numeric_values: np.ndarray,
    row_sums: Optional[np.ndarray],
    report: ValidationReport,
) -> None:
    """Emit an informational warning if values look like proportions/relative abundances."""
    finite = numeric_values[np.isfinite(numeric_values)]
    if finite.size == 0:
        return
    min_v = float(np.min(finite))
    max_v = float(np.max(finite))
    if min_v >= 0.0:
        if max_v <= 1.0 and max_v > 0.0:
            report.warnings.append(
                f"Values appear to be proportions/relative abundances (min={min_v:.4g}, max={max_v:.4g} <= 1.0). "
                "Verify whether raw counts or relative abundances were supplied."
            )
            return
        if row_sums is not None and row_sums.size > 0:
            pos_sums = row_sums[np.isfinite(row_sums) & (row_sums > 0)]
            if pos_sums.size > 0:
                if np.all(np.isclose(pos_sums, 1.0, atol=1e-2)):
                    report.warnings.append(
                        "Sample totals are all close to 1.0; table may contain proportions rather than raw counts."
                    )
                elif np.all(np.isclose(pos_sums, 100.0, atol=1e-1)):
                    report.warnings.append(
                        "Sample totals are all close to 100.0; table may contain percentages rather than raw counts."
                    )


def _extract_numeric_matrix(
    df: pl.DataFrame,
    cols: List[str],
    orientation: str,
    report: ValidationReport,
) -> Optional[np.ndarray]:
    """Convert abundance columns to a float64 numpy matrix, recording a structured error if non-numeric."""
    non_numeric = [c for c in cols if not df[c].dtype.is_numeric()]
    if non_numeric:
        preview = ", ".join(non_numeric[:10])
        suffix = f" (+{len(non_numeric) - 10} more)" if len(non_numeric) > 10 else ""
        report.errors.append(
            f"Input table (wide {orientation}) contains non-numeric abundance column(s): {preview}{suffix}"
        )
        return None
    try:
        return df.select(cols).to_numpy().astype(float, copy=False)
    except (ValueError, TypeError) as exc:
        report.errors.append(
            f"Input table (wide {orientation}) could not be converted to numeric abundances: {exc}"
        )
        return None


@profile_memory
def validate_dataset(
    *,
    input_table: Optional[Union[str, Path]] = None,
    metadata: Optional[Union[str, Path]] = None,
    marker_nsti: Optional[Union[str, Path]] = None,
    rep_seqs: Optional[Union[str, Path]] = None,
    feature_table_biom: Optional[Union[str, Path]] = None,
    input_format: str = "wide",
    orientation: str = "D_N",
    feature_col_name: Optional[str] = None,
    metadata_id_col: str = "#SampleID",
    group_col: Optional[str] = None,
    target_col: Optional[str] = None,
    sample_col: str = "Sample",
    value_col: str = "Total_PGPT_Abundance",
    max_nsti: float = 1.7,
    expected_md5: Optional[Dict[str, str]] = None,
    md5_file: Optional[Union[str, Path]] = None,
    strict: bool = False,
) -> ValidationReport:
    """
    Validate PGPTracker inputs and metadata.

    Objective errors (fail in ``--strict`` mode):
      - Missing or empty file
      - Invalid MD5 checksum (when ``expected_md5`` or ``md5_file`` is provided)
      - Missing required columns or non-numeric abundance columns
      - Zero ID intersection between feature table and metadata

    Informational warnings (always non-blocking, even in ``--strict`` mode):
      - Read / sample retention summary (no rigid 50%/60% cutoff)
      - NSTI distribution summary (no rigid cutoff)
      - Values that appear to be proportions / percentages
      - Class imbalance summary for ``group_col`` / ``target_col``
    """
    report = ValidationReport(strict=strict)

    md5_map: Dict[str, str] = {}
    if md5_file is not None:
        md5_p = Path(md5_file)
        if _check_file_exists_nonempty(md5_p, "MD5 checksum", report):
            md5_map.update(parse_md5_file(md5_p))
    if expected_md5:
        for k, v in expected_md5.items():
            md5_map[str(k)] = v
            md5_map[Path(str(k)).name] = v

    # Stage 1 raw files (optional)
    for opt_path, label in ((rep_seqs, "Sequences"), (feature_table_biom, "BIOM feature table")):
        if opt_path is not None:
            p = Path(opt_path)
            if _check_file_exists_nonempty(p, label, report):
                _check_md5_if_expected(p, md5_map, report)
                report.info.append(f"{label} OK: {p.name} ({p.stat().st_size} bytes)")

    # Feature table (TSV/CSV, handles BIOM leading '#' comments)
    table_samples: Optional[Set[str]] = None
    if input_table is not None:
        t_path = Path(input_table)
        if _check_file_exists_nonempty(t_path, "Input table", report):
            _check_md5_if_expected(t_path, md5_map, report)
            try:
                table_id_candidates = [
                    c for c in (
                        sample_col, metadata_id_col, feature_col_name,
                        "Sample", "#SampleID", "FeatureID", "OTU/ASV_ID", "ASV_ID",
                    )
                    if c
                ]
                if input_format == "wide" and orientation == "N_D":
                    sep_peek = _detect_separator(t_path)
                    skip_peek = count_leading_comment_rows(t_path, separator=sep_peek)
                    hdr_cols = pl.read_csv(
                        t_path,
                        separator=sep_peek,
                        skip_rows=skip_peek,
                        comment_prefix=None,
                        n_rows=0,
                    ).columns
                    if hdr_cols:
                        id_peek = sample_col if sample_col in hdr_cols else hdr_cols[0]
                        if id_peek not in table_id_candidates:
                            table_id_candidates.append(id_peek)
                df_tbl = _read_tabular_file(t_path, string_cols=table_id_candidates)
            except Exception as exc:
                report.errors.append(f"Failed to parse input table {t_path.name}: {exc}")
                df_tbl = None

            if df_tbl is not None:
                if df_tbl.height == 0 or len(df_tbl.columns) == 0:
                    report.errors.append(f"Input table has no data rows/columns: {t_path}")
                elif input_format == "long":
                    missing_cols = [c for c in (sample_col, value_col) if c not in df_tbl.columns]
                    if missing_cols:
                        report.errors.append(
                            f"Input table (long) missing required column(s): {', '.join(missing_cols)}"
                        )
                    else:
                        table_samples = set(df_tbl[sample_col].drop_nulls().cast(pl.Utf8).to_list())
                        report.info.append(
                            f"Input table (long): {df_tbl.height} rows, {len(table_samples)} unique samples"
                        )
                        vals = df_tbl[value_col].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                        sample_totals = (
                            df_tbl.group_by(sample_col)
                            .agg(pl.col(value_col).cast(pl.Float64, strict=False).sum().alias("_sum"))["_sum"]
                            .drop_nulls()
                            .to_numpy()
                        )
                        _check_proportion_warning(vals, sample_totals, report)
                else:
                    # Wide format
                    if orientation == "D_N":
                        id_col = feature_col_name or df_tbl.columns[0]
                        if id_col not in df_tbl.columns:
                            report.errors.append(
                                f"Input table (wide D_N) missing required feature ID column: '{id_col}'"
                            )
                        else:
                            sample_cols = [c for c in df_tbl.columns if c != id_col]
                            if not sample_cols:
                                report.errors.append("Input table (wide D_N) contains no sample columns.")
                            else:
                                table_samples = set(str(c) for c in sample_cols)
                                report.info.append(
                                    f"Input table (wide D_N): {df_tbl.height} features x {len(table_samples)} samples"
                                )
                                mat = _extract_numeric_matrix(df_tbl, sample_cols, "D_N", report)
                                if mat is not None:
                                    col_sums = np.nansum(mat, axis=0)
                                    _check_proportion_warning(mat, col_sums, report)
                                    zero_samples = int(np.sum(col_sums == 0))
                                    if zero_samples > 0:
                                        report.warnings.append(
                                            f"Read retention notice: {zero_samples}/{len(sample_cols)} sample(s) "
                                            "have zero total abundance."
                                        )
                    else:
                        # Wide N_D
                        id_col = sample_col if sample_col in df_tbl.columns else df_tbl.columns[0]
                        feat_cols = [c for c in df_tbl.columns if c != id_col]
                        if not feat_cols:
                            report.errors.append("Input table (wide N_D) contains no feature columns.")
                        else:
                            table_samples = set(df_tbl[id_col].drop_nulls().cast(pl.Utf8).to_list())
                            report.info.append(
                                f"Input table (wide N_D): {len(table_samples)} samples x {len(feat_cols)} features"
                            )
                            mat = _extract_numeric_matrix(df_tbl, feat_cols, "N_D", report)
                            if mat is not None:
                                row_sums = np.nansum(mat, axis=1)
                                _check_proportion_warning(mat, row_sums, report)
                                zero_samples = int(np.sum(row_sums == 0))
                                if zero_samples > 0:
                                    report.warnings.append(
                                        f"Read retention notice: {zero_samples}/{mat.shape[0]} sample(s) "
                                        "have zero total abundance."
                                    )

    # Metadata table
    meta_samples: Optional[Set[str]] = None
    df_meta: Optional[pl.DataFrame] = None
    if metadata is not None:
        m_path = Path(metadata)
        if _check_file_exists_nonempty(m_path, "Metadata", report):
            _check_md5_if_expected(m_path, md5_map, report)
            try:
                meta_id_candidates = [c for c in (metadata_id_col, "Sample", "#SampleID") if c]
                df_meta = _read_tabular_file(m_path, string_cols=meta_id_candidates)
            except Exception as exc:
                report.errors.append(f"Failed to parse metadata {m_path.name}: {exc}")
                df_meta = None

            if df_meta is not None:
                # Resolve sample ID column
                resolved_meta_id = None
                if metadata_id_col in df_meta.columns:
                    resolved_meta_id = metadata_id_col
                elif "Sample" in df_meta.columns:
                    resolved_meta_id = "Sample"
                elif "#SampleID" in df_meta.columns:
                    resolved_meta_id = "#SampleID"

                if resolved_meta_id is None:
                    report.errors.append(
                        f"Metadata missing required sample ID column '{metadata_id_col}' "
                        f"(available: {', '.join(df_meta.columns)})"
                    )
                else:
                    meta_id_series = df_meta[resolved_meta_id].drop_nulls().cast(pl.String)
                    dup_meta = (
                        pl.DataFrame({"_id": meta_id_series})
                        .group_by("_id")
                        .len()
                        .filter(pl.col("len") > 1)
                    )
                    if dup_meta.height > 0:
                        examples = dup_meta.sort("_id").get_column("_id").head(5).to_list()
                        report.errors.append(
                            f"Metadata contains {dup_meta.height} duplicate sample ID(s) in column "
                            f"'{resolved_meta_id}' (examples: {', '.join(str(x) for x in examples)})."
                        )
                    meta_samples = set(meta_id_series.to_list())
                    report.info.append(f"Metadata: {len(meta_samples)} unique samples")

                for col_req, col_label in ((group_col, "group_col"), (target_col, "target_col")):
                    if col_req:
                        if col_req not in df_meta.columns:
                            report.errors.append(
                                f"Metadata missing required column '{col_req}' (--{col_label.replace('_', '-')})"
                            )
                        else:
                            series = df_meta[col_req].drop_nulls()
                            if not series.dtype.is_numeric() or series.n_unique() <= 10:
                                vc = series.value_counts()
                                counts = vc["count"].to_list()
                                if len(counts) >= 2:
                                    min_c, max_c = min(counts), max(counts)
                                    ratio = max_c / max(min_c, 1)
                                    dist_str = ", ".join(
                                        f"{r[0]}={r[1]}" for r in vc.iter_rows()
                                    )
                                    report.info.append(f"Class distribution ({col_req}): {dist_str}")
                                    if ratio >= 2.0:
                                        report.warnings.append(
                                            f"Class imbalance notice for '{col_req}': ratio {ratio:.2f}:1 "
                                            f"({dist_str}). Informational only."
                                        )

    # Sample ID intersection check (objective error ONLY if intersection is 0)
    if table_samples is not None and meta_samples is not None:
        overlap = table_samples & meta_samples
        if len(overlap) == 0:
            report.errors.append(
                f"Zero sample ID intersection between input table ({len(table_samples)} samples) "
                f"and metadata ({len(meta_samples)} samples)."
            )
        else:
            retention_pct = 100.0 * len(overlap) / max(len(table_samples), 1)
            report.info.append(
                f"Sample ID overlap: {len(overlap)}/{len(table_samples)} table samples matched "
                f"({retention_pct:.1f}% retention)"
            )
            if len(overlap) < len(table_samples):
                report.warnings.append(
                    f"Partial sample retention: {len(overlap)} shared samples "
                    f"(table={len(table_samples)}, metadata={len(meta_samples)}, retention={retention_pct:.1f}%). "
                    "Informational only."
                )
            elif len(overlap) < len(meta_samples):
                extra_meta = len(meta_samples) - len(overlap)
                report.info.append(
                    f"All {len(table_samples)} table samples matched metadata "
                    f"({extra_meta} unmatched metadata sample(s) ignored)."
                )

    # Optional NSTI file check (purely informational warning, handles '#' comments)
    if marker_nsti is not None:
        n_path = Path(marker_nsti)
        if _check_file_exists_nonempty(n_path, "Marker NSTI", report):
            _check_md5_if_expected(n_path, md5_map, report)
            try:
                df_nsti = _read_tabular_file(n_path, string_cols=ASV_ID_CANDIDATES)
                nsti_col = next(
                    (c for c in df_nsti.columns if "nsti" in c.lower()), None
                )
                if nsti_col is None:
                    report.errors.append(
                        f"Marker NSTI file missing NSTI column (available: {', '.join(df_nsti.columns)})"
                    )
                else:
                    nsti_vals = df_nsti[nsti_col].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
                    if nsti_vals.size > 0:
                        above = int(np.sum(nsti_vals > max_nsti))
                        pct_above = 100.0 * above / nsti_vals.size
                        med = float(np.median(nsti_vals))
                        mean_v = float(np.mean(nsti_vals))
                        report.info.append(
                            f"NSTI summary ({nsti_vals.size} ASVs): median={med:.3f}, mean={mean_v:.3f}, "
                            f"above {max_nsti}: {above} ({pct_above:.1f}%)"
                        )
                        if above > 0:
                            report.warnings.append(
                                f"NSTI notice: {above}/{nsti_vals.size} ASVs ({pct_above:.1f}%) exceed "
                                f"max_nsti={max_nsti}. Informational only."
                            )
            except Exception as exc:
                report.errors.append(f"Failed to parse marker NSTI file {n_path.name}: {exc}")

    return report