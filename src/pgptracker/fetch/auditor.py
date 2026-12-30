"""
Dataset auditor for PGPTracker fetch.

Classifies ENA/NCBI runs into assay categories, flags mixed BioProjects,
layout/file-count mismatches, missing ENA FASTQs, missing/constant metadata,
estimated download size (GB), and Brazilian origin (SisGen review notice).
Writes fetch_plan.tsv, metadata_raw.tsv, metadata_clean.tsv,
dataset_audit_report.json, and dataset_audit_report.md.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pgptracker.fetch.ncbi_client import REGION_16S_LABELS, extract_region_hints

ASSAY_16S = "16S_AMPLICON"
ASSAY_ITS = "ITS_OR_FUNGI"
ASSAY_OTHER_AMPLICON = "OTHER_AMPLICON"
ASSAY_WGS = "WGS"
ASSAY_TRANSCRIPTOME = "TRANSCRIPTOME"
ASSAY_UNKNOWN = "UNKNOWN"

_TRANSCRIPTOME_STRATEGIES = {"RNA-SEQ", "EST", "FL-CDNA", "NCRNA-SEQ", "MIRNA-SEQ", "SSRNA-SEQ"}
_TRANSCRIPTOME_SOURCES = {"TRANSCRIPTOMIC", "METATRANSCRIPTOMIC", "TRANSCRIPTOMIC SINGLE CELL"}
_WGS_STRATEGIES = {"WGS", "WGA", "WXS", "WCS", "CLONE", "POOLCLONE", "FINISHING"}
_BRAZIL_RE = re.compile(r"(?<![A-Za-z0-9])bra[sz]il(?![A-Za-z0-9])", re.IGNORECASE)
_FUNGI_RE = re.compile(
    r"(?<![A-Za-z])ITS(?![A-Za-z])"
    r"|(?:[fg]ITS7|ITS(?:[1-5]F?|1[\-_ ]?F|86F))(?![0-9])"
    r"|(?i:(?<![a-z])(?:its[1-5]f?|its1[\-_ ]?f|its86f|[fg]its7|internal\s+transcribed\s+spacer)(?![0-9]))"
    r"|(?i:(?<![A-Za-z0-9])(?:fungi|fungal|mycobiome|mycota|yeast|ascomycota|basidiomycota)(?![A-Za-z0-9]))"
)
_16S_RE = re.compile(
    r"16S(?:\s*r(?:RNA|DNA))?"
    r"|(?i:(?<![a-z0-9])16s(?:\s*r(?:rna|dna))?(?![0-9])"
    r"|(?<![A-Za-z0-9])(?:v1[\-_ ]?v?3|v3[\-_ ]?v?4|v4|v4[\-_ ]?v?5|v5[\-_ ]?v?6|v5[\-_ ]?v?7"
    r"|515f|806r|341f|805r|27f|338f|799f|907r|1175r|1193r|1492r)(?![A-Za-z0-9]))"
)
_OTHER_MARKER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:18s|coi|cox1|rbcl|matk|28s|trnl|nifh|amoa|gyrb)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _detect_marker_flags(text: str, hints: Sequence[str]) -> Tuple[bool, bool, bool]:
    has_its = "ITS" in hints or bool(_FUNGI_RE.search(text))
    has_16s = any(h in REGION_16S_LABELS for h in hints) or bool(_16S_RE.search(text))
    has_other = "18S" in hints or bool(_OTHER_MARKER_RE.search(text))
    return has_its, has_16s, has_other


def classify_run(
    run: Dict[str, Any],
    sra_meta: Optional[Dict[str, Any]] = None,
    biosample_meta: Optional[Dict[str, Any]] = None,
    project_hints: Optional[Sequence[str]] = None,
) -> Tuple[str, List[str]]:
    """
    Deterministically classify a single ENA/NCBI run and return ``(assay_class, region_hints)``.
    """
    sra_meta = sra_meta or {}
    biosample_meta = biosample_meta or {}
    project_hints = list(project_hints or [])

    strategy = (run.get("library_strategy") or sra_meta.get("library_strategy") or "").upper()
    source = (run.get("library_source") or sra_meta.get("library_source") or "").upper()
    selection = (run.get("library_selection") or sra_meta.get("library_selection") or "").upper()
    sci_name = str(run.get("scientific_name") or "")

    # Primary run-specific fields (prioritized when conflicting 16S + ITS mentions exist)
    primary_parts = [
        str(biosample_meta.get("target_gene") or ""),
        str(biosample_meta.get("target_subfragment") or ""),
        str(biosample_meta.get("pcr_primers") or ""),
        str(sra_meta.get("library_name") or run.get("library_name") or ""),
        str(run.get("sample_alias") or ""),
        str(sra_meta.get("sample_title") or run.get("sample_title") or ""),
        str(biosample_meta.get("sample_title") or ""),
    ]
    secondary_parts = [
        sci_name,
        str(sra_meta.get("experiment_title") or run.get("experiment_title") or ""),
        str(sra_meta.get("design_description") or ""),
    ]
    primary_text = " ".join(p for p in primary_parts if p)
    run_text = " ".join(p for p in (primary_parts + secondary_parts) if p)

    primary_hints = list(
        dict.fromkeys(
            extract_region_hints(primary_text)
            + list(biosample_meta.get("_region_hints") or [])
        )
    )
    run_hints = list(
        dict.fromkeys(
            extract_region_hints(run_text)
            + list(sra_meta.get("region_hints") or [])
            + list(biosample_meta.get("_region_hints") or [])
        )
    )

    # 1. Transcriptome
    if strategy in _TRANSCRIPTOME_STRATEGIES or source in _TRANSCRIPTOME_SOURCES:
        return ASSAY_TRANSCRIPTOME, run_hints

    # 2. WGS / Shotgun metagenomics
    if strategy in _WGS_STRATEGIES or (
        strategy not in ("AMPLICON", "")
        and selection in ("RANDOM", "RANDOM PCR")
        and not any(h in REGION_16S_LABELS for h in run_hints)
    ):
        return ASSAY_WGS, run_hints
    if strategy == "" and source == "METAGENOMIC" and selection == "RANDOM":
        return ASSAY_WGS, run_hints

    # 3. Amplicon runs (explicit strategy, PCR selection, or clear marker hints)
    is_amplicon = strategy == "AMPLICON" or selection == "PCR" or bool(run_hints)
    if is_amplicon:
        has_its, has_16s, has_other = _detect_marker_flags(run_text, run_hints)

        # Resolve conflicts using primary run-specific marker fields first
        if has_its and has_16s:
            p_its, p_16s, _ = _detect_marker_flags(primary_text, primary_hints)
            if p_its and not p_16s:
                return ASSAY_ITS, run_hints
            if p_16s and not p_its:
                return ASSAY_16S, run_hints

        if has_its and not has_16s:
            return ASSAY_ITS, run_hints
        if has_16s:
            return ASSAY_16S, run_hints
        if has_other:
            return ASSAY_OTHER_AMPLICON, run_hints

        # Fall back to project-level hints (including ENA study_title) only when run-level markers are silent
        fallback_hints = list(
            dict.fromkeys(project_hints + extract_region_hints(str(run.get("study_title") or "")))
        )
        proj_has_its = "ITS" in fallback_hints
        proj_has_16s = any(h in REGION_16S_LABELS for h in fallback_hints)
        if proj_has_its and not proj_has_16s:
            return ASSAY_ITS, list(dict.fromkeys(run_hints + fallback_hints))
        if proj_has_16s and not proj_has_its:
            return ASSAY_16S, list(dict.fromkeys(run_hints + fallback_hints))
        return ASSAY_OTHER_AMPLICON, run_hints

    return ASSAY_UNKNOWN, run_hints


def _detect_brazil_origin(
    biosamples: Dict[str, Dict[str, Any]],
    bioproject_info: Dict[str, Any],
    sra_runs: Dict[str, Dict[str, Any]],
    ena_runs: Sequence[Dict[str, Any]] = (),
) -> bool:
    """Return True if any BioSample, BioProject, SRA, or ENA field indicates Brazil/Brasil."""
    texts: List[str] = [
        str(bioproject_info.get("title") or ""),
        str(bioproject_info.get("description") or ""),
    ]
    for bs in biosamples.values():
        for k, v in bs.items():
            if k.startswith("_"):
                continue
            texts.append(str(v))
    for sra in sra_runs.values():
        texts.append(str(sra.get("study_title") or ""))
        texts.append(str(sra.get("study_abstract") or ""))
        texts.append(str(sra.get("sample_title") or ""))
    for run in ena_runs:
        for key in ("study_title", "experiment_title", "sample_title", "sample_alias", "scientific_name"):
            val = run.get(key)
            if val:
                texts.append(str(val))
    return any(_BRAZIL_RE.search(t) for t in texts if t)


_RESERVED_META_COLS = frozenset({
    "run_accession",
    "sample_accession",
    "experiment_accession",
    "assay_class",
    "library_layout",
    "scientific_name",
    "#SampleID",
})


def _write_tsv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            delimiter="\t",
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})


def audit_bioproject(
    accession: str,
    ena_runs: Sequence[Dict[str, Any]],
    ncbi_metadata: Optional[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Any]:
    """
    Audit ENA runs + NCBI metadata and write all audit/metadata reports to ``output_dir``.

    Writes:
      - ``fetch_plan.tsv``
      - ``metadata_raw.tsv``
      - ``metadata_clean.tsv`` (with ``#SampleID``)
      - ``dataset_audit_report.json``
      - ``dataset_audit_report.md``

    Returns:
      Dict containing ``report`` (audit summary dict) and ``enriched_runs`` (list).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ncbi_metadata = ncbi_metadata or {}
    bioproject_info = ncbi_metadata.get("bioproject") or {}
    project_hints = list(ncbi_metadata.get("project_region_hints") or [])
    sra_runs = ncbi_metadata.get("sra_runs") or {}
    biosamples = ncbi_metadata.get("biosamples") or {}

    enriched_runs: List[Dict[str, Any]] = []
    assay_counts: Counter[str] = Counter()
    layout_counts: Counter[str] = Counter()
    all_region_hints: List[str] = list(project_hints)

    total_bytes = 0
    sra_fallback_runs: List[str] = []
    anomalous_paired_runs: List[str] = []
    silent_amplicon_runs: List[str] = []

    raw_meta_rows: List[Dict[str, Any]] = []
    raw_attr_keys: List[str] = []

    for run in ena_runs:
        run_acc = run.get("run_accession", "")
        sample_acc = run.get("sample_accession", "")
        sra_meta = sra_runs.get(run_acc, {})
        bs_meta = biosamples.get(sample_acc, {})

        assay_class, region_hints = classify_run(
            run, sra_meta=sra_meta, biosample_meta=bs_meta, project_hints=project_hints
        )
        assay_counts[assay_class] += 1
        strategy_u = (run.get("library_strategy") or sra_meta.get("library_strategy") or "").upper()
        selection_u = (run.get("library_selection") or sra_meta.get("library_selection") or "").upper()
        if assay_class == ASSAY_OTHER_AMPLICON and not region_hints and (strategy_u == "AMPLICON" or selection_u == "PCR"):
            silent_amplicon_runs.append(run_acc)
        layout = (run.get("library_layout") or "UNKNOWN").upper()
        layout_counts[layout] += 1

        for h in region_hints:
            if h not in all_region_hints:
                all_region_hints.append(h)

        run_bytes = int(run.get("total_fastq_bytes") or 0)
        total_bytes += run_bytes

        needs_fallback = bool(run.get("needs_sra_tools_fallback"))
        if needs_fallback:
            sra_fallback_runs.append(run_acc)

        if run.get("has_anomalous_fastq_count"):
            anomalous_paired_runs.append(run_acc)

        enriched = {
            **run,
            "assay_class": assay_class,
            "region_hints": region_hints,
            "biosample_attrs": {k: v for k, v in bs_meta.items() if not k.startswith("_")},
            "experiment_title": sra_meta.get("experiment_title") or run.get("experiment_title") or "",
        }
        enriched_runs.append(enriched)

        meta_row: Dict[str, Any] = {
            "run_accession": run_acc,
            "sample_accession": sample_acc,
            "experiment_accession": run.get("experiment_accession", ""),
            "assay_class": assay_class,
            "library_layout": layout,
            "scientific_name": run.get("scientific_name", ""),
        }
        for k, v in bs_meta.items():
            if k.startswith("_"):
                continue
            out_k = f"biosample_{k}" if k in _RESERVED_META_COLS else k
            if out_k in meta_row and k in _RESERVED_META_COLS:
                out_k = f"biosample_attr_{k}"
            meta_row[out_k] = v
            if out_k not in raw_attr_keys:
                raw_attr_keys.append(out_k)
        raw_meta_rows.append(meta_row)

    # Flags
    distinct_assays = [k for k, v in assay_counts.items() if v > 0]
    is_mixed_bioproject = len(distinct_assays) > 1
    has_paired = layout_counts.get("PAIRED", 0) > 0
    has_single = layout_counts.get("SINGLE", 0) > 0
    has_layout_mismatch = (has_paired and has_single) or bool(anomalous_paired_runs)
    needs_sra_tools_fallback = len(sra_fallback_runs) > 0
    estimated_gb = round(total_bytes / (1024 ** 3), 4)
    sisgen_review_required = _detect_brazil_origin(
        biosamples, bioproject_info, sra_runs, ena_runs=ena_runs
    )

    # Metadata completeness & constancy checks
    missing_metadata_cols: List[str] = []
    constant_metadata_cols: List[str] = []
    for col in raw_attr_keys:
        vals = [str(r.get(col, "")).strip() for r in raw_meta_rows]
        non_empty = [v for v in vals if v and v.lower() not in ("na", "nan", "null", "missing", "not applicable", "not collected")]
        if not non_empty:
            missing_metadata_cols.append(col)
        elif len(set(non_empty)) == 1 and len(raw_meta_rows) > 1:
            constant_metadata_cols.append(col)

    metadata_missing_or_constant = (
        len(raw_attr_keys) == 0 or bool(missing_metadata_cols) or bool(constant_metadata_cols)
    )

    # Warnings list
    warnings_list: List[str] = []
    if is_mixed_bioproject:
        warnings_list.append(
            f"Mixed BioProject detected ({dict(assay_counts)}). Use --assay 16S or --assay WGS to filter."
        )
    if has_paired and has_single:
        warnings_list.append(
            f"Mixed library layouts detected ({dict(layout_counts)}). Use --layout PAIRED or --layout SINGLE."
        )
    if anomalous_paired_runs:
        warnings_list.append(
            f"PAIRED runs with unexpected FASTQ file count (e.g. 3-file ENA entries): {', '.join(anomalous_paired_runs[:10])}"
        )
    if needs_sra_tools_fallback:
        warnings_list.append(
            f"{len(sra_fallback_runs)} run(s) lack direct ENA fastq_ftp URLs (needs_sra_tools_fallback=true)."
        )
    if silent_amplicon_runs:
        warnings_list.append(
            f"{len(silent_amplicon_runs)} AMPLICON/PCR run(s) lack marker/region metadata "
            f"(classified as OTHER_AMPLICON): {', '.join(silent_amplicon_runs[:10])}"
        )
    if len(raw_attr_keys) == 0:
        warnings_list.append("No BioSample attributes were retrieved from NCBI for these runs.")
    if missing_metadata_cols:
        warnings_list.append(f"Empty/missing metadata column(s): {', '.join(missing_metadata_cols)}")
    if constant_metadata_cols:
        warnings_list.append(f"Constant metadata column(s) across all runs: {', '.join(constant_metadata_cols)}")
    if sisgen_review_required:
        warnings_list.append(
            "Brazilian origin detected (Brazil/Brasil). SisGen registration/compliance review is required (Law 13.123/2015)."
        )

    # 1. Write fetch_plan.tsv
    plan_fields = [
        "run_accession",
        "sample_accession",
        "experiment_accession",
        "assay_class",
        "library_strategy",
        "library_source",
        "library_selection",
        "library_layout",
        "fastq_count",
        "estimated_mb",
        "needs_sra_tools_fallback",
        "has_anomalous_fastq_count",
        "region_hints",
        "fastq_urls",
        "fastq_md5s",
        "scientific_name",
    ]
    plan_rows = [
        {
            "run_accession": r["run_accession"],
            "sample_accession": r["sample_accession"],
            "experiment_accession": r["experiment_accession"],
            "assay_class": r["assay_class"],
            "library_strategy": r["library_strategy"],
            "library_source": r["library_source"],
            "library_selection": r["library_selection"],
            "library_layout": r["library_layout"],
            "fastq_count": r["fastq_count"],
            "estimated_mb": round(int(r.get("total_fastq_bytes") or 0) / (1024 ** 2), 3),
            "needs_sra_tools_fallback": r["needs_sra_tools_fallback"],
            "has_anomalous_fastq_count": r["has_anomalous_fastq_count"],
            "region_hints": ";".join(r["region_hints"]),
            "fastq_urls": ";".join(f["url"] for f in r["fastq_files"]),
            "fastq_md5s": ";".join(f["md5"] for f in r["fastq_files"]),
            "scientific_name": r.get("scientific_name", ""),
        }
        for r in enriched_runs
    ]
    _write_tsv(output_dir / "fetch_plan.tsv", plan_fields, plan_rows)

    # 2. Write metadata_raw.tsv (keeping ALL raw BioSample attributes)
    base_meta_cols = [
        "run_accession",
        "sample_accession",
        "experiment_accession",
        "assay_class",
        "library_layout",
        "scientific_name",
    ]
    raw_fields = base_meta_cols + [c for c in raw_attr_keys if c not in base_meta_cols]
    _write_tsv(output_dir / "metadata_raw.tsv", raw_fields, raw_meta_rows)

    # 3. Write metadata_clean.tsv (#SampleID first column, drop all-empty columns)
    clean_attr_cols = [c for c in raw_attr_keys if c not in missing_metadata_cols and c not in base_meta_cols]
    clean_fields = ["#SampleID", "sample_accession", "assay_class", "library_layout"] + clean_attr_cols
    clean_rows = []
    for row in raw_meta_rows:
        clean_row = {**row, "#SampleID": row["run_accession"]}
        clean_rows.append(clean_row)
    _write_tsv(output_dir / "metadata_clean.tsv", clean_fields, clean_rows)

    # 4. Write dataset_audit_report.json
    report: Dict[str, Any] = {
        "accession": accession,
        "bioproject_title": bioproject_info.get("title", ""),
        "total_runs": len(enriched_runs),
        "assay_counts": dict(assay_counts),
        "layout_counts": dict(layout_counts),
        "is_mixed_bioproject": is_mixed_bioproject,
        "has_layout_mismatch": has_layout_mismatch,
        "anomalous_paired_runs": anomalous_paired_runs,
        "silent_amplicon_runs": silent_amplicon_runs,
        "needs_sra_tools_fallback": needs_sra_tools_fallback,
        "sra_fallback_runs": sra_fallback_runs,
        "estimated_bytes": total_bytes,
        "estimated_gb": estimated_gb,
        "detected_regions": all_region_hints,
        "metadata_columns": raw_attr_keys,
        "missing_metadata_cols": missing_metadata_cols,
        "constant_metadata_cols": constant_metadata_cols,
        "metadata_missing_or_constant": metadata_missing_or_constant,
        "sisgen_review_required": sisgen_review_required,
        "warnings": warnings_list,
    }
    (output_dir / "dataset_audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # 5. Write dataset_audit_report.md
    md_lines = [
        f"# PGPTracker Dataset Audit Report: `{accession}`",
        "",
        f"- **BioProject title**: {report['bioproject_title'] or 'N/A'}",
        f"- **Total runs**: {report['total_runs']}",
        f"- **Assay breakdown**: `{report['assay_counts']}`",
        f"- **Layout breakdown**: `{report['layout_counts']}`",
        f"- **Estimated download size**: {report['estimated_gb']:.4f} GB",
        f"- **Detected region/marker hints**: {', '.join(all_region_hints) if all_region_hints else 'None detected'}",
        f"- **Mixed BioProject**: `{is_mixed_bioproject}`",
        f"- **Layout/file-count mismatch**: `{has_layout_mismatch}`",
        f"- **Needs sra-tools fallback**: `{needs_sra_tools_fallback}` ({len(sra_fallback_runs)} run(s))",
        f"- **SisGen review required (Brazil/Brasil)**: `{sisgen_review_required}`",
        "",
    ]
    if warnings_list:
        md_lines.append("## Warnings")
        for w in warnings_list:
            md_lines.append(f"- {w}")
        md_lines.append("")

    if sisgen_review_required:
        md_lines.extend(
            [
                "## SisGen Compliance Notice",
                "Samples appear to originate from Brazil (`Brazil`/`Brasil` detected in metadata). "
                "Verify SisGen registration requirements under Brazilian Law 13.123/2015 before downstream use or publication.",
                "",
            ]
        )

    md_lines.extend(
        [
            "## Generated Artifacts",
            "- `fetch_plan.tsv`",
            "- `metadata_raw.tsv`",
            "- `metadata_clean.tsv` (`#SampleID`)",
            "- `dataset_audit_report.json`",
            "- `dataset_audit_report.md`",
        ]
    )
    (output_dir / "dataset_audit_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"report": report, "enriched_runs": enriched_runs}
