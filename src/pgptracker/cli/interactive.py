"""
PGPTracker Interactive Mode.

Guided menu-driven interface covering all v1.6 CLI subcommands.
Constructs argparse.Namespace objects matching cli.py / subcommands.py
and dispatches them to the corresponding command handlers.
"""

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from pgptracker.cli.cli import gui_command, setup_command
from pgptracker.cli.subcommands import (
    analysis_command,
    classify_command,
    clr_command,
    db_build_command,
    db_verify_command,
    denoise_command,
    export_command,
    fetch_command,
    hsp_command,
    infer_command,
    merge_command,
    metagenome_command,
    place_seqs_command,
    plot_command,
    stratify_pgpt_command,
    unstratify_pgpt_command,
    validate_command,
)
from pgptracker.stage1_processing.pipeline_st1 import run_pipeline
from pgptracker.utils.env_manager import detect_available_cores, detect_available_memory

# --- Input Helper Functions ---


def _ask_yes_no(prompt: str, default: Optional[bool] = None) -> bool:
    """Prompt the user for a yes/no answer."""
    options = "(y/n)"
    if default is True:
        options = "(Y/n)"
    elif default is False:
        options = "(y/N)"

    while True:
        resp = input(f"  {prompt} {options}: ").lower().strip()
        if resp == "y":
            return True
        if resp == "n":
            return False
        if resp == "" and default is not None:
            return default
        print("  Please answer 'y' or 'n'.")


def _ask_path(prompt: str, must_exist: bool = True, optional: bool = False) -> Optional[str]:
    """Prompt for a file or directory path and validate existence when required."""
    while True:
        resp = input(f"  -> {prompt}: ").strip()
        if not resp:
            if optional:
                return None
            print("  Path cannot be empty.")
            continue

        path = Path(resp)
        if must_exist and not path.exists():
            print(f"  [ERROR] File not found: {path}")
            print("  Please check the path and try again.")
            continue
        return str(path)


def _ask_float(prompt: str, default: float) -> float:
    """Prompt for a float value, falling back to default on empty input."""
    while True:
        resp = input(f"  {prompt} (default: {default}): ").strip()
        if not resp:
            return default
        try:
            return float(resp)
        except ValueError:
            print("  Please enter a valid number (e.g., 1.7 or 30.0).")


def _ask_int(prompt: str, default: int, min_value: Optional[int] = None) -> int:
    """Prompt for an integer value, validating optional lower bound."""
    while True:
        resp = input(f"  {prompt} (default: {default}): ").strip()
        if not resp:
            return default
        try:
            val = int(resp)
            if min_value is not None and val < min_value:
                print(f"  Please enter an integer >= {min_value}.")
                continue
            return val
        except ValueError:
            print("  Please enter a valid integer (e.g., 8 or 1000).")


def _ask_optional_positive_int(prompt: str) -> Optional[int]:
    """Prompt for an optional positive integer (>= 1); empty returns None."""
    while True:
        resp = input(f"  {prompt} (optional, press Enter for none): ").strip()
        if not resp:
            return None
        try:
            val = int(resp)
        except ValueError:
            print("  Please enter a positive integer (>= 1) or press Enter to skip.")
            continue
        if val < 1:
            print("  Value must be >= 1 (or press Enter to skip).")
            continue
        return val


def _ask_choice(prompt: str, choices: List[str], default: str) -> str:
    """Prompt user to select from a numbered list of options."""
    print(f"  {prompt}")
    for i, choice in enumerate(choices, 1):
        marker = " (default)" if choice == default else ""
        print(f"    [{i}] {choice}{marker}")

    while True:
        resp = input(f"  -> Select [1-{len(choices)}] or press Enter for default: ").strip()
        if not resp:
            return default
        try:
            idx = int(resp) - 1
            if 0 <= idx < len(choices):
                return choices[idx]
            print(f"  Please enter a number between 1 and {len(choices)}.")
        except ValueError:
            print("  Please enter a valid number.")


def _ask_multi_choice(prompt: str, choices: List[str], default: List[str]) -> List[str]:
    """Prompt for one or more comma-separated values from choices."""
    default_str = ",".join(default)
    print(f"  {prompt} (comma-separated from: {', '.join(choices)})")
    while True:
        resp = input(f"  -> Selection (default: {default_str}): ").strip()
        if not resp:
            return list(default)
        items = [x.strip() for x in resp.split(",") if x.strip()]
        invalid = [x for x in items if x not in choices]
        if not items or invalid:
            print(f"  Invalid selection: {invalid or 'empty'}. Allowed: {', '.join(choices)}.")
            continue
        return items


def _ask_string(prompt: str, default: Optional[str] = None) -> str:
    default_text = f" (default: {default})" if default else ""
    while True:
        resp = input(f"  -> {prompt}{default_text}: ").strip()
        if not resp:
            if default is not None:
                return default
            print("  Input cannot be empty.")
            continue
        return resp


def _ask_optional_string(prompt: str) -> Optional[str]:
    resp = input(f"  -> {prompt} (optional, press Enter to skip): ").strip()
    return resp or None


def _display_and_ask_resources(default_threads: Optional[int] = None) -> int:
    detected_cores = detect_available_cores()
    detected_mem = detect_available_memory()
    print(f"  Detected {detected_cores} CPU cores.")
    print(f"  Detected {detected_mem} GB RAM.")
    if default_threads is None:
        default_threads = detected_cores
    return _ask_int("Threads to use", default=default_threads, min_value=1)


# --- Stage 1 Prompts (Processing) ---


def _prompt_process() -> argparse.Namespace:
    """Collect arguments for the full Stage 1 pipeline."""
    print("\n=== PROCESS: Full Stage 1 Pipeline (ASVs -> PGPTs) ===\n")
    args = argparse.Namespace()
    args.profile = None

    print("[1/4] Input Files")
    print("-" * 50)
    if _ask_yes_no("Do you have .qza files?", default=False):
        args.rep_seqs = _ask_path("rep_seqs.qza path")
        args.feature_table = _ask_path("feature_table.qza path")
    else:
        args.rep_seqs = _ask_path("rep_seqs.fna path")
        args.feature_table = _ask_path("feature_table.biom path")

    args.classifier_preset = _ask_choice(
        "Greengenes2 2024.09 classifier preset:",
        choices=["v4", "full-length", "v3-v4", "v1-v3"],
        default="v4",
    )
    args.classifier_qza = _ask_path(
        "Custom classifier.qza path (optional, overrides preset; press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    args.classifier_backend = _ask_choice(
        "Taxonomy classifier backend (--classifier-backend):",
        choices=["native", "qiime2"],
        default="native",
    )

    print("\n[2/4] Parameters")
    print("-" * 50)
    args.output = _ask_path(
        "Output directory path (press Enter for default: results/run_YYYY-MM-DD)",
        must_exist=False,
        optional=True,
    )
    args.inference_backend = _ask_choice(
        "Functional inference backend:",
        choices=["phylo16s_epang_pic", "legacy_picrust2"],
        default="phylo16s_epang_pic",
    )
    args.db_dir = _ask_path(
        "External reference DB directory (--db-dir; press Enter to use $PGPTRACKER_DB_DIR)",
        must_exist=False,
        optional=True,
    )
    domain_choice = _ask_choice(
        "Domain mode (--domain-mode):",
        choices=["auto", "dual_bac_arc", "single_bacteria"],
        default="auto",
    )
    args.domain_mode = None if domain_choice == "auto" else domain_choice
    args.min_align = _ask_float("Minimum HMM aligned fraction (--min-align)", default=0.8)
    args.max_nsti = _ask_float("Max NSTI threshold (--max-nsti)", default=1.7)
    args.epa_chunk_size = _ask_int("Placement chunk size (--epa-chunk-size)", default=2000, min_value=1)
    args.hsp_chunk_size = _ask_int("Native PIC trait chunk size (--hsp-chunk-size)", default=256, min_value=1)
    if args.inference_backend == "legacy_picrust2":
        args.chunk_size = _ask_int("Legacy PICRUSt2 gene family chunk size (--chunk-size)", default=1000, min_value=1)
    else:
        args.chunk_size = 1000
    args.seed = _ask_int("Deterministic seed (--seed)", default=100)
    args.keep_organelles = _ask_yes_no(
        "Retain organellar/non-prokaryotic ASVs (--keep-organelles)?",
        default=False,
    )
    args.stratified = _ask_yes_no("Run stratified analysis (--stratified)?", default=False)
    args.tax_level = "Genus"
    args.pgpt_level = "Lv3"
    args.keep_unclassified = False
    if args.stratified:
        args.tax_level = _ask_choice(
            "Taxonomic level for stratification (--tax-level):",
            choices=["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"],
            default="Genus",
        )
        args.pgpt_level = _ask_choice(
            "PGPT hierarchical level (--pgpt-level):",
            choices=["Lv1", "Lv2", "Lv3", "Lv4", "Lv5"],
            default="Lv3",
        )
        args.keep_unclassified = _ask_yes_no(
            "Retain unclassified ASVs as 'Unclassified_<tax_level>' (--keep-unclassified)?",
            default=False,
        )

    print("\n[3/4] Computational Resources")
    print("-" * 50)
    args.threads = _display_and_ask_resources()
    args.ram_budget_gb = None
    args.tmp_dir = _ask_path(
        "Disk-backed temporary directory (--tmp-dir, optional; press Enter to skip)",
        must_exist=False,
        optional=True,
    )
    args.strict_tmp_disk = _ask_yes_no(
        "Fail if tmp dir is RAM-backed tmpfs/ramfs (--strict-tmp-disk)?",
        default=False,
    )
    args.conda_env = _ask_optional_string("Optional conda env fallback (--conda-env)")

    print("\n[4/4] Confirmation")
    print("-" * 50)
    if not _ask_yes_no("Start pipeline with these settings?", default=True):
        print("Pipeline cancelled by user.")
        sys.exit(1)

    args.interactive = False
    return args


def _prompt_export() -> argparse.Namespace:
    print("\n=== EXPORT: Convert .qza to .fna/.biom ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.rep_seqs = _ask_path("Path to representative sequences (.qza or .fna)")
    args.feature_table = _ask_path("Path to feature table (.qza or .biom)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    return args


def _prompt_denoise() -> argparse.Namespace:
    """Prompt for 'denoise' command (QIIME 2 DADA2/Deblur with optional Cutadapt)."""
    print("\n=== DENOISE: FASTQ Denoising (QIIME 2 DADA2 / Deblur) ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.denoiser = _ask_choice("Denoising engine:", choices=["dada2", "deblur"], default="dada2")
    input_mode = _ask_choice("Input source:", choices=["manifest", "input_dir"], default="manifest")
    if input_mode == "manifest":
        args.manifest = _ask_path("Path to QIIME 2 manifest TSV")
        args.input_dir = None
    else:
        args.manifest = None
        args.input_dir = _ask_path("Path to FASTQ directory")

    args.layout = _ask_choice("Read layout:", choices=["paired", "single"], default="paired")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.threads = _display_and_ask_resources()

    if _ask_yes_no("Trim primers with q2-cutadapt?", default=False):
        args.primer_f = _ask_optional_string("Forward primer (--primer-f)")
        args.primer_r = _ask_optional_string("Reverse primer (--primer-r)") if args.layout == "paired" else None
        args.adapter_f = _ask_optional_string("Forward 3' adapter (--adapter-f)")
        args.adapter_r = _ask_optional_string("Reverse 3' adapter (--adapter-r)") if args.layout == "paired" else None
        args.discard_untrimmed = _ask_yes_no("Discard untrimmed reads?", default=False)
    else:
        args.primer_f = None
        args.primer_r = None
        args.adapter_f = None
        args.adapter_r = None
        args.discard_untrimmed = False

    args.trim_left_f = 0
    args.trim_left_r = 0
    args.max_ee_f = 2.0
    args.max_ee_r = 2.0
    args.n_reads_learn = 1000000
    args.min_reads = 10
    args.min_size = 2

    if args.denoiser == "dada2":
        args.trunc_len_f = _ask_int("Forward truncation length (--trunc-len-f, >= 0)", default=240, min_value=0)
        args.trunc_len_r = (
            _ask_int("Reverse truncation length (--trunc-len-r, >= 0)", default=200, min_value=0)
            if args.layout == "paired"
            else None
        )
        args.trim_length = None
    else:
        args.trunc_len_f = None
        args.trunc_len_r = None
        args.trim_length = _ask_int("Fixed positive Deblur trim length (--trim-length)", default=150, min_value=1)

    args.tmp_dir = _ask_path("Temporary directory (optional, press Enter to skip)", must_exist=False, optional=True)
    args.conda_env = _ask_optional_string("Optional conda environment fallback (--conda-env)")
    return args


def _prompt_infer() -> argparse.Namespace:
    """Prompt for 'infer' command (phylo16s_epang_pic backend)."""
    print("\n=== INFER: Functional Inference (hmmalign + epa-ng + gappa + PIC) ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.rep_seqs = _ask_path("Representative sequences FASTA (.fna/.fasta)")
    args.feature_table = _ask_path(
        "Optional feature table (.biom/.tsv) for provenance hashing (press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.threads = _display_and_ask_resources()
    args.inference_backend = "phylo16s_epang_pic"
    args.db_dir = _ask_path(
        "External reference DB directory (--db-dir; press Enter to use $PGPTRACKER_DB_DIR)",
        must_exist=False,
        optional=True,
    )
    domain_choice = _ask_choice(
        "Domain mode (--domain-mode):",
        choices=["auto", "dual_bac_arc", "single_bacteria"],
        default="auto",
    )
    args.domain_mode = None if domain_choice == "auto" else domain_choice
    args.ram_budget_gb = None
    args.tmp_dir = _ask_path("Disk-backed temporary directory (--tmp-dir, optional)", must_exist=False, optional=True)
    args.strict_tmp_disk = _ask_yes_no("Fail if tmp dir is RAM-backed (--strict-tmp-disk)?", default=False)
    args.min_align = _ask_float("Minimum HMM aligned fraction (--min-align)", default=0.8)
    args.max_nsti = _ask_float("Max NSTI threshold (--max-nsti)", default=1.7)
    args.epa_chunk_size = _ask_int("EPA placement chunk size (--epa-chunk-size)", default=2000, min_value=1)
    args.hsp_chunk_size = _ask_int("Native PIC trait chunk size (--hsp-chunk-size)", default=256, min_value=1)
    args.seed = _ask_int("Deterministic seed (--seed)", default=100)
    args.conda_env = _ask_optional_string("Optional conda environment fallback (--conda-env)")
    return args


def _prompt_place_seqs() -> argparse.Namespace:
    print("\n=== PLACE_SEQS (Legacy): Build Phylogenetic Tree ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.sequences_fna = _ask_path("Path to representative sequences (.fna file)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.threads = _display_and_ask_resources()
    return args


def _prompt_hsp() -> argparse.Namespace:
    print("\n=== HSP (Legacy): Predict Gene Content ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.tree = _ask_path("Path to phylogenetic tree (e.g., placed_seqs.tre)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.threads = _display_and_ask_resources()
    args.chunk_size = _ask_int("Gene families per chunk (--chunk-size)", default=1000, min_value=1)
    return args


def _prompt_metagenome() -> argparse.Namespace:
    print("\n=== METAGENOME: Normalize Abundances ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.table_biom = _ask_path("Path to exported feature table (.biom file)")
    args.marker_gz = _ask_path("Path to marker predictions (marker_nsti_predicted.tsv.gz)")
    args.ko_gz = _ask_path("Path to KO predictions (KO_predicted.tsv.gz)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.max_nsti = _ask_float("Maximum NSTI threshold (--max-nsti)", default=1.7)
    args.taxonomy_tsv = _ask_path(
        "Optional taxonomy TSV for organellar filtering (press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    args.keep_organelles = _ask_yes_no(
        "Retain organellar/non-prokaryotic ASVs (--keep-organelles)?",
        default=False,
    )
    args.tmp_dir = _ask_path("Temporary directory (--tmp-dir, optional)", must_exist=False, optional=True)
    args.conda_env = _ask_optional_string("Optional conda environment fallback (--conda-env)")
    return args


def _prompt_classify() -> argparse.Namespace:
    print("\n=== CLASSIFY: Taxonomy Classification ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.rep_seqs = _ask_path("Path to representative sequences (.qza or .fna)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.threads = _display_and_ask_resources()
    args.classifier_preset = _ask_choice(
        "Greengenes2 2024.09 classifier preset (--classifier-preset):",
        choices=["v4", "full-length", "v3-v4", "v1-v3"],
        default="v4",
    )
    args.classifier_qza = _ask_path(
        "Custom classifier.qza path (optional, overrides preset; press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    args.classifier_backend = _ask_choice(
        "Taxonomy classifier backend (--classifier-backend):",
        choices=["native", "qiime2"],
        default="native",
    )
    args.confidence = 0.7
    args.read_orientation = "auto"
    args.tmp_dir = None
    return args


def _prompt_merge() -> argparse.Namespace:
    print("\n=== MERGE: Merge Taxonomy into Table ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.seqtab_norm_gz = _ask_path("Path to normalized table (seqtab_norm.tsv.gz)")
    args.taxonomy_tsv = _ask_path("Path to classified taxonomy (taxonomy.tsv)")
    args.keep_organelles = _ask_yes_no(
        "Retain organellar/non-prokaryotic ASVs (--keep-organelles)?",
        default=False,
    )
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    return args


def _prompt_unstratify_pgpt() -> argparse.Namespace:
    print("\n=== UNSTRATIFY_PGPT: Generate Unstratified PGPT Table ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.ko_predictions = _ask_path("Path to unstratified KO predictions (pred_metagenome_unstrat.tsv.gz)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.pgpt_level = _ask_choice(
        "PGPT hierarchical level (--pgpt-level):",
        choices=["Lv1", "Lv2", "Lv3", "Lv4", "Lv5"],
        default="Lv3",
    )
    return args


def _prompt_stratify() -> argparse.Namespace:
    print("\n=== STRATIFY: Stratified Analysis (Taxon x PGPT x Sample) ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.merged_table = _ask_path("Path to merged taxonomy table")
    args.ko_predictions = _ask_path("Path to KO predictions table")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.tax_level = _ask_choice(
        "Taxonomic level for stratification (--tax-level):",
        choices=["Kingdom", "Phylum", "Class", "Order", "Family", "Genus", "Species"],
        default="Genus",
    )
    args.pgpt_level = _ask_choice(
        "PGPT hierarchical level (--pgpt-level):",
        choices=["Lv1", "Lv2", "Lv3", "Lv4", "Lv5"],
        default="Lv3",
    )
    args.keep_unclassified = _ask_yes_no(
        "Keep unclassified taxa as 'Unclassified_<tax_level>' (--keep-unclassified)?",
        default=False,
    )
    return args


# --- Stage 2 Prompts (Analysis) ---


def _prompt_clr() -> argparse.Namespace:
    print("\n=== CLR: Manual CLR Normalization ===\n")
    args = argparse.Namespace()
    args.profile = None

    args.input = _ask_path("Path to input feature table (TSV)")
    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.base_name = _ask_string("Base name for output files", default=Path(args.input).stem)

    args.input_format = _ask_choice(
        "Format of input table (--format):",
        choices=["wide", "long"],
        default="wide",
    )

    if args.input_format == "wide":
        args.wide_orientation = _ask_choice(
            "Table Orientation (--orientation):",
            choices=["D_N", "N_D"],
            default="D_N",
        )
        args.wide_id_col = _ask_string("Feature/ID column name (--id-col)", default="Lv3")
        args.long_sample_col = "Sample"
        args.long_value_col = "Total_PGPT_Abundance"
    else:
        args.wide_orientation = "D_N"
        args.wide_id_col = "Lv3"
        args.long_sample_col = _ask_string("Sample column name (--sample-col)", default="Sample")
        args.long_value_col = _ask_string("Value/abundance column name (--value-col)", default="Total_PGPT_Abundance")

    args.clr_method = _ask_choice(
        "CLR zero-handling method (--clr-method):",
        choices=["multiplicative", "rclr"],
        default="multiplicative",
    )
    return args


def _prompt_analysis() -> argparse.Namespace:
    """Prompt for 'analysis' command (Stage 2 Pipeline)."""
    print("\n=== ANALYSIS: Stage 2 (Statistics & Machine Learning) ===\n")
    args = argparse.Namespace()
    args.profile = None

    print("[1/4] Input Data")
    print("-" * 50)
    args.input_table = _ask_path("Path to Feature Table (e.g., unstratified_pgpt.tsv or stratified.tsv)")
    args.metadata = _ask_path("Path to Metadata file (TSV)")
    args.output_dir = (
        _ask_path("Output directory (press Enter for default: results_stage2)", must_exist=False, optional=True)
        or "results_stage2"
    )
    args.metadata_id_col = _ask_string("Metadata Sample ID column (--metadata-id-col)", default="#SampleID")

    print("\n[2/4] Table Configuration")
    print("-" * 50)
    args.input_format = _ask_choice(
        "Input Table Format (--input-format):",
        choices=["wide", "long", "unstratified", "stratified"],
        default="wide",
    )
    if args.input_format in ("wide", "unstratified"):
        args.orientation = _ask_choice(
            "Orientation (D_N = Features as Rows, N_D = Samples as Rows):",
            choices=["D_N", "N_D"],
            default="D_N",
        )
        args.feature_col_name = _ask_string(
            "Name of Feature ID column (e.g. 'Lv3', 'FeatureID')",
            default="Lv3",
        )
    else:
        args.orientation = "D_N"
        args.feature_col_name = "Lv3"

    args.clr_method = _ask_choice(
        "CLR zero-handling method (--clr-method):",
        choices=["multiplicative", "rclr"],
        default="multiplicative",
    )

    print("\n[3/4] Experimental Design")
    print("-" * 50)
    args.group_col = _ask_string(
        "Metadata column for GROUPING (--group-col, e.g., 'Treatment', 'Site')"
    )
    args.min_group_size = _ask_int(
        "Minimum samples per group (--min-group-size)",
        default=1,
        min_value=1,
    )

    print("\n[4/4] Statistics, ML & Exports")
    print("-" * 50)
    args.run_stats = _ask_yes_no("Run statistical tests (PERMANOVA/KW/MW)?", default=True)
    if _ask_yes_no("Run Machine Learning (RF/Lasso/Boruta)?", default=True):
        args.run_ml = True
        args.ml_type = _ask_choice(
            "ML Task Type (--ml-type):",
            choices=["classification", "regression"],
            default="classification",
        )
        args.target_col = _ask_string(
            f"Metadata column to PREDICT (--target-col) [Default: {args.group_col}]",
            default=args.group_col,
        )
    else:
        args.run_ml = False
        args.ml_type = "classification"
        args.target_col = None

    args.generate_report = _ask_yes_no("Generate Stage 2 offline HTML report?", default=True)
    args.run_plots = _ask_yes_no("Render Stage 2 legacy plots?", default=True)
    args.export_mqc = _ask_yes_no("Export MultiQC tables (--export-mqc)?", default=False)
    args.export_r = _ask_yes_no("Export R/phyloseq bundle (--export-r)?", default=False)

    args.ml_screen = "unsupervised"
    args.ml_min_prevalence = 0.1
    args.ml_min_variance = 0.0
    args.ml_max_features = 2000
    args.lasso_max_features = None
    args.boruta_max_depth = 5
    args.boruta_max_iter = 100
    args.n_jobs = -1
    args.seed = 42
    args.tsne_perplexity = 30.0
    args.verbose = False
    args.plot_formats = ["png", "pdf"]
    return args


# --- Stage 3 Prompts (Visualization) ---


def _prompt_plot() -> argparse.Namespace:
    """Prompt for 'plot' command (Stage 3 publication figures)."""
    print("\n=== PLOT: Stage 3 Publication Figures ===\n")
    args = argparse.Namespace()
    args.profile = None

    args.stage2_dir = _ask_path("Path to Stage 2 output directory (--stage2-dir)")
    args.group_col = _ask_string("Metadata grouping column (--group-col)")
    args.out_dir = (
        _ask_path("Output directory (--out-dir, default: results_stage3_plots)", must_exist=False, optional=True)
        or "results_stage3_plots"
    )
    args.metadata = _ask_path(
        "Optional sample metadata TSV (--metadata; press Enter to use exports/r_phyloseq/sample_data.tsv)",
        must_exist=True,
        optional=True,
    )
    args.stratified_dir = _ask_path(
        "Optional stratified Stage 2 directory (--stratified-dir; press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    args.stage1_dir = _ask_path(
        "Optional Stage 1 directory for NSTI track (--stage1-dir; press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    num_raw = _ask_optional_string("Numeric metadata columns for gradients, comma-separated (--numeric-cols)")
    args.numeric_cols = [c.strip() for c in num_raw.split(",") if c.strip()] if num_raw else None

    args.journal = _ask_choice(
        "Journal column-width preset (--journal):",
        choices=["elsevier_double", "nature_double", "nature_single"],
        default="elsevier_double",
    )
    args.formats = _ask_multi_choice(
        "Output figure formats (--formats):",
        choices=["pdf", "svg", "png"],
        default=["pdf", "svg", "png"],
    )
    args.check_cvd = _ask_yes_no("Generate CVD + grayscale QA sheets (--check-cvd)?", default=False)
    args.all = _ask_yes_no("Enable all optional and advanced charts 01c-14b (--all)?", default=True)

    if args.all:
        args.include_chord = False
        args.include_all_circular = False
        args.include_multitrack = False
        args.include_synergy = False
        args.include_taxonomic_tree = False
        args.include_sample_tree = False
        args.include_redundancy = False
        args.include_gradients = False
    else:
        args.include_chord = _ask_yes_no("Include chord diagram 01d (--include-chord)?", default=False)
        args.include_all_circular = _ask_yes_no("Include full circular 01c (--include-all-circular)?", default=False)
        args.include_multitrack = _ask_yes_no("Include multi-track heatmap 09 (--include-multitrack)?", default=False)
        args.include_synergy = _ask_yes_no("Include synergy network 10 (--include-synergy)?", default=False)
        args.include_taxonomic_tree = _ask_yes_no("Include taxonomic tree 11 (--include-taxonomic-tree)?", default=False)
        args.include_sample_tree = _ask_yes_no("Include sample tree 12 (--include-sample-tree)?", default=False)
        args.include_redundancy = _ask_yes_no("Include redundancy plot 13 (--include-redundancy)?", default=False)
        args.include_gradients = _ask_yes_no("Include gradient plots 14a/14b (--include-gradients)?", default=False)
    return args


# --- Utilities, DB, Setup & GUI ---


def _prompt_validate() -> argparse.Namespace:
    """Prompt for 'validate' command (QC & Input Validation)."""
    print("\n=== VALIDATE: Input Files & Metadata QC ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.input_table = _ask_path("Path to Feature Table TSV (optional, press Enter to skip)", must_exist=False, optional=True)
    args.metadata = _ask_path("Path to Metadata TSV (optional, press Enter to skip)", must_exist=False, optional=True)
    args.marker_nsti = _ask_path("Path to marker_nsti_predicted.tsv(.gz) (optional, press Enter to skip)", must_exist=False, optional=True)
    args.rep_seqs = None
    args.feature_table = None
    args.input_format = _ask_choice("Input Table Format:", choices=["wide", "long"], default="wide")
    args.orientation = "D_N"
    args.feature_col_name = None
    if args.input_format == "wide":
        args.orientation = _ask_choice("Table Orientation:", choices=["D_N", "N_D"], default="D_N")
    args.metadata_id_col = _ask_string("Metadata Sample ID column", default="#SampleID")
    args.group_col = _ask_optional_string("Grouping column to check (--group-col)")
    args.target_col = None
    args.sample_col = "Sample"
    args.value_col = "Total_PGPT_Abundance"
    args.max_nsti = 1.7
    args.md5 = _ask_path("Path to MD5 checksum file (optional, press Enter to skip)", must_exist=False, optional=True)
    args.strict = _ask_yes_no("Enable strict mode (fail on objective errors)?", default=False)
    return args


def _prompt_fetch() -> argparse.Namespace:
    """Prompt for 'fetch' command (Public BioProject / Local FASTQ Fetch & Audit)."""
    print("\n=== FETCH: Public BioProject / Local FASTQ Fetch & Audit ===\n")
    args = argparse.Namespace()
    args.profile = None
    mode = _ask_choice(
        "Data source:",
        choices=["bioproject", "local_dir"],
        default="bioproject",
    )
    if mode == "bioproject":
        args.bioproject = _ask_string("BioProject/Study accession (e.g., PRJNA123456)")
        args.local_dir = None
        args.download = _ask_yes_no("Download FASTQ files now? (No = safe dry-run audit)", default=False)
        args.dry_run = not args.download
        args.assay = _ask_choice("Assay filter:", choices=["all", "16S", "WGS"], default="all")
        args.layout = _ask_choice("Layout filter:", choices=["all", "PAIRED", "SINGLE"], default="all")
        args.max_samples = _ask_optional_positive_int("Max samples to include (--max-samples)")
        args.include_regex = _ask_optional_string("Include regex (--include-regex)")
        args.exclude_regex = _ask_optional_string("Exclude regex (--exclude-regex)")
        args.skip_md5 = False
        args.no_cache = _ask_yes_no("Bypass local .fetch_cache?", default=False)
        args.api_key = None
    else:
        args.bioproject = None
        args.local_dir = _ask_path("Path to local FASTQ directory", must_exist=True, optional=False)
        args.download = False
        args.dry_run = True
        args.assay = "all"
        args.layout = "all"
        args.max_samples = None
        args.include_regex = None
        args.exclude_regex = None
        args.skip_md5 = False
        args.no_cache = False
        args.api_key = None

    args.output = _ask_path("Output directory (press Enter for default)", must_exist=False, optional=True)
    args.workers = 4
    return args


def _prompt_db_build() -> argparse.Namespace:
    """Prompt for 'db build' command."""
    print("\n=== DB BUILD: Stage External Reference Database ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.db_action = "build"
    args.out_dir = _ask_path("Destination directory (--out-dir)", must_exist=False)
    source = _ask_choice(
        "Asset source:",
        choices=["from_dir", "download_manifest"],
        default="from_dir",
    )
    if source == "from_dir":
        args.from_dir = _ask_path("Local reference directory (--from-dir)", must_exist=True)
        args.download_manifest = False
    else:
        args.from_dir = None
        args.download_manifest = True
    domains_raw = _ask_optional_string("Domains (bacteria, archaea; comma-separated, Enter for auto)")
    args.domains = [d.strip() for d in domains_raw.split(",") if d.strip()] if domains_raw else None
    args.database_id = _ask_optional_string("Optional database_id (--database-id)")
    args.database_version = _ask_string("Database version (--database-version)", default="2024-12-04")
    args.force = _ask_yes_no("Overwrite existing db_manifest.json (--force)?", default=False)
    return args


def _prompt_db_verify() -> argparse.Namespace:
    """Prompt for 'db verify' command."""
    print("\n=== DB VERIFY: Verify External Database Integrity ===\n")
    args = argparse.Namespace()
    args.profile = None
    args.db_action = "verify"
    args.db_dir = _ask_path("External database directory containing db_manifest.json (--db-dir)")
    return args


def _prompt_setup() -> argparse.Namespace:
    """Prompt for 'setup' command."""
    print("\n=== SETUP: Create/Update Conda Environments ===\n")
    args = argparse.Namespace()
    args.force = _ask_yes_no("Force update existing environments (--force)?", default=False)
    args.legacy_picrust2 = _ask_yes_no("Also install legacy picrust2 environment (--legacy-picrust2)?", default=False)
    return args


def _prompt_gui() -> argparse.Namespace:
    """Prompt for 'gui' command."""
    print("\n=== GUI: Launch Streamlit Stage 2 Data Explorer ===\n")
    args = argparse.Namespace()
    args.port = _ask_int("Streamlit server port (--port)", default=8501, min_value=1)
    args.results_dir = _ask_path(
        "Optional Stage 2 directory or stage2_final.tar.gz archive to auto-load (--results-dir; press Enter to skip)",
        must_exist=True,
        optional=True,
    )
    return args


# --- Menu Registry ---

SUBCOMMANDS: Dict[str, Tuple[str, str, Callable[[], argparse.Namespace], Callable[[argparse.Namespace], int]]] = {
    # Stage 1: Processing
    "1": ("process", "Run Stage 1 Pipeline (ASVs -> PGPTs)", _prompt_process, run_pipeline),
    "2": ("denoise", "Denoise FASTQs with QIIME 2 (DADA2/Deblur)", _prompt_denoise, denoise_command),
    "3": ("export", "Export .qza to .fna/.biom", _prompt_export, export_command),
    "4": ("infer", "Run functional inference (hmmalign/epa-ng/gappa/PIC)", _prompt_infer, infer_command),
    "5": ("metagenome", "Normalize abundances (NSTI & organelle filter)", _prompt_metagenome, metagenome_command),
    "6": ("classify", "Classify taxonomy (Greengenes2)", _prompt_classify, classify_command),
    "7": ("merge", "Merge taxonomy into normalized table", _prompt_merge, merge_command),
    "8": ("unstratify_pgpt", "Generate unstratified PGPT table", _prompt_unstratify_pgpt, unstratify_pgpt_command),
    "9": ("stratify", "Generate stratified PGPT table", _prompt_stratify, stratify_pgpt_command),
    # Stage 2: Analysis
    "10": ("analysis", "Run Stage 2 Pipeline (Stats & ML)", _prompt_analysis, analysis_command),
    "11": ("clr", "Manual CLR normalization", _prompt_clr, clr_command),
    # Stage 3: Visualization
    "12": ("plot", "Generate Stage 3 publication figures", _prompt_plot, plot_command),
    # Utilities, Reference DB & UI
    "13": ("validate", "Validate input files & metadata (QC)", _prompt_validate, validate_command),
    "14": ("fetch", "Fetch/audit BioProject or scan local FASTQs", _prompt_fetch, fetch_command),
    "15": ("db build", "Build external reference database manifest", _prompt_db_build, db_build_command),
    "16": ("db verify", "Verify external database SHA-256 integrity", _prompt_db_verify, db_verify_command),
    "17": ("setup", "Setup/update conda environments", _prompt_setup, setup_command),
    "18": ("gui", "Launch Streamlit Data Explorer GUI", _prompt_gui, gui_command),
    # Legacy PICRUSt2 steps
    "19": ("place_seqs", "[Legacy] Build phylogenetic tree (place_seqs)", _prompt_place_seqs, place_seqs_command),
    "20": ("hsp", "[Legacy] Predict gene content (hsp)", _prompt_hsp, hsp_command),
}


def run_interactive_mode() -> int:
    print("\n" + "=" * 60)
    print("  PGPTracker Interactive Mode (v1.6)")
    print("=" * 60)

    try:
        print("\nAvailable Commands:")
        print("-" * 60)
        print(" [Stage 1: Processing]")
        for key in ["1", "2", "3", "4", "5", "6", "7", "8", "9"]:
            _, description, _, _ = SUBCOMMANDS[key]
            print(f"  [{key:>2}] {description}")

        print("\n [Stage 2: Analysis]")
        for key in ["10", "11"]:
            _, description, _, _ = SUBCOMMANDS[key]
            print(f"  [{key:>2}] {description}")

        print("\n [Stage 3: Visualization]")
        for key in ["12"]:
            _, description, _, _ = SUBCOMMANDS[key]
            print(f"  [{key:>2}] {description}")

        print("\n [Utilities, Database & GUI]")
        for key in ["13", "14", "15", "16", "17", "18"]:
            _, description, _, _ = SUBCOMMANDS[key]
            print(f"  [{key:>2}] {description}")

        print("\n [Legacy]")
        for key in ["19", "20"]:
            _, description, _, _ = SUBCOMMANDS[key]
            print(f"  [{key:>2}] {description}")

        print("-" * 60)
        print("  [ q] Quit")
        print("-" * 60)

        while True:
            choice = input("\nSelect a command [1-20, q]: ").strip().lower()
            if choice == "q":
                print("Exiting PGPTracker Interactive Mode.")
                return 0
            if choice in SUBCOMMANDS:
                cmd_name, _, prompt_func, handler_func = SUBCOMMANDS[choice]
                break
            print("  Invalid choice. Please select a number 1-20 or 'q' to quit.")

        prompt_live = globals().get(prompt_func.__name__, prompt_func)
        handler_live = globals().get(handler_func.__name__, handler_func)
        args = prompt_live()
        print(f"\nStarting {cmd_name}...")
        return handler_live(args)

    except KeyboardInterrupt:
        print("\n\nCancelled by user (Ctrl+C).")
        return 1
    except Exception as e:
        print(f"\n[UNHANDLED ERROR] {e}", file=sys.stderr)
        return 1