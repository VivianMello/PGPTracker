"""
Subcommand definitions for PGPTracker CLI.

Handles individual pipeline steps and Stage 2 analysis.
"""
import argparse
import sys
from pathlib import Path

# Local imports
from pgptracker.utils.validator import validate_output_file as _validate_output
from pgptracker.utils.env_manager import get_output_dir, get_threads

# Optional patch target kept at None so lazy imports stay lean in [viz] envs.
generate_stratified_analysis = None

# --- Handlers ---

def export_command(args: argparse.Namespace) -> int:
    from pgptracker.wrappers.qiime.export_module import export_qza_files
    try:
        output_dir = get_output_dir(args.output)
        if not args.rep_seqs or not args.feature_table:
            print("ERROR: --rep-seqs and --feature-table required.", file=sys.stderr)
            return 1
        
        inputs = {
            'sequences': Path(args.rep_seqs),
            'table': Path(args.feature_table),
            'seq_format': 'qza' if args.rep_seqs.lower().endswith('.qza') else 'fasta',
            'table_format': 'qza' if args.feature_table.lower().endswith('.qza') else 'biom',
            'output': output_dir
        }
        export_qza_files(inputs, output_dir)
        return 0
    except Exception as e:
        print(f"\n[ERROR] Export failed: {e}", file=sys.stderr)
        return 1


def denoise_command(args: argparse.Namespace) -> int:
    """Import FASTQs and denoise with QIIME 2 (DADA2 or Deblur, optional Cutadapt)."""
    from pgptracker.wrappers.qiime.denoise import denoise_reads
    try:
        output_dir = get_output_dir(getattr(args, "output", None))
        threads = get_threads(getattr(args, "threads", None))
        manifest_arg = getattr(args, "manifest", None)
        input_dir_arg = getattr(args, "input_dir", None)
        tmp_dir_arg = getattr(args, "tmp_dir", None)

        res = denoise_reads(
            denoiser=args.denoiser,
            output_dir=output_dir,
            manifest=Path(manifest_arg) if manifest_arg else None,
            input_dir=Path(input_dir_arg) if input_dir_arg else None,
            layout=getattr(args, "layout", None),
            primer_f=getattr(args, "primer_f", None),
            primer_r=getattr(args, "primer_r", None),
            adapter_f=getattr(args, "adapter_f", None),
            adapter_r=getattr(args, "adapter_r", None),
            discard_untrimmed=bool(getattr(args, "discard_untrimmed", False)),
            trunc_len_f=getattr(args, "trunc_len_f", None),
            trunc_len_r=getattr(args, "trunc_len_r", None),
            trim_left_f=int(getattr(args, "trim_left_f", 0)),
            trim_left_r=int(getattr(args, "trim_left_r", 0)),
            max_ee_f=float(getattr(args, "max_ee_f", 2.0)),
            max_ee_r=float(getattr(args, "max_ee_r", 2.0)),
            n_reads_learn=int(getattr(args, "n_reads_learn", 1000000)),
            trim_length=getattr(args, "trim_length", None),
            min_reads=int(getattr(args, "min_reads", 10)),
            min_size=int(getattr(args, "min_size", 2)),
            threads=threads,
            tmp_dir=Path(tmp_dir_arg) if tmp_dir_arg else None,
            conda_env=getattr(args, "conda_env", None),
        )
        print(f"Denoising complete ({res.denoiser}, {res.layout}):")
        print(f"  -> Table:      {res.table_qza}")
        print(f"  -> Rep seqs:   {res.rep_seqs_qza}")
        print(f"  -> Stats TSV:  {res.stats_tsv}")
        print(f"  -> Provenance: {res.provenance_json}")
        return 0
    except Exception as e:
        print(f"\n[ERROR] Denoise failed: {e}", file=sys.stderr)
        return 1

def db_build_command(args: argparse.Namespace) -> int:
    """Build and verify an external reference database directory and db_manifest.json."""
    from pgptracker.inference.db_builder import build_external_database

    try:
        out_dir = Path(args.out_dir)
        from_dir = Path(args.from_dir) if getattr(args, "from_dir", None) else None
        download_upstream = bool(getattr(args, "download_manifest", False))
        domains = getattr(args, "domains", None)
        verified = build_external_database(
            out_dir=out_dir,
            from_dir=from_dir,
            download_upstream=download_upstream,
            domains=domains,
            database_id=getattr(args, "database_id", None),
            database_version=getattr(args, "database_version", "2024-12-04"),
            force=bool(getattr(args, "force", False)),
        )
        m = verified.manifest
        print(f"Database built and verified: {m.database_id} ({m.domain_mode})")
        print(f"  Manifest: {m.manifest_path}")
        print(f"  Manifest SHA-256: {m.manifest_sha256}")
        for dom_name, dom in m.domains.items():
            print(
                f"  Domain '{dom_name}': alignment_columns={dom.alignment_columns}, "
                f"hmm_match_states={dom.hmm_match_states}, files={len(dom.all_files())}"
            )
        return 0
    except Exception as e:
        print(f"[ERROR] Database build failed: {e}", file=sys.stderr)
        return 1


def db_verify_command(args: argparse.Namespace) -> int:
    """Verify every asset listed in db_manifest.json (presence, byte size, SHA-256)."""
    from pgptracker.inference.db_builder import verify_external_database

    try:
        report = verify_external_database(Path(args.db_dir))
        m = report.manifest
        if report.ok:
            print(
                f"Database verified OK: {m.database_id} ({m.domain_mode}, "
                f"{len(report.verified_files_sha256)} files)"
            )
            print(f"  Manifest: {m.manifest_path}")
            print(f"  Manifest SHA-256: {m.manifest_sha256}")
            return 0
        print(
            f"[ERROR] Database verification failed for {m.manifest_path} "
            f"({len(report.issues)} mismatch(es)):",
            file=sys.stderr,
        )
        for issue in report.issues:
            print(
                f"  - {issue.asset_key} ({issue.path}): {issue.reason}",
                file=sys.stderr,
            )
        return 1
    except Exception as e:
        print(f"[ERROR] Database verification failed: {e}", file=sys.stderr)
        return 1


def infer_command(args: argparse.Namespace) -> int:
    """Run pluggable functional inference backend (default: phylo16s_epang_pic)."""
    from pgptracker.inference import InferenceRequest, get_backend

    try:
        output_dir = get_output_dir(args.output)
        threads = get_threads(args.threads)
        backend_name = getattr(args, "inference_backend", "phylo16s_epang_pic")
        backend = get_backend(backend_name)
        req = InferenceRequest(
            rep_seqs_path=Path(args.rep_seqs),
            feature_table_path=Path(args.feature_table) if getattr(args, "feature_table", None) else None,
            output_dir=output_dir,
            db_dir=Path(args.db_dir) if getattr(args, "db_dir", None) else None,
            domain_mode=getattr(args, "domain_mode", None),
            threads=threads,
            ram_budget_gb=getattr(args, "ram_budget_gb", None),
            tmp_dir=Path(args.tmp_dir) if getattr(args, "tmp_dir", None) else None,
            strict_tmp_disk=bool(getattr(args, "strict_tmp_disk", False)),
            seed=int(getattr(args, "seed", 100)),
            max_nsti=float(getattr(args, "max_nsti", 1.7)),
            min_align=float(getattr(args, "min_align", 0.8)),
            epa_chunk_size=int(getattr(args, "epa_chunk_size", 2000)),
            hsp_chunk_size=int(getattr(args, "hsp_chunk_size", 256)),
            conda_env=getattr(args, "conda_env", None),
        )
        res = backend.run(req)
        print(f"Inference complete ({res.backend_name} v{res.backend_version}):")
        print(f"  -> Marker/NSTI: {res.marker_nsti_path}")
        print(f"  -> KO table:    {res.ko_predicted_path}")
        print(f"  -> Provenance:  {res.provenance_path}")
        return 0
    except Exception as e:
        print(f"\n[ERROR] Functional inference failed: {e}", file=sys.stderr)
        return 1


def place_seqs_command(args: argparse.Namespace) -> int:
    from pgptracker.wrappers.picrust.place_seqs import build_phylogenetic_tree
    try:
        output_dir = get_output_dir(args.output)
        threads = get_threads(args.threads)
        seq_path = Path(args.sequences_fna)
        _validate_output(seq_path, "place_seqs", "sequences")

        build_phylogenetic_tree(
            sequences_path=seq_path,
            output_dir=output_dir,
            threads=threads
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Tree build failed: {e}", file=sys.stderr)
        return 1

def hsp_command(args: argparse.Namespace) -> int:
    from pgptracker.wrappers.picrust.hsp_prediction import predict_gene_content
    try:
        output_dir = get_output_dir(args.output)
        tree_path = Path(args.tree)
        threads = get_threads(args.threads)
        _validate_output(tree_path, "hsp", "tree")

        predict_gene_content(
            tree_path=tree_path,
            output_dir=output_dir,
            threads=threads,
            chunk_size=args.chunk_size
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Gene prediction failed: {e}", file=sys.stderr)
        return 1

def metagenome_command(args: argparse.Namespace) -> int:
    from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline
    try:
        output_dir = get_output_dir(args.output)
        paths = {
            'table': Path(args.table_biom),
            'marker': Path(args.marker_gz),
            'ko': Path(args.ko_gz)
        }
        for name, p in paths.items():
            _validate_output(p, "metagenome", name)

        tmp_dir_arg = getattr(args, "tmp_dir", None)
        tax_arg = getattr(args, "taxonomy_tsv", None)
        run_metagenome_pipeline(
            table_path=paths['table'],
            marker_path=paths['marker'],
            ko_predicted_path=paths['ko'],
            output_dir=output_dir,
            max_nsti=args.max_nsti,
            taxonomy_tsv=Path(tax_arg) if tax_arg else None,
            keep_organelles=bool(getattr(args, "keep_organelles", False)),
            conda_env=getattr(args, "conda_env", None),
            tmp_dir=Path(tmp_dir_arg) if tmp_dir_arg else None,
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Normalization failed: {e}", file=sys.stderr)
        return 1

def _parse_confidence(raw: str):
    """Parse --confidence CLI value as 'disable' or float in [0, 1]."""
    val = str(raw).strip()
    if val.lower() == "disable":
        return "disable"
    try:
        parsed = float(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected float in [0, 1] or 'disable', got '{raw}'."
        ) from exc
    if not (0.0 <= parsed <= 1.0):
        raise argparse.ArgumentTypeError(
            f"--confidence must be in [0, 1] or 'disable', got {parsed}."
        )
    return parsed


def classify_command(args: argparse.Namespace) -> int:
    from pgptracker.wrappers.qiime.classify import classify_taxonomy
    try:
        output_dir = get_output_dir(args.output)
        threads = get_threads(args.threads)
        seq_path = Path(args.rep_seqs)

        seq_format = 'qza' if seq_path.suffix.lower() == '.qza' else 'fasta'
        tmp_dir_arg = getattr(args, "tmp_dir", None)

        classify_taxonomy(
            rep_seqs_path=seq_path,
            seq_format=seq_format,
            classifier_qza_path=Path(args.classifier_qza) if args.classifier_qza else None,
            output_dir=output_dir,
            threads=threads,
            classifier_preset=getattr(args, "classifier_preset", "v4"),
            classifier_backend=getattr(args, "classifier_backend", "native"),
            confidence=getattr(args, "confidence", 0.7),
            read_orientation=getattr(args, "read_orientation", "auto"),
            tmp_dir=Path(tmp_dir_arg) if tmp_dir_arg else None,
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Classification failed: {e}", file=sys.stderr)
        return 1

def merge_command(args: argparse.Namespace) -> int:
    from pgptracker.stage1_processing.merge_tax_abun import merge_taxonomy_to_table
    try:
        merge_taxonomy_to_table(
            seqtab_norm_gz=Path(args.seqtab_norm_gz),
            taxonomy_tsv=Path(args.taxonomy_tsv),
            output_dir=get_output_dir(args.output),
            keep_organelles=bool(getattr(args, "keep_organelles", False)),
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Merge failed: {e}", file=sys.stderr)
        return 1

def unstratify_pgpt_command(args: argparse.Namespace) -> int:
    from pgptracker.stage1_processing.unstrat_pgpt import generate_unstratified_pgpt
    try:
        generate_unstratified_pgpt(
            unstrat_ko_path=Path(args.ko_predictions),
            output_dir=get_output_dir(args.output),
            pgpt_level=args.pgpt_level
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Unstratified analysis failed: {e}", file=sys.stderr)
        return 1

def stratify_pgpt_command(args: argparse.Namespace) -> int:
    fn = generate_stratified_analysis
    if fn is None:
        from pgptracker.stage1_processing.strat_pgpt import generate_stratified_analysis as fn
    try:
        fn(
            merged_table_path=Path(args.merged_table),
            ko_predicted_path=Path(args.ko_predictions),
            output_dir=get_output_dir(args.output),
            taxonomic_level=args.tax_level,
            pgpt_level=args.pgpt_level,
            keep_unclassified=bool(getattr(args, "keep_unclassified", False)),
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] Stratified analysis failed: {e}", file=sys.stderr)
        return 1

def _positive_int(value: str) -> int:
    """Argparse type validator for strictly positive integers (>= 1)."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got '{value}'.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {parsed}.")
    return parsed


# --- Stage 2 Handlers ---

def clr_command(args: argparse.Namespace) -> int:
    from pgptracker.stage2_analysis.clr_normalize import apply_clr
    try:
        input_path = Path(args.input)
        output_dir = get_output_dir(args.output)
        base_name = getattr(args, "base_name", None) or input_path.stem

        apply_clr(
            input_path=input_path,
            input_format=args.input_format,
            output_dir=output_dir,
            base_name=base_name,
            wide_orientation=getattr(args, "wide_orientation", "D_N"),
            wide_id_col=getattr(args, "wide_id_col", "Lv3"),
            long_sample_col=getattr(args, "long_sample_col", "Sample"),
            long_value_col=getattr(args, "long_value_col", "Total_PGPT_Abundance"),
            clr_method=getattr(args, "clr_method", "multiplicative"),
        )
        return 0
    except Exception as e:
        print(f"\n[ERROR] CLR failed: {e}", file=sys.stderr)
        return 1

def analysis_command(args: argparse.Namespace) -> int:
    from pgptracker.stage2_analysis import pipeline_st2
    try:
        if args.run_ml and not args.target_col:
            args.target_col = args.group_col
        pipeline_st2.run_stage2_pipeline(args)
        return 0
    except Exception as e:
        print(f"[ERROR] Analysis pipeline failed: {e}")
        return 1


def validate_command(args: argparse.Namespace) -> int:
    """Validate Stage 1/2 input files and metadata (warnings by default, --strict for objective errors)."""
    from pgptracker.utils.validator import validate_dataset

    try:
        report = validate_dataset(
            input_table=getattr(args, "input_table", None),
            metadata=getattr(args, "metadata", None),
            marker_nsti=getattr(args, "marker_nsti", None),
            rep_seqs=getattr(args, "rep_seqs", None),
            feature_table_biom=getattr(args, "feature_table", None),
            input_format=getattr(args, "input_format", "wide"),
            orientation=getattr(args, "orientation", "D_N"),
            feature_col_name=getattr(args, "feature_col_name", None),
            metadata_id_col=getattr(args, "metadata_id_col", "#SampleID"),
            group_col=getattr(args, "group_col", None),
            target_col=getattr(args, "target_col", None),
            sample_col=getattr(args, "sample_col", "Sample"),
            value_col=getattr(args, "value_col", "Total_PGPT_Abundance"),
            max_nsti=getattr(args, "max_nsti", 1.7),
            md5_file=getattr(args, "md5", None),
            strict=getattr(args, "strict", False),
        )
        print(report.format_summary())
        return report.exit_code
    except Exception as e:
        print(f"[ERROR] Validation failed: {e}", file=sys.stderr)
        return 1


def fetch_command(args: argparse.Namespace) -> int:
    """Fetch, audit, and format public ENA/NCBI BioProjects or local FASTQ directories."""
    from pgptracker.fetch import run_fetch

    try:
        output_dir = get_output_dir(getattr(args, "output", None))
        download = bool(getattr(args, "download", False))

        result = run_fetch(
            bioproject=getattr(args, "bioproject", None),
            local_dir=getattr(args, "local_dir", None),
            output_dir=output_dir,
            download=download,
            assay=getattr(args, "assay", "all"),
            layout=getattr(args, "layout", "all"),
            max_samples=getattr(args, "max_samples", None),
            include_regex=getattr(args, "include_regex", None),
            exclude_regex=getattr(args, "exclude_regex", None),
            api_key=getattr(args, "api_key", None),
            skip_md5=bool(getattr(args, "skip_md5", False)),
            no_cache=bool(getattr(args, "no_cache", False)),
            workers=int(getattr(args, "workers", 4)),
        )

        if getattr(args, "local_dir", None):
            print(
                f"Local FASTQ scan complete: {result['sample_count']} sample(s) "
                f"-> {result['manifest']}"
            )
            print(f"Metadata template: {result['metadata_template']}")
            return 0

        report = result["report"]
        mode_str = "DOWNLOAD" if download else "DRY-RUN"
        print(f"\nPGPTracker Fetch [{mode_str}] — {result['accession']}")
        print(f"  Output directory: {output_dir}")
        print(f"  Total runs:       {report['total_runs']} (selected: {len(result['selected_runs'])})")
        print(f"  Assay breakdown:  {report['assay_counts']}")
        print(f"  Layout breakdown: {report['layout_counts']}")
        print(f"  Estimated size:   {report['estimated_gb']:.4f} GB")
        if report["sisgen_review_required"]:
            print("  [SISGEN] Brazilian origin detected (Brazil/Brasil): SisGen review required.")
        for w in report.get("warnings", []):
            print(f"  [WARN] {w}")
        if result.get("sra_fallback_script"):
            print(f"  SRA fallback script: {result['sra_fallback_script']}")
        return 0
    except Exception as e:
        print(f"[ERROR] Fetch failed: {e}", file=sys.stderr)
        return 1

# --- Registration ---

parent_parser = argparse.ArgumentParser(add_help=False)
parent_parser.add_argument('--profile', choices=['production', 'debug', 'minimal'], nargs='?', const='production', default=argparse.SUPPRESS)

def register_db_command(subparsers):
    p = subparsers.add_parser(
        "db",
        parents=[parent_parser],
        help="Build and verify external 16S reference databases (outside repo/wheel)",
    )
    db_sub = p.add_subparsers(dest="db_action", required=True)

    p_build = db_sub.add_parser(
        "build",
        parents=[parent_parser],
        help="Stage external reference assets and generate verified db_manifest.json",
    )
    p_build.add_argument(
        "--out-dir",
        required=True,
        help="Destination directory for external database assets and db_manifest.json",
    )
    source_grp = p_build.add_mutually_exclusive_group(required=True)
    source_grp.add_argument(
        "--from-dir",
        default=None,
        help="User-provided local directory containing reference files (read-only copy)",
    )
    source_grp.add_argument(
        "--download-manifest",
        "--download-upstream",
        dest="download_manifest",
        action="store_true",
        default=False,
        help="Download verified public upstream reference assets over HTTPS at runtime",
    )
    p_build.add_argument(
        "--domains",
        nargs="+",
        choices=["bacteria", "archaea"],
        default=None,
        help="Domains to include (default: auto-detect for --from-dir; bacteria archaea for download)",
    )
    p_build.add_argument(
        "--database-id",
        default=None,
        help="Optional database_id recorded in db_manifest.json",
    )
    p_build.add_argument(
        "--database-version",
        default="2024-12-04",
        help="Database version string recorded in db_manifest.json (default: 2024-12-04)",
    )
    p_build.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Overwrite an existing db_manifest.json in --out-dir",
    )
    p_build.set_defaults(func=db_build_command)

    p_verify = db_sub.add_parser(
        "verify",
        parents=[parent_parser],
        help="Verify presence, byte size, and SHA-256 digest of every database asset",
    )
    p_verify.add_argument(
        "--db-dir",
        required=True,
        help="External database directory containing db_manifest.json",
    )
    p_verify.set_defaults(func=db_verify_command)


def register_export_command(subparsers):
    p = subparsers.add_parser("export", parents=[parent_parser], help="Export QZA to FNA/BIOM")
    p.add_argument("--rep-seqs", required=True)
    p.add_argument("--feature-table", required=True)
    p.add_argument("-o", "--output")
    p.set_defaults(func=export_command)


def register_denoise_command(subparsers):
    p = subparsers.add_parser(
        "denoise",
        parents=[parent_parser],
        help="Denoise 16S FASTQ reads with QIIME 2 (DADA2 or Deblur, optional Cutadapt)",
    )
    p.add_argument(
        "--denoiser",
        "--method",
        dest="denoiser",
        required=True,
        choices=["dada2", "deblur"],
        help="Denoising engine to run (dada2 or deblur)",
    )
    p.add_argument(
        "--layout",
        default=None,
        choices=["paired", "single"],
        help="Read layout (auto-detected from --manifest if omitted)",
    )
    p.add_argument(
        "--manifest",
        default=None,
        help="QIIME 2 Phred33V2 manifest TSV (Unix LF line endings)",
    )
    p.add_argument(
        "--input-dir",
        default=None,
        help="Directory of FASTQ files (auto-builds manifest in tmp-dir)",
    )
    p.add_argument("-o", "--output", default=None, help="Output directory")
    p.add_argument("-t", "--threads", type=int, default=None, help="Number of CPU threads")

    trim_group = p.add_argument_group("primer trimming (optional q2-cutadapt)")
    trim_group.add_argument("--primer-f", default=None, help="Forward 5' primer sequence (--p-front-f / --p-front)")
    trim_group.add_argument("--primer-r", default=None, help="Reverse 5' primer sequence (--p-front-r, paired only)")
    trim_group.add_argument("--adapter-f", default=None, help="Forward 3' adapter sequence (--p-adapter-f / --p-adapter)")
    trim_group.add_argument("--adapter-r", default=None, help="Reverse 3' adapter sequence (--p-adapter-r, paired only)")
    trim_group.add_argument(
        "--discard-untrimmed",
        action="store_true",
        default=False,
        help="Discard reads without a matching primer/adapter",
    )

    dada2_group = p.add_argument_group("DADA2 parameters (explicit truncation required)")
    dada2_group.add_argument("--trunc-len-f", type=int, default=None, help="Forward truncation length (>= 0; required for DADA2)")
    dada2_group.add_argument("--trunc-len-r", type=int, default=None, help="Reverse truncation length (>= 0; required for paired DADA2)")
    dada2_group.add_argument("--trim-left-f", type=int, default=0, help="Forward 5' bases to trim (default: 0)")
    dada2_group.add_argument("--trim-left-r", type=int, default=0, help="Reverse 5' bases to trim (default: 0)")
    dada2_group.add_argument("--max-ee-f", type=float, default=2.0, help="Max expected errors for forward reads (default: 2.0)")
    dada2_group.add_argument("--max-ee-r", type=float, default=2.0, help="Max expected errors for reverse reads (default: 2.0)")
    dada2_group.add_argument("--n-reads-learn", type=int, default=1000000, help="Reads used to learn error model (default: 1000000)")

    deblur_group = p.add_argument_group("Deblur parameters (explicit trim length required)")
    deblur_group.add_argument("--trim-length", type=int, default=None, help="Fixed positive sequence trim length (required for Deblur)")
    deblur_group.add_argument("--min-reads", type=int, default=10, help="Minimum total reads per feature across samples (default: 10)")
    deblur_group.add_argument("--min-size", type=int, default=2, help="Minimum per-sample feature abundance (default: 2)")

    env_group = p.add_argument_group("execution environment")
    env_group.add_argument("--tmp-dir", default=None, help="Disk-backed temporary directory (propagated as TMPDIR/TEMP/TMP)")
    env_group.add_argument("--conda-env", default=None, help="Optional conda environment fallback if qiime is not on PATH")
    p.set_defaults(func=denoise_command)

def register_infer_command(subparsers):
    p = subparsers.add_parser(
        "infer",
        parents=[parent_parser],
        help="Run pluggable functional inference backend (default: phylo16s_epang_pic)",
    )
    p.add_argument("--rep-seqs", required=True, help="Representative sequences FASTA (.fna/.fasta)")
    p.add_argument("--feature-table", default=None, help="Optional feature table (.biom/.tsv) for provenance hashing")
    p.add_argument("-o", "--output", help="Output directory")
    p.add_argument("-t", "--threads", type=int)
    p.add_argument(
        "--inference-backend",
        default="phylo16s_epang_pic",
        choices=["phylo16s_epang_pic"],
        help="Functional inference backend (default: phylo16s_epang_pic)",
    )
    p.add_argument(
        "--db-dir",
        default=None,
        help="External database directory containing db_manifest.json (defaults to $PGPTRACKER_DB_DIR)",
    )
    p.add_argument(
        "--domain-mode",
        default=None,
        choices=["dual_bac_arc", "single_bacteria"],
        help=(
            "Reference domain mode (default: dual_bac_arc when archaea is present in "
            "db_manifest.json, else single_bacteria)"
        ),
    )
    p.add_argument(
        "--ram-budget-gb",
        type=float,
        default=None,
        help="Maximum RAM budget in GiB (default: 0.75 * psutil.virtual_memory().available)",
    )
    p.add_argument(
        "--tmp-dir",
        default=None,
        help="Disk-backed temporary directory (overrides TMPDIR; warns on tmpfs/ramfs)",
    )
    p.add_argument(
        "--strict-tmp-disk",
        action="store_true",
        default=False,
        help="Fail immediately if --tmp-dir / TMPDIR resolves to a RAM-backed filesystem (tmpfs/ramfs)",
    )
    p.add_argument("--min-align", type=float, default=0.8, help="Minimum fraction of query sequence length aligned to reference HMM (default: 0.8)")
    p.add_argument("--max-nsti", type=float, default=1.7, help="Maximum NSTI cutoff for provenance reporting (default: 1.7)")
    p.add_argument("--epa-chunk-size", type=int, default=2000, help="Query sequence chunk size for hmmalign/epa-ng placement (default: 2000)")
    p.add_argument("--hsp-chunk-size", type=int, default=256, help="Trait column chunk size for native PIC HSP (default: 256)")
    p.add_argument("--seed", type=int, default=100, help="Deterministic seed recorded in provenance (default: 100)")
    p.add_argument("--conda-env", default=None, help="Optional conda environment fallback if external binaries are not on PATH")
    p.set_defaults(func=infer_command)


def register_place_seqs_command(subparsers):
    p = subparsers.add_parser("place_seqs", parents=[parent_parser], help="Build phylogenetic tree")
    p.add_argument("--sequences-fna", required=True, help="Input FASTA")
    p.add_argument("-o", "--output")
    p.add_argument("-t", "--threads", type=int)
    p.set_defaults(func=place_seqs_command)

def register_hsp_command(subparsers):
    p = subparsers.add_parser("hsp", parents=[parent_parser], help="Predict gene content")
    p.add_argument("--tree", required=True, help="Input tree")
    p.add_argument("-o", "--output")
    p.add_argument("-t", "--threads", type=int)
    p.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Gene family chunk size for legacy PICRUSt2 HSP (default: 1000)",
    )
    p.set_defaults(func=hsp_command)

def register_metagenome_command(subparsers):
    p = subparsers.add_parser("metagenome", parents=[parent_parser], help="Normalize abundances")
    p.add_argument("--table-biom", required=True)
    p.add_argument("--marker-gz", required=True)
    p.add_argument("--ko-gz", required=True)
    p.add_argument("-o", "--output")
    p.add_argument("--max-nsti", type=float, default=1.7)
    p.add_argument("--taxonomy-tsv", default=None, help="Optional taxonomy TSV for organellar/non-prokaryotic ASV filtering")
    p.add_argument(
        "--keep-organelles",
        action="store_true",
        default=False,
        help="Retain organellar and non-prokaryotic ASVs (Mitochondria, Chloroplast, Eukaryota)",
    )
    p.add_argument("--tmp-dir", default=None)
    p.add_argument("--conda-env", default=None)
    p.set_defaults(func=metagenome_command)

def register_classify_command(subparsers):
    p = subparsers.add_parser("classify", parents=[parent_parser], help="Classify taxonomy")
    p.add_argument("--rep-seqs", required=True)
    p.add_argument("-o", "--output")
    p.add_argument("-t", "--threads", type=int)
    p.add_argument("--classifier-qza", help="Custom classifier path (overrides --classifier-preset)")
    p.add_argument(
        "--classifier-preset",
        default="v4",
        choices=["v4", "full-length", "v3-v4", "v1-v3"],
        help="Greengenes2 2024.09 classifier preset (default: v4)",
    )
    p.add_argument(
        "--classifier-backend",
        default="native",
        choices=["native", "qiime2"],
        help="Taxonomy classification backend: native QIIME2-free (default) or legacy qiime2",
    )
    p.add_argument(
        "--confidence",
        type=_parse_confidence,
        default=0.7,
        help="Confidence threshold in [0, 1] or 'disable' (default: 0.7)",
    )
    p.add_argument(
        "--read-orientation",
        default="auto",
        choices=["auto", "same", "reverse-complement", "both"],
        help="Read orientation handling (default: auto)",
    )
    p.add_argument(
        "--tmp-dir",
        default=None,
        help="Disk-backed temporary directory for classifier conversion (overrides TMPDIR)",
    )
    p.set_defaults(func=classify_command)

def register_merge_command(subparsers):
    p = subparsers.add_parser("merge", parents=[parent_parser], help="Merge taxonomy")
    p.add_argument("--seqtab-norm-gz", required=True)
    p.add_argument("--taxonomy-tsv", required=True)
    p.add_argument(
        "--keep-organelles",
        action="store_true",
        default=False,
        help="Retain organellar and non-prokaryotic ASVs (Mitochondria, Chloroplast, Eukaryota)",
    )
    p.add_argument("-o", "--output")
    p.set_defaults(func=merge_command)

def register_unstratify_pgpt_command(subparsers):
    p = subparsers.add_parser("unstratify_pgpt", parents=[parent_parser], help="Generate unstratified PGPTs")
    p.add_argument("-k", "--ko-predictions", required=True)
    p.add_argument("-o", "--output")
    p.add_argument("--pgpt-level", default="Lv3", choices=['Lv1', 'Lv2', 'Lv3', 'Lv4', 'Lv5'])
    p.set_defaults(func=unstratify_pgpt_command)

def register_stratify_pgpt_command(subparsers):
    p = subparsers.add_parser("stratify", parents=[parent_parser], help="Generate stratified PGPTs")
    p.add_argument("-i", "--merged-table", required=True)
    p.add_argument("-k", "--ko-predictions", required=True)
    p.add_argument("-o", "--output")
    p.add_argument("-l", "--tax-level", default="Genus", choices=['Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species'])
    p.add_argument("--pgpt-level", default="Lv3", choices=['Lv1', 'Lv2', 'Lv3', 'Lv4', 'Lv5'])
    p.add_argument(
        "--keep-unclassified",
        action="store_true",
        default=False,
        help="Retain ASVs with null taxonomy as 'Unclassified_<tax_level>' (default: drop unclassified)",
    )
    p.set_defaults(func=stratify_pgpt_command)

def register_clr_command(subparsers):
    p = subparsers.add_parser("clr", parents=[parent_parser], help="Apply CLR transformation")
    p.add_argument("-i", "--input", required=True)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--format", "--input-format", dest="input_format", required=True, choices=['wide', 'long'])
    p.add_argument("--base-name", default=None)
    p.add_argument("--orientation", dest="wide_orientation", default="D_N", choices=['D_N', 'N_D'])
    p.add_argument("--id-col", "--feature-col-name", dest="wide_id_col", default="Lv3")
    p.add_argument("--sample-col", dest="long_sample_col", default="Sample")
    p.add_argument("--value-col", dest="long_value_col", default="Total_PGPT_Abundance")
    p.add_argument(
        "--clr-method",
        default="multiplicative",
        choices=["multiplicative", "rclr"],
        help="CLR zero-handling method: multiplicative replacement (default) or robust CLR (rclr)",
    )
    p.set_defaults(func=clr_command)

def register_analysis_command(subparsers):
    p = subparsers.add_parser("analysis", parents=[parent_parser], help="Stage 2 Analysis")
    p.add_argument("-i", "--input-table", required=True)
    p.add_argument("-m", "--metadata", required=True)
    p.add_argument("-o", "--output-dir", default="results_stage2")
    p.add_argument("--group-col", required=True)
    p.add_argument("--target-col", default=None)
    p.add_argument("--orientation", default="D_N", choices=["D_N", "N_D"])
    p.add_argument("--feature-col-name", default="Lv3")
    p.add_argument("--input-format", default="wide", choices=["wide", "long", "unstratified", "stratified"])
    p.add_argument("--metadata-id-col", default="#SampleID")
    p.add_argument(
        "--clr-method",
        default="multiplicative",
        choices=["multiplicative", "rclr"],
        help="CLR zero-handling method: multiplicative replacement (default) or robust CLR (rclr)",
    )
    p.add_argument("--no-stats", dest="run_stats", action="store_false", default=True)
    p.add_argument("--no-ml", dest="run_ml", action="store_false", default=True)
    p.add_argument("--ml-type", default="classification", choices=["classification", "regression"])
    p.add_argument("--ml-screen", default="unsupervised", choices=["unsupervised", "supervised"],
                   help="Feature screening mode for ML: unsupervised pre-filter (default) or supervised nested-CV Pipeline")
    p.add_argument("--ml-min-prevalence", type=float, default=0.1,
                   help="Minimum sample prevalence fraction [0, 1] for unsupervised ML pre-filter (default: 0.1)")
    p.add_argument("--ml-min-variance", type=float, default=0.0,
                   help="Minimum CLR variance threshold for unsupervised ML pre-filter (default: 0.0)")
    p.add_argument("--ml-max-features", type=int, default=2000,
                   help="Maximum number of features retained for RF/Boruta models (default: 2000)")
    p.add_argument("--lasso-max-features", type=int, default=None,
                   help="Optional maximum number of features for LassoCV (default: None, uses all prevalence/variance-filtered features)")
    p.add_argument("--boruta-max-depth", type=_positive_int, default=5,
                   help="Maximum tree depth for Boruta Random Forest estimator (positive int, default: 5)")
    p.add_argument("--boruta-max-iter", type=int, default=100,
                   help="Maximum Boruta iterations (default: 100)")
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="Number of parallel worker jobs for ML models (default: -1)")
    p.add_argument("--min-group-size", type=_positive_int, default=1,
                   help="Minimum samples per --group-col class before PERMANOVA/stats/ML (default: 1; set 2 to drop singleton classes upfront)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for deterministic PERMANOVA permutations (default: 42)")
    p.add_argument("--tsne-perplexity", type=float, default=30.0)
    p.add_argument("--no-report", dest="generate_report", action="store_false", default=True,
                   help="Disable offline HTML report generation at the end of Stage 2")
    p.add_argument("--no-plots", dest="run_plots", action="store_false", default=True,
                   help="Skip legacy Stage 2 plot rendering (tables/stats/ML still saved)")
    p.add_argument("--export-mqc", action="store_true", default=False,
                   help="Export MultiQC custom-content tables (*_mqc.tsv)")
    p.add_argument("--export-r", action="store_true", default=False,
                   help="Export R/phyloseq bundle under exports/r_phyloseq/ (no rpy2 required)")
    
    # Re-added arguments:
    p.add_argument("--plot-formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"], 
                   help="List of formats to export plots (default: png pdf)")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable detailed logging")
    
    p.set_defaults(func=analysis_command)


def register_validate_command(subparsers):
    p = subparsers.add_parser(
        "validate",
        parents=[parent_parser],
        help="Validate input tables, metadata, checksums, and QC summaries",
    )
    p.add_argument("-i", "--input-table", default=None, help="Feature table TSV (wide or long)")
    p.add_argument("-m", "--metadata", default=None, help="Sample metadata TSV")
    p.add_argument("--marker-nsti", default=None, help="Optional PICRUSt2 marker_nsti_predicted.tsv(.gz)")
    p.add_argument("--rep-seqs", default=None, help="Optional Stage 1 sequences (.qza/.fna)")
    p.add_argument("--feature-table", default=None, help="Optional Stage 1 feature table (.qza/.biom)")
    p.add_argument("--input-format", default="wide", choices=["wide", "long"])
    p.add_argument("--orientation", default="D_N", choices=["D_N", "N_D"])
    p.add_argument("--feature-col-name", default=None)
    p.add_argument("--metadata-id-col", default="#SampleID")
    p.add_argument("--group-col", default=None)
    p.add_argument("--target-col", default=None)
    p.add_argument("--sample-col", default="Sample")
    p.add_argument("--value-col", default="Total_PGPT_Abundance")
    p.add_argument("--max-nsti", type=float, default=1.7)
    p.add_argument("--md5", default=None, help="Optional MD5 checksum file to verify inputs")
    p.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Fail (exit 1) on objective errors (missing/empty files, invalid MD5, zero ID overlap, missing required columns)",
    )
    p.set_defaults(func=validate_command)


def register_fetch_command(subparsers):
    p = subparsers.add_parser(
        "fetch",
        parents=[parent_parser],
        help="Fetch, audit, and format public ENA/NCBI BioProjects or local FASTQ folders",
    )
    p.add_argument("--bioproject", default=None, help="INSDC/ENA BioProject or Study accession (PRJNA*, PRJDB*, PRJEB*, ERP*, SRP*)")
    p.add_argument("--local-dir", default=None, help="Local directory of .fastq.gz files to scan into manifest + metadata template")
    p.add_argument("-o", "--output", default=None, help="Output directory")
    p.add_argument("--dry-run", action="store_true", default=True, help="Audit and generate plan/manifests without downloading FASTQs (default)")
    p.add_argument("--download", action="store_true", default=False, help="Download FASTQ files over HTTPS with MD5 verification")
    p.add_argument("--assay", default="all", choices=["16S", "WGS", "all"], help="Filter runs by detected assay class (default: all)")
    p.add_argument("--layout", default="all", choices=["PAIRED", "SINGLE", "all"], help="Filter runs by library layout (default: all)")
    p.add_argument("--max-samples", type=_positive_int, default=None, help="Maximum number of filtered runs to include")
    p.add_argument("--include-regex", default=None, help="Regex to include matching runs (accession/name/metadata)")
    p.add_argument("--exclude-regex", default=None, help="Regex to exclude matching runs")
    p.add_argument("--api-key", default=None, help="Optional NCBI API key (or set NCBI_API_KEY env var; never logged)")
    p.add_argument("--skip-md5", action="store_true", default=False, help="Skip MD5 verification during download")
    p.add_argument("--no-cache", action="store_true", default=False, help="Bypass local JSON cache under <output>/.fetch_cache/")
    p.add_argument("--workers", type=int, default=4, help="Number of parallel download workers (default: 4)")
    p.set_defaults(func=fetch_command)


def plot_command(args: argparse.Namespace) -> int:
    """Render Stage 3 publication figures from Stage 2 TSV/TXT outputs."""
    from pgptracker.stage3_visualization import MISSING_VIZ_HINT, check_viz_dependencies

    missing = check_viz_dependencies()
    if missing:
        print(f"[ERROR] Missing visualization package(s): {', '.join(missing)}", file=sys.stderr)
        print(MISSING_VIZ_HINT, file=sys.stderr)
        return 1

    try:
        from pgptracker.stage3_visualization.runner import run_stage3_visualization

        res = run_stage3_visualization(
            stage2_dir=Path(args.stage2_dir),
            out_dir=Path(args.out_dir),
            group_col=args.group_col,
            metadata_path=Path(args.metadata) if getattr(args, "metadata", None) else None,
            stratified_dir=Path(args.stratified_dir) if getattr(args, "stratified_dir", None) else None,
            stage1_dir=Path(args.stage1_dir) if getattr(args, "stage1_dir", None) else None,
            numeric_cols=getattr(args, "numeric_cols", None),
            journal=args.journal,
            formats=args.formats,
            check_cvd=bool(getattr(args, "check_cvd", False)),
            include_all=bool(getattr(args, "all", False)),
            include_chord=bool(getattr(args, "include_chord", False)),
            include_all_circular=bool(getattr(args, "include_all_circular", False)),
            include_multitrack=bool(getattr(args, "include_multitrack", False)),
            include_synergy=bool(getattr(args, "include_synergy", False)),
            include_taxonomic_tree=bool(getattr(args, "include_taxonomic_tree", False)),
            include_sample_tree=bool(getattr(args, "include_sample_tree", False)),
            include_redundancy=bool(getattr(args, "include_redundancy", False)),
            include_gradients=bool(getattr(args, "include_gradients", False)),
        )
        print(f"Stage 3 visualization complete ({len(res.written_files)} file(s) -> {res.out_dir})")
        print(f"  Font: {res.font_family} ({res.font_path})")
        if res.cvd_qa_files:
            print(f"  CVD QA sheets: {len(res.cvd_qa_files)}")
        if res.html_report:
            print(f"  HTML report: {res.html_report}")
        return 0
    except ImportError as exc:
        print(f"[ERROR] {MISSING_VIZ_HINT}\n{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Stage 3 plotting failed: {exc}", file=sys.stderr)
        return 1


def register_plot_command(subparsers):
    p = subparsers.add_parser(
        "plot",
        parents=[parent_parser],
        help="Generate Stage 3 publication figures from Stage 2 outputs (optional [viz] extra)",
    )
    p.add_argument("--stage2-dir", required=True, help="Stage 2 output directory containing TSV/TXT tables")
    p.add_argument("--stratified-dir", default=None, help="Optional stratified Stage 2 output directory (for chord/turnover/tree/redundancy)")
    p.add_argument("--stage1-dir", default=None, help="Optional Stage 1 output directory (for NSTI reliability track on chart 11)")
    p.add_argument("-m", "--metadata", default=None, help="Optional sample metadata TSV (falls back to exports/r_phyloseq/sample_data.tsv)")
    p.add_argument("--group-col", required=True, help="Metadata grouping column name")
    p.add_argument("--numeric-cols", nargs="+", default=None, help="Optional numeric metadata columns for environmental gradients (chart 14)")
    p.add_argument("-o", "--out-dir", default="results_stage3_plots", help="Output directory for Stage 3 figures")
    p.add_argument(
        "--journal",
        default="elsevier_double",
        choices=["elsevier_double", "nature_double", "nature_single"],
        help="Journal column-width preset (default: elsevier_double)",
    )
    p.add_argument(
        "--formats",
        nargs="+",
        default=["pdf", "svg", "png"],
        choices=["pdf", "svg", "png"],
        help="Output figure formats (default: pdf svg png)",
    )
    p.add_argument("--check-cvd", action="store_true", default=False, help="Generate 2x2 Machado CVD + Rec. 709 grayscale QA sheets")
    p.add_argument("--all", action="store_true", default=False, help="Enable all optional and advanced Stage 3 charts (01c, 01d, 09-14b)")
    p.add_argument("--include-chord", action="store_true", default=False, help="Include Family -> PLaBAse Lv2 chord diagram (requires --stratified-dir)")
    p.add_argument("--include-all-circular", action="store_true", default=False, help="Include supplementary full all-PGPT circular plot")
    p.add_argument("--include-multitrack", action="store_true", default=False, help="Include multi-track circular CLR heatmap (chart 09)")
    p.add_argument("--include-synergy", action="store_true", default=False, help="Include circular cross-category synergy network (chart 10)")
    p.add_argument("--include-taxonomic-tree", action="store_true", default=False, help="Include circular taxonomic tree + Lv2 repertoire (chart 11)")
    p.add_argument("--include-sample-tree", action="store_true", default=False, help="Include Aitchison Ward sample dendrogram (chart 12)")
    p.add_argument("--include-redundancy", action="store_true", default=False, help="Include functional redundancy quadrant plot and TSV (chart 13)")
    p.add_argument("--include-gradients", action="store_true", default=False, help="Include environmental gradient envfit and heatmap (charts 14a/14b)")
    p.set_defaults(func=plot_command)