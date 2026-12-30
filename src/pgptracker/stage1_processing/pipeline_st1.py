"""
PGPTracker Core Pipeline Logic.

This module contains the main pipeline logic (Stage 1: ASVs -> PGPTs),
orchestrating the pluggable ``FunctionalInferenceBackend`` contract
(default: ``phylo16s_epang_pic``) and downstream Polars/QIIME2 steps.
"""
import argparse
import sys
import subprocess
from pathlib import Path
from pgptracker.utils.validator import validate_inputs, ValidationError
from pgptracker.wrappers.qiime.export_module import export_qza_files
from pgptracker.utils.env_manager import detect_available_memory, get_output_dir, get_threads
from pgptracker.wrappers.picrust.place_seqs import build_phylogenetic_tree
from pgptracker.wrappers.picrust.hsp_prediction import predict_gene_content
from pgptracker.inference import InferenceRequest, get_backend
from pgptracker.stage1_processing.gen_ko_abun import run_metagenome_pipeline
from pgptracker.wrappers.qiime.classify import classify_taxonomy
from pgptracker.stage1_processing.merge_tax_abun import merge_taxonomy_to_table
from pgptracker.stage1_processing.unstrat_pgpt import generate_unstratified_pgpt
from pgptracker.stage1_processing.strat_pgpt import generate_stratified_analysis
from pgptracker.utils.profiling_tools.profiler import profile_memory


@profile_memory
def run_pipeline(args: argparse.Namespace) -> int:
    """
    Executes the full process command (Stage 1: ASVs -> PGPTs).

    Args:
        args: Parsed command-line arguments.

    Returns:
        int: Exit code (0 for success, non-zero for errors).
    """
    # 1. Setup Resources
    output_dir = get_output_dir(args.output)
    threads = get_threads(args.threads)
    ram_gb = detect_available_memory()

    inference_backend_name = getattr(args, "inference_backend", "phylo16s_epang_pic") or "phylo16s_epang_pic"
    db_dir = getattr(args, "db_dir", None)
    domain_mode = getattr(args, "domain_mode", None)
    ram_budget_gb = getattr(args, "ram_budget_gb", None)
    tmp_dir = getattr(args, "tmp_dir", None)
    strict_tmp_disk = bool(getattr(args, "strict_tmp_disk", False))
    min_align = float(getattr(args, "min_align", 0.8))
    seed = int(getattr(args, "seed", 100))
    conda_env = getattr(args, "conda_env", None)

    print(f"Using {threads} threads for processing.")
    print(f"{ram_gb} GB of available RAM detected.")
    print(f"Functional inference backend: {inference_backend_name}")

    # 2. Validate Inputs
    print("\nStep 1/9: Validating input files...")
    try:
        inputs = validate_inputs(args.rep_seqs, args.feature_table, str(output_dir))
        print(f"  -> Sequences: {inputs['sequences']}")
        print(f"  -> Table: {inputs['table']}")
    except ValidationError as e:
        print(f"\n[VALIDATION ERROR]\n{e}", file=sys.stderr)
        return 1

    # 3. Export QIIME2 artifacts (if needed)
    print("\nStep 2/9: Exporting files to standard formats...")
    try:
        exported = export_qza_files(inputs, inputs['output'])
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"\n[EXPORT ERROR] {e}", file=sys.stderr)
        return 1

    # Define intermediate directory (kept compatible with existing Stage 1 layout)
    inference_dir = inputs['output'] / "picrust2_intermediates"

    # 4 & 5. Functional Inference (Pluggable Contract or Legacy Precomputed/PICRUSt2)
    if inference_backend_name == "legacy_picrust2":
        print("\nStep 3/9: Building phylogenetic tree (legacy PICRUSt2)...")
        try:
            phylo_tree_path = build_phylogenetic_tree(
                sequences_path=exported['sequences'],
                output_dir=inference_dir,
                threads=threads,
            )
        except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"\n[PHYLO ERROR] Tree build failed: {e}", file=sys.stderr)
            return 1

        print("\nStep 4/9: Predicting gene content (legacy PICRUSt2)...")
        try:
            predicted_paths = predict_gene_content(
                tree_path=phylo_tree_path,
                output_dir=inference_dir,
                threads=threads,
                chunk_size=args.chunk_size,
            )
        except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"\n[PREDICT ERROR] Gene prediction failed: {e}", file=sys.stderr)
            return 1
    else:
        print(f"\nSteps 3-4/9: Running functional inference ({inference_backend_name})...")
        try:
            backend = get_backend(inference_backend_name)
            epa_chunk = int(getattr(args, "epa_chunk_size", 2000))
            hsp_chunk = int(getattr(args, "hsp_chunk_size", 256))
            req = InferenceRequest(
                rep_seqs_path=exported['sequences'],
                feature_table_path=exported['table'],
                output_dir=inference_dir,
                db_dir=Path(db_dir) if db_dir else None,
                domain_mode=domain_mode,
                threads=threads,
                ram_budget_gb=ram_budget_gb,
                tmp_dir=Path(tmp_dir) if tmp_dir else None,
                strict_tmp_disk=strict_tmp_disk,
                seed=seed,
                max_nsti=args.max_nsti,
                min_align=min_align,
                epa_chunk_size=epa_chunk,
                hsp_chunk_size=hsp_chunk,
                conda_env=conda_env,
            )
            inf_result = backend.run(req)
            predicted_paths = {
                'marker': inf_result.marker_nsti_path,
                'ko': inf_result.ko_predicted_path,
            }
        except Exception as e:
            print(f"\n[INFERENCE ERROR] Backend '{inference_backend_name}' failed: {e}", file=sys.stderr)
            return 1

    # 6. Taxonomy Classification (runs before normalization so organelle filtering applies to both unstratified and stratified outputs)
    keep_organelles = bool(getattr(args, "keep_organelles", False))
    keep_unclassified = bool(getattr(args, "keep_unclassified", False))
    classifier_backend = getattr(args, "classifier_backend", "native") or "native"
    print(f"\nStep 5/9: Classifying taxonomy ({classifier_backend})...")
    try:
        cls_rep_seqs = exported['sequences'] if classifier_backend == "native" else inputs['sequences']
        cls_seq_format = 'fasta' if classifier_backend == "native" else inputs['seq_format']
        taxonomy_path = classify_taxonomy(
            rep_seqs_path=cls_rep_seqs,
            seq_format=cls_seq_format,
            classifier_qza_path=Path(args.classifier_qza) if args.classifier_qza else None,
            output_dir=inputs['output'],
            threads=threads,
            classifier_preset=getattr(args, "classifier_preset", "v4"),
            classifier_backend=classifier_backend,
            tmp_dir=Path(tmp_dir) if tmp_dir else None,
        )
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"\n[TAXONOMY ERROR] Classification failed: {e}", file=sys.stderr)
        return 1

    # 7. Metagenome Pipeline (Normalization + default-ON organelle filtering)
    print("\nStep 6/9: Normalizing abundances...")
    try:
        pipeline_outputs = run_metagenome_pipeline(
            table_path=exported['table'],
            marker_path=predicted_paths['marker'],
            ko_predicted_path=predicted_paths['ko'],
            output_dir=inference_dir,
            max_nsti=args.max_nsti,
            taxonomy_tsv=taxonomy_path,
            keep_organelles=keep_organelles,
            conda_env=conda_env,
            tmp_dir=Path(tmp_dir) if tmp_dir else None,
        )
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"\n[PIPELINE ERROR] Normalization failed: {e}", file=sys.stderr)
        return 1

    organelle_summary = pipeline_outputs.get("organelle_filter_summary")
    if organelle_summary is not None:
        from pgptracker.stage1_processing.organelle_filter import write_organelle_summary
        write_organelle_summary(organelle_summary, inputs['output'])

    # 8. Merge Taxonomy
    print("\nStep 7/9: Merging taxonomy into feature table...")
    try:
        merged_table_path = merge_taxonomy_to_table(
            seqtab_norm_gz=pipeline_outputs['seqtab_norm'],
            taxonomy_tsv=taxonomy_path,
            output_dir=inputs['output'],
            keep_organelles=keep_organelles,
            write_organelle_summary=False,
        )
    except (FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"\n[MERGE ERROR] Table merging failed: {e}", file=sys.stderr)
        return 1

    # 9. Unstratified Analysis
    print("\nStep 8/9: Generating Unstratified PGPT tables...")
    try:
        unstratified_output = generate_unstratified_pgpt(
            unstrat_ko_path=pipeline_outputs['pred_metagenome_unstrat'],
            output_dir=inputs['output'],
            pgpt_level=args.pgpt_level,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\n[UNSTRATIFIED ERROR] Failed: {e}", file=sys.stderr)
        return 1

    # 10. Stratified Analysis (Optional)
    stratified_output_name = None
    if args.stratified:
        print(f"\nStep 9/9: Generating Stratified PGPT tables ({args.tax_level})...")
        try:
            stratified_output = generate_stratified_analysis(
                merged_table_path=merged_table_path,
                ko_predicted_path=predicted_paths['ko'],
                output_dir=inputs['output'],
                taxonomic_level=args.tax_level,
                pgpt_level=args.pgpt_level,
                keep_unclassified=keep_unclassified,
            )
            stratified_output_name = stratified_output.name
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"\n[STRATIFIED ERROR] Failed: {e}", file=sys.stderr)
            print("  -> Continuing (unstratified completed).")

    # Summary
    print("\nProcess pipeline completed successfully!")
    print(f"Results saved to: {inputs['output']}")
    print(f"  -> Unstratified: {unstratified_output.name}")
    print(f"  -> Merged Table: {merged_table_path.name}")
    if stratified_output_name:
        print(f"  -> Stratified:   {stratified_output_name}")

    return 0
