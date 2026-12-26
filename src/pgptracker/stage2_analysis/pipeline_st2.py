# src/pgptracker/stage2_analysis/pipeline_st2.py

import argparse
import json
import sys
import gc
from pathlib import Path
import polars as pl
import logging

# Import internal modules (Assuming installed via package)
from pgptracker.stage2_analysis.clr_normalize import apply_clr
from pgptracker.stage2_analysis.diversity import (
calculate_alpha_diversity, calculate_beta_diversity, permanova_test)
from pgptracker.stage2_analysis.ordination import run_pca, run_tsne
from pgptracker.stage2_analysis.statistics import (
    kruskal_wallis_test, mann_whitney_u_test, fdr_correction)
from pgptracker.stage2_analysis.clustering_ML import (
    run_random_forest, run_lasso_cv, run_boruta,
    unsupervised_feature_prefilter, run_supervised_cv_pipeline)
from pgptracker.stage2_analysis.visualizations import (
    plot_ordination, plot_alpha_diversity, plot_feature_importance,
    plot_volcano, plot_heatmap)
from pgptracker.stage2_analysis.report_html import (
    generate_stage2_html_report, export_multiqc_tables)
from pgptracker.stage2_analysis.export_r import export_for_r_phyloseq
from pgptracker.utils.profiling_tools.profiler import profile_memory

# Setup Logger
logger = logging.getLogger(__name__)

@profile_memory
def run_stage2_pipeline(args: argparse.Namespace):
    """
    Main orchestrator for Stage 2: Analysis & Statistical Modeling.
    """
    # Configuração de Logging
    log_level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(level=log_level, format='%(asctime)s - %(levelname)s - %(message)s', force=True)
    
    logger.info("Starting Stage 2 Pipeline: Analysis & Modeling")
    
    output_dir = Path(getattr(args, "output_dir", None) or "results_stage2")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    input_table = Path(args.input_table)
    input_metadata = Path(args.metadata)
    
    # Setup formats
    plot_formats = args.plot_formats if hasattr(args, 'plot_formats') else ['png', 'pdf']

    if not input_table.exists() or not input_metadata.exists():
        logger.error(f"Input files not found: {input_table} or {input_metadata}")
        sys.exit(1)

    # --- STEP 1: NORMALIZATION (CLR) ---
    logger.info(f"Step 1: Applying CLR Normalization on {input_table.name}...")
    try:
        clr_outputs = apply_clr(
            input_path=input_table,
            input_format=args.input_format,
            output_dir=output_dir / "normalization",
            base_name="data",
            wide_orientation=args.orientation,
            wide_id_col=args.feature_col_name,
            keep_feature_cols_separate=True
        )
        raw_path = clr_outputs['raw_wide_N_D']
        df_raw = pl.read_csv(raw_path, separator="\t")
        clr_path = clr_outputs['clr_wide_N_D']
        df_clr = pl.read_csv(clr_path, separator="\t")
        
        # --- FIX: Robust Metadata Reading ---
        # Increase schema inference length and handle common NA values
        df_meta = pl.read_csv(
            input_metadata, 
            separator="\t", 
            infer_schema_length=10000, 
            null_values=["NA", "nan", "NaN", "null", ""]
        )
        
        # Ensure Sample column exists (respect metadata_id_col or fallback to #SampleID)
        meta_id_col = getattr(args, 'metadata_id_col', '#SampleID')
        if 'Sample' not in df_meta.columns:
            if meta_id_col in df_meta.columns:
                logger.info(f"Renaming metadata column '{meta_id_col}' to 'Sample' for compatibility.")
                df_meta = df_meta.rename({meta_id_col: 'Sample'})
            elif '#SampleID' in df_meta.columns:
                logger.info("Renaming metadata column '#SampleID' to 'Sample' for compatibility.")
                df_meta = df_meta.rename({'#SampleID': 'Sample'})
            
        logger.info("Normalization complete.")
    except Exception as e:
        logger.error(f"Normalization failed: {e}")
        sys.exit(1)

    # --- STEP 2: DIVERSITY & ORDINATION ---
    logger.info("Step 2: Calculating Diversity & Ordination...")
    div_dir = output_dir / "diversity"
    div_dir.mkdir(exist_ok=True)
    
    # 2a. Alpha Diversity
    if args.group_col in df_meta.columns:
        logger.info("  -> Calculating Alpha Diversity...")
        alpha_res = calculate_alpha_diversity(
            df_raw, 'Sample', metrics=['observed_features', 'shannon', 'pielou_e', 'simpson']
        )
        alpha_res.write_csv(div_dir / "alpha_diversity.tsv", separator="\t")
        
        plot_alpha_diversity(
            alpha_res, df_meta, 'Sample', args.group_col, output_dir=div_dir,
            formats=plot_formats
        )

    # 2b. Beta Diversity
    logger.info("  -> Calculating Beta Diversity (Aitchison)...")
    dm_aitchison = calculate_beta_diversity(df_clr, 'Sample', 'aitchison')
    
    # 2c. Ordination
    logger.info("  -> Running Ordination...")
    scores_pca, loadings_pca, _ = run_pca(df_clr, 'Sample')
    scores_tsne = run_tsne(
        df_clr.drop("Sample").to_numpy(), 
        df_clr["Sample"].to_list(), 
        perplexity=args.tsne_perplexity
    )
    
    scores_pca.write_csv(div_dir / "pca_scores.tsv", separator="\t")
    scores_tsne.write_csv(div_dir / "tsne_scores.tsv", separator="\t")
    
    if args.group_col in df_meta.columns:
        plot_ordination(
            scores_pca, df_meta, 'Sample', args.group_col, 
            df_loadings=loadings_pca,
            title="PCA Biplot (Aitchison)", output_dir=div_dir, base_name="pca_biplot",
            formats=plot_formats
        )
        plot_ordination(
            scores_tsne, df_meta, 'Sample', args.group_col, 
            x_col="tSNE1", y_col="tSNE2",
            title="t-SNE", output_dir=div_dir, base_name="tsne_plot",
            formats=plot_formats
        )
        
        logger.info(f"  -> Running PERMANOVA ({args.group_col})...")
        perm_res = permanova_test(dm_aitchison, df_meta, 'Sample', f"~{args.group_col}")
        with open(div_dir / "permanova_results.txt", "w") as f:
            f.write(str(perm_res))

    gc.collect()

    # --- STEP 3: STATISTICAL TESTING ---
    if args.run_stats and args.group_col in df_meta.columns:
        logger.info(f"Step 3: Statistical Testing (Group: {args.group_col})...")
        stats_dir = output_dir / "statistics"
        stats_dir.mkdir(exist_ok=True)
        
        matched_meta = df_meta.filter(pl.col('Sample').is_in(df_clr.get_column('Sample').to_list()))
        groups = matched_meta.get_column(args.group_col).drop_nulls().unique().sort().to_list()
        n_groups = len(groups)
        stats_res = None
        
        if n_groups == 2:
            logger.info(f"  -> 2 Groups detected. Running Mann-Whitney U...")
            stats_res = mann_whitney_u_test(
                df_clr, df_meta, 'Sample', 'Feature', args.group_col, 'Abundance',
                group_1=str(groups[0]), group_2=str(groups[1])
            )
        elif n_groups > 2:
            logger.info(f"  -> {n_groups} Groups detected. Running Kruskal-Wallis...")
            stats_res = kruskal_wallis_test(
                df_clr, df_meta, 'Sample', 'Feature', args.group_col, 'Abundance'
            )

        if stats_res is not None:
            stats_res = stats_res.with_columns(
                fdr_correction(stats_res['p_value']).alias("q_value")
            )
            stats_res.write_csv(stats_dir / "differential_abundance_results.tsv", separator="\t")
            
            plot_volcano(stats_res, p_val_col="q_value", output_dir=stats_dir, formats=plot_formats)
            
            # FIX: Provide a larger candidate pool (top 500) so visualizations.py 
            # can apply the diversity filter effectively.
            candidates = stats_res.filter(pl.col("q_value") < 0.05)
            
            # Fallback: If few significant features, take top 500 by q-value anyway
            if candidates.height < 50:
                 candidates = stats_res.sort("q_value")

            top_feats = candidates["Feature"].to_list()

            if top_feats:
                plot_heatmap(
                    df_clr, df_meta, 'Sample', args.group_col, 
                    feature_list=top_feats, 
                    top_n_features=50, 
                    output_dir=stats_dir, base_name="heatmap_significant",
                    formats=plot_formats)

    gc.collect()

    # --- STEP 4: MACHINE LEARNING ---
    if args.run_ml and args.target_col in df_meta.columns:
        logger.info(f"Step 4: Machine Learning (Target: {args.target_col})...")
        ml_dir = output_dir / "machine_learning"
        ml_dir.mkdir(exist_ok=True)

        ml_min_prevalence = getattr(args, "ml_min_prevalence", 0.1)
        ml_min_variance = getattr(args, "ml_min_variance", 0.0)
        ml_max_features = getattr(args, "ml_max_features", 2000)
        ml_screen = getattr(args, "ml_screen", "unsupervised")
        boruta_max_iter = getattr(args, "boruta_max_iter", 100)
        n_jobs = getattr(args, "n_jobs", -1)

        if ml_screen == "supervised":
            # Unsupervised prevalence/variance cleanup first; supervised top-K screening
            # runs strictly inside a Pipeline with nested CV to prevent data leakage.
            df_ml, kept_feats = unsupervised_feature_prefilter(
                df_clr,
                sample_id_col="Sample",
                df_wide_N_D_raw=df_raw,
                min_prevalence=ml_min_prevalence,
                min_variance=ml_min_variance,
                max_features=None,
            )
            logger.info(
                f"  -> Running supervised nested-CV Pipeline on {len(kept_feats)} "
                f"unsupervised-filtered features (max_features={ml_max_features})."
            )
            rf_res, cv_summary = run_supervised_cv_pipeline(
                df_ml,
                df_meta,
                'Sample',
                args.target_col,
                analysis_type=args.ml_type,
                max_features=ml_max_features,
                n_jobs=n_jobs,
            )
            with open(ml_dir / "supervised_cv_summary.json", "w", encoding="utf-8") as fh:
                json.dump(cv_summary, fh, indent=2)
        else:
            # Default: purely unsupervised pre-filter (no target/group leakage and safe
            # when --group-col != --target-col).
            df_ml, kept_feats = unsupervised_feature_prefilter(
                df_clr,
                sample_id_col="Sample",
                df_wide_N_D_raw=df_raw,
                min_prevalence=ml_min_prevalence,
                min_variance=ml_min_variance,
                max_features=ml_max_features,
            )
            logger.info(
                f"  -> Training ML model using {len(kept_feats)} unsupervised-filtered features."
            )
            rf_res = run_random_forest(
                df_ml,
                df_meta,
                'Sample',
                args.target_col,
                analysis_type=args.ml_type,
                n_jobs=n_jobs,
            )
        
        rf_res.write_csv(ml_dir / "random_forest_importance.tsv", separator="\t")
        
        plot_feature_importance(rf_res, output_dir=ml_dir, base_name="rf_importance", formats=plot_formats)
        
        # FIX: Remove limit. Send full importance list for diversity filtering.
        top_ml_feats = rf_res["Feature"].to_list()
        
        if top_ml_feats and args.group_col in df_meta.columns:
            plot_heatmap(
                df_clr, df_meta, 'Sample', args.group_col,
                feature_list=top_ml_feats, 
                top_n_features=20, 
                output_dir=ml_dir, base_name="heatmap_ml_top20",
                formats=plot_formats)

        if args.ml_type == 'regression':
            lasso_res = run_lasso_cv(
                df_ml, df_meta, 'Sample', args.target_col, n_jobs=n_jobs
            )
            lasso_res.write_csv(ml_dir / "lasso_coefficients.tsv", separator="\t")
            if not lasso_res.is_empty():
                plot_feature_importance(lasso_res, title="Lasso Coefficients", 
                                        output_dir=ml_dir, base_name="lasso_importance", formats=plot_formats)
            else:
                logger.warning("LassoCV returned 0 non-zero coefficients; skipping lasso_importance plot.")
                                    
        if args.ml_type == 'classification':
            boruta_res = run_boruta(
                df_ml,
                df_meta,
                'Sample',
                args.target_col,
                max_depth=5,
                max_iter=boruta_max_iter,
                n_jobs=n_jobs,
            )
            boruta_res.write_csv(ml_dir / "boruta_selection.tsv", separator="\t")

    # --- STEP 5: EXPORTS & OFFLINE REPORT ---
    if getattr(args, "export_r", False):
        logger.info("Step 5a: Exporting R/phyloseq bundle...")
        export_for_r_phyloseq(
            df_raw, df_clr, df_meta, output_dir, sample_id_col="Sample"
        )

    if getattr(args, "export_mqc", False):
        logger.info("Step 5b: Exporting MultiQC custom-content tables...")
        export_multiqc_tables(output_dir)

    if getattr(args, "generate_report", True):
        logger.info("Step 5c: Generating offline Stage 2 HTML report...")
        generate_stage2_html_report(
            output_dir=output_dir,
            group_col=args.group_col,
            target_col=args.target_col if args.run_ml else None,
            ml_type=args.ml_type if args.run_ml else None,
            n_samples=df_clr.height,
            n_features=max(0, len(df_clr.columns) - 1),
        )

    logger.info("Stage 2 Pipeline Completed Successfully.")