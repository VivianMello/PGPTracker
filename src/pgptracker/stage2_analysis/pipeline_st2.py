# src/pgptracker/stage2_analysis/pipeline_st2.py

import argparse
import json
import sys
import gc
from pathlib import Path
import polars as pl
import logging

# Import internal modules (Assuming installed via package)
from pgptracker.stage2_analysis.clr_normalize import apply_clr, read_wide_numeric_tsv
from pgptracker.utils.validator import count_leading_comment_rows
from pgptracker.stage2_analysis.diversity import (
calculate_alpha_diversity, calculate_beta_diversity, permanova_test)
from pgptracker.stage2_analysis.ordination import run_pca, run_tsne
from pgptracker.stage2_analysis.statistics import (
    kruskal_wallis_test, mann_whitney_u_test, fdr_correction)
from pgptracker.stage2_analysis.clustering_ML import (
    run_random_forest, run_lasso_cv, run_boruta,
    unsupervised_feature_prefilter, run_supervised_cv_pipeline,
    evaluate_cv_metrics, inspect_classification_classes, _prepare_ml_data)
from pgptracker.stage2_analysis.visualizations import (
    plot_ordination, plot_alpha_diversity, plot_feature_importance,
    plot_boruta_selection, plot_volcano, plot_heatmap,
    plot_taxonomic_contribution)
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
    
    # Setup formats (default vector-safe PDF, SVG, and 300 DPI PNG; CLI --plot-formats overrides)
    plot_formats = (
        args.plot_formats
        if hasattr(args, 'plot_formats') and args.plot_formats
        else ['pdf', 'svg', 'png']
    )
    run_plots = bool(getattr(args, "run_plots", True))

    if not input_table.exists() or not input_metadata.exists():
        logger.error(f"Input files not found: {input_table} or {input_metadata}")
        sys.exit(1)

    # --- STEP 1: NORMALIZATION (CLR) ---
    clr_method = getattr(args, "clr_method", "multiplicative")
    logger.info(f"Step 1: Applying CLR Normalization ({clr_method}) on {input_table.name}...")
    try:
        clr_outputs = apply_clr(
            input_path=input_table,
            input_format=args.input_format,
            output_dir=output_dir / "normalization",
            base_name="data",
            wide_orientation=args.orientation,
            wide_id_col=args.feature_col_name,
            keep_feature_cols_separate=True,
            clr_method=clr_method,
        )
        raw_path = clr_outputs['raw_wide_N_D']
        df_raw = read_wide_numeric_tsv(raw_path, id_col="Sample")
        clr_path = clr_outputs['clr_wide_N_D']
        df_clr = read_wide_numeric_tsv(clr_path, id_col="Sample")
        
        # --- FIX: Robust Metadata Reading ---
        # Force String dtype for sample ID columns so leading-zero numeric IDs survive joins.
        meta_id_col = getattr(args, 'metadata_id_col', '#SampleID')
        meta_skip_rows = count_leading_comment_rows(input_metadata)
        meta_header = pl.read_csv(
            input_metadata,
            separator="\t",
            skip_rows=meta_skip_rows,
            comment_prefix=None,
            n_rows=0,
        ).columns
        meta_overrides = {
            col: pl.String
            for col in (meta_id_col, "Sample", "#SampleID")
            if col in meta_header
        }
        df_meta = pl.read_csv(
            input_metadata,
            separator="\t",
            skip_rows=meta_skip_rows,
            comment_prefix=None,
            infer_schema_length=None,
            null_values=["NA", "nan", "NaN", "null", ""],
            try_parse_dates=False,
            schema_overrides=meta_overrides or None,
        )
        
        # Ensure Sample column exists (respect metadata_id_col or fallback to #SampleID)
        if 'Sample' not in df_meta.columns:
            if meta_id_col in df_meta.columns:
                logger.info(f"Renaming metadata column '{meta_id_col}' to 'Sample' for compatibility.")
                df_meta = df_meta.rename({meta_id_col: 'Sample'})
            elif '#SampleID' in df_meta.columns:
                logger.info("Renaming metadata column '#SampleID' to 'Sample' for compatibility.")
                df_meta = df_meta.rename({'#SampleID': 'Sample'})
        if 'Sample' in df_meta.columns:
            df_meta = df_meta.with_columns(pl.col('Sample').cast(pl.String))
            dup_meta = (
                df_meta.drop_nulls(subset=['Sample'])
                .group_by('Sample')
                .len()
                .filter(pl.col('len') > 1)
            )
            if dup_meta.height > 0:
                examples = dup_meta.sort('Sample').get_column('Sample').head(5).to_list()
                raise ValueError(
                    f"Duplicate sample IDs detected in metadata column 'Sample' "
                    f"({dup_meta.height} duplicated ID(s), examples: {examples})."
                )
            
        logger.info("Normalization complete.")
    except Exception as e:
        logger.error(f"Normalization failed: {e}")
        sys.exit(1)

    if args.group_col not in df_meta.columns:
        raise ValueError(
            f"Metadata is missing required --group-col '{args.group_col}'. "
            f"Available columns: {list(df_meta.columns)}."
        )

    # --- OPTIONAL: GROUP SIZE FILTERING (--min-group-size) ---
    min_group_size = int(getattr(args, "min_group_size", 1))
    if min_group_size < 1:
        raise ValueError(f"--min-group-size must be >= 1, got {min_group_size}.")
    dropped_groups_info: dict[str, int] = {}
    if min_group_size > 1 and args.group_col in df_meta.columns:
        analysis_samples = df_clr.get_column("Sample").to_list()
        matched_meta = df_meta.filter(pl.col("Sample").is_in(analysis_samples))
        grp_counts_df = (
            matched_meta
            .drop_nulls(subset=[args.group_col])
            .group_by(args.group_col)
            .len()
        )
        small_grps_df = grp_counts_df.filter(pl.col("len") < min_group_size).sort(args.group_col)
        if small_grps_df.height > 0:
            dropped_groups_info = {
                str(row[args.group_col]): int(row["len"])
                for row in small_grps_df.iter_rows(named=True)
            }
            kept_grps = (
                grp_counts_df
                .filter(pl.col("len") >= min_group_size)
                .get_column(args.group_col)
                .to_list()
            )
            logger.warning(
                "Dropping group(s) with < %d sample(s) from '%s' before PERMANOVA/KW/RF/Boruta: %s",
                min_group_size,
                args.group_col,
                dropped_groups_info,
            )
            df_meta = df_meta.filter(pl.col(args.group_col).is_in(kept_grps))
            kept_samples = set(df_meta.get_column("Sample").to_list())
            df_clr = df_clr.filter(pl.col("Sample").is_in(kept_samples))
            df_raw = df_raw.filter(pl.col("Sample").is_in(kept_samples))
            if len(kept_grps) == 0 or df_clr.height < 2:
                raise ValueError(
                    f"--min-group-size {min_group_size} left {df_clr.height} sample(s) "
                    f"across {len(kept_grps)} group(s) in '{args.group_col}'. "
                    "Lower --min-group-size or check metadata group counts."
                )
            logger.info(
                "Retained %d sample(s) across %d group(s) after --min-group-size %d filtering.",
                df_clr.height,
                len(kept_grps),
                min_group_size,
            )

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
        if run_plots:
            plot_alpha_diversity(
                alpha_res, df_meta, 'Sample', args.group_col, output_dir=div_dir,
                formats=plot_formats
            )

    # 2b. Beta Diversity
    logger.info("  -> Calculating Beta Diversity (Aitchison)...")
    dm_aitchison = calculate_beta_diversity(df_clr, 'Sample', 'aitchison')
    
    # 2c. Ordination
    logger.info("  -> Running Ordination...")
    scores_pca, loadings_pca, pca_model = run_pca(df_clr, 'Sample')
    pca_var_explained = getattr(pca_model, "explained_variance_ratio_", None)
    scores_tsne = run_tsne(
        df_clr.drop("Sample").to_numpy(), 
        df_clr["Sample"].to_list(), 
        perplexity=args.tsne_perplexity
    )
    
    scores_pca.write_csv(div_dir / "pca_scores.tsv", separator="\t")
    if loadings_pca is not None:
        loadings_pca.write_csv(div_dir / "pca_loadings.tsv", separator="\t")
    if pca_var_explained is not None:
        pl.DataFrame({
            "PC": [f"PC{i + 1}" for i in range(len(pca_var_explained))],
            "explained_variance_ratio": [float(v) for v in pca_var_explained],
        }).write_csv(div_dir / "pca_variance.tsv", separator="\t")
    scores_tsne.write_csv(div_dir / "tsne_scores.tsv", separator="\t")
    
    if args.group_col in df_meta.columns:
        logger.info(f"  -> Running PERMANOVA ({args.group_col})...")
        perm_seed = getattr(args, "seed", 42)
        perm_res = permanova_test(
            dm_aitchison, df_meta, 'Sample', f"~{args.group_col}", seed=perm_seed
        )
        with open(div_dir / "permanova_results.txt", "w") as f:
            f.write(str(perm_res))

        if run_plots:
            plot_ordination(
                scores_pca, df_meta, 'Sample', args.group_col, 
                df_loadings=loadings_pca,
                title="PCA Biplot (Aitchison)", output_dir=div_dir, base_name="pca_biplot",
                formats=plot_formats,
                variance_explained=pca_var_explained,
                permanova_res=perm_res,
            )
            plot_ordination(
                scores_tsne, df_meta, 'Sample', args.group_col, 
                x_col="tSNE1", y_col="tSNE2",
                title="t-SNE Ordination", output_dir=div_dir, base_name="tsne_plot",
                formats=plot_formats,
                permanova_res=perm_res,
            )

    # 2d. Taxonomic contribution stacked barplot (only written for stratified Taxon|PGPT tables)
    if run_plots:
        plot_taxonomic_contribution(
            df_raw,
            sample_col="Sample",
            output_dir=div_dir,
            base_name="taxonomic_contribution",
            formats=plot_formats,
        )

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
            if run_plots:
                plot_volcano(stats_res, p_val_col="q_value", output_dir=stats_dir, formats=plot_formats)
            
            # Provide a larger candidate pool so visualizations.py can apply the
            # diversity filter, while labeling plots accurately when 0 pass FDR.
            sig_candidates = stats_res.filter(pl.col("q_value") < 0.05)
            n_sig_fdr = sig_candidates.height

            if n_sig_fdr == 0:
                candidates = stats_res.sort("p_value", nulls_last=True)
                heatmap_title = (
                    "Top {n} Features by Nominal p-value (0 passed FDR q < 0.05)\n"
                    "CLR-Normalized Abundance"
                )
            elif n_sig_fdr < 50:
                candidates = stats_res.sort("q_value", nulls_last=True)
                heatmap_title = (
                    f"Top {{n}} Features by FDR q-value ({n_sig_fdr} passed FDR q < 0.05)\n"
                    "CLR-Normalized Abundance"
                )
            else:
                candidates = sig_candidates.sort("q_value", nulls_last=True)
                heatmap_title = (
                    "Top {n} Significant Features (FDR q < 0.05, Diversity Filtered)\n"
                    "CLR-Normalized Abundance"
                )

            top_feats = candidates["Feature"].to_list()

            if run_plots and top_feats:
                plot_heatmap(
                    df_clr, df_meta, 'Sample', args.group_col, 
                    feature_list=top_feats, 
                    top_n_features=50, 
                    output_dir=stats_dir, base_name="heatmap_significant",
                    formats=plot_formats,
                    title=heatmap_title,
                    n_significant_fdr=n_sig_fdr)

    gc.collect()

    # --- STEP 4: MACHINE LEARNING ---
    if args.run_ml and args.target_col in df_meta.columns:
        logger.info(f"Step 4: Machine Learning (Target: {args.target_col})...")
        ml_dir = output_dir / "machine_learning"
        ml_dir.mkdir(exist_ok=True)

        ml_min_prevalence = getattr(args, "ml_min_prevalence", 0.1)
        ml_min_variance = getattr(args, "ml_min_variance", 0.0)
        ml_max_features = getattr(args, "ml_max_features", 2000)
        lasso_max_features = getattr(args, "lasso_max_features", None)
        ml_screen = getattr(args, "ml_screen", "unsupervised")
        boruta_max_depth = int(getattr(args, "boruta_max_depth", 5))
        if boruta_max_depth < 1:
            raise ValueError(
                f"--boruta-max-depth must be a positive integer (>= 1), got {boruta_max_depth}."
            )
        boruta_max_iter = getattr(args, "boruta_max_iter", 100)
        n_jobs = getattr(args, "n_jobs", -1)

        # Inspect classification class counts upfront to warn on singleton/insufficient classes
        singleton_classes_detected: dict[str, int] = {}
        skip_classification_ml = False
        if args.ml_type == "classification":
            _, y_check, _, tmap_check = _prepare_ml_data(
                df_clr, df_meta, "Sample", args.target_col, "classification"
            )
            all_cls_counts, rare_cls_counts = inspect_classification_classes(
                y_check, tmap_check, min_samples_per_class=2
            )
            singleton_classes_detected = rare_cls_counts
            if rare_cls_counts:
                logger.warning(
                    "Target '%s' contains singleton/insufficient class(es) with < 2 samples: %s "
                    "(all class counts: %s). Stratified CV will exclude these classes.",
                    args.target_col,
                    rare_cls_counts,
                    all_cls_counts,
                )
            if len(all_cls_counts) < 2:
                logger.warning(
                    "Target '%s' has fewer than 2 distinct classes (%s); skipping classification ML.",
                    args.target_col,
                    all_cls_counts,
                )
                skip_classification_ml = True

        if not skip_classification_ml:
            # 4a. Unsupervised prevalence/variance cleanup first (no target leakage, no top-K cap).
            df_ml_base, base_feats = unsupervised_feature_prefilter(
                df_clr,
                sample_id_col="Sample",
                df_wide_N_D_raw=df_raw,
                min_prevalence=ml_min_prevalence,
                min_variance=ml_min_variance,
                max_features=None,
            )

            # 4b. Apply variance-ranked cap (`ml_max_features`) specifically for tree-based
            # models (unsupervised RF and Boruta) consistently across screening modes.
            df_ml_tree, tree_feats = unsupervised_feature_prefilter(
                df_ml_base,
                sample_id_col="Sample",
                df_wide_N_D_raw=None,
                min_prevalence=0.0,
                min_variance=0.0,
                max_features=ml_max_features,
            )

            if ml_screen == "supervised":
                # Supervised top-K screening runs strictly inside a Pipeline with nested CV
                # over all prevalence/variance-filtered features to prevent data leakage.
                logger.info(
                    f"  -> Running supervised nested-CV Pipeline on {len(base_feats)} "
                    f"unsupervised-filtered features (max_features={ml_max_features})."
                )
                rf_res, cv_summary = run_supervised_cv_pipeline(
                    df_ml_base,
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
                # Default: purely unsupervised pre-filter (safe when --group-col != --target-col).
                logger.info(
                    f"  -> Training Random Forest using {len(tree_feats)} unsupervised-filtered features."
                )
                rf_res = run_random_forest(
                    df_ml_tree,
                    df_meta,
                    'Sample',
                    args.target_col,
                    analysis_type=args.ml_type,
                    n_jobs=n_jobs,
                )

            # 4c. Out-of-fold CV generalization metrics (leak-free)
            cv_input_df = df_ml_base if ml_screen == "supervised" else df_ml_tree
            cv_metrics = evaluate_cv_metrics(
                cv_input_df,
                df_meta,
                'Sample',
                args.target_col,
                analysis_type=args.ml_type,
                n_jobs=n_jobs,
                ml_screen=ml_screen,
                max_features=ml_max_features if ml_screen == "supervised" else None,
            )
            with open(ml_dir / "cv_metrics.json", "w", encoding="utf-8") as fh:
                json.dump(cv_metrics, fh, indent=2)

            rf_res.write_csv(ml_dir / "random_forest_importance.tsv", separator="\t")

            if run_plots:
                plot_feature_importance(rf_res, output_dir=ml_dir, base_name="rf_importance", formats=plot_formats)

            # Send full importance list for diversity filtering.
            top_ml_feats = rf_res["Feature"].to_list()

            if run_plots and top_ml_feats and args.group_col in df_meta.columns:
                plot_heatmap(
                    df_clr, df_meta, 'Sample', args.group_col,
                    feature_list=top_ml_feats, 
                    top_n_features=20, 
                    output_dir=ml_dir, base_name="heatmap_ml_top20",
                    formats=plot_formats,
                    title="Top {n} ML-Ranked Features (Diversity Filtered)\nCLR-Normalized Abundance")

            lasso_input_count = None
            if args.ml_type == 'regression':
                # Keep LassoCV on all prevalence/variance-filtered features by default;
                # only cap if the user explicitly requested --lasso-max-features.
                if lasso_max_features is not None and lasso_max_features > 0:
                    df_ml_lasso, lasso_feats = unsupervised_feature_prefilter(
                        df_ml_base,
                        sample_id_col="Sample",
                        df_wide_N_D_raw=None,
                        min_prevalence=0.0,
                        min_variance=0.0,
                        max_features=lasso_max_features,
                    )
                else:
                    df_ml_lasso, lasso_feats = df_ml_base, base_feats

                lasso_input_count = len(lasso_feats)
                logger.info(
                    f"  -> Running LassoCV on {lasso_input_count} features "
                    f"(lasso_max_features={lasso_max_features})."
                )
                lasso_res = run_lasso_cv(
                    df_ml_lasso, df_meta, 'Sample', args.target_col, n_jobs=n_jobs
                )
                lasso_res.write_csv(ml_dir / "lasso_coefficients.tsv", separator="\t")
                if run_plots and not lasso_res.is_empty():
                    plot_feature_importance(lasso_res, title="Lasso Coefficients", 
                                            output_dir=ml_dir, base_name="lasso_importance", formats=plot_formats)
                elif lasso_res.is_empty():
                    logger.warning("LassoCV returned 0 non-zero coefficients; skipping lasso_importance plot.")

            boruta_input_count = None
            if args.ml_type == 'classification':
                boruta_input_count = len(tree_feats)
                logger.info(
                    f"  -> Running Boruta on {boruta_input_count} features "
                    f"(max_depth={boruta_max_depth}, max_iter={boruta_max_iter})."
                )
                boruta_res = run_boruta(
                    df_ml_tree,
                    df_meta,
                    'Sample',
                    args.target_col,
                    max_depth=boruta_max_depth,
                    max_iter=boruta_max_iter,
                    n_jobs=n_jobs,
                )
                boruta_res.write_csv(ml_dir / "boruta_selection.tsv", separator="\t")
                if run_plots:
                    plot_boruta_selection(
                        boruta_res,
                        rf_df=rf_res,
                        output_dir=ml_dir,
                        base_name="boruta_importance",
                        formats=plot_formats,
                    )

            ml_run_metadata = {
                "clr_method": clr_method,
                "ml_type": args.ml_type,
                "target_col": args.target_col,
                "ml_screen": ml_screen,
                "ml_min_prevalence": ml_min_prevalence,
                "ml_min_variance": ml_min_variance,
                "ml_max_features": ml_max_features,
                "lasso_max_features": lasso_max_features,
                "n_input_features": max(0, len(df_clr.columns) - 1),
                "n_prefiltered_features": len(base_feats),
                "n_rf_input_features": len(base_feats) if ml_screen == "supervised" else len(tree_feats),
                "n_lasso_input_features": lasso_input_count,
                "n_boruta_input_features": boruta_input_count,
                "boruta_max_depth": boruta_max_depth,
                "boruta_max_iter": boruta_max_iter,
                "n_jobs": n_jobs,
                "min_group_size": min_group_size,
                "dropped_groups_prefilter": dropped_groups_info,
                "singleton_classes_detected": singleton_classes_detected,
                "cv_metrics_summary": {
                    "status": cv_metrics.get("status"),
                    "n_splits_used": cv_metrics.get("n_splits_used"),
                    "dropped_singleton_classes": cv_metrics.get("dropped_singleton_classes", {}),
                    "metrics": cv_metrics.get("metrics", {}),
                },
            }
            with open(ml_dir / "ml_run_metadata.json", "w", encoding="utf-8") as fh:
                json.dump(ml_run_metadata, fh, indent=2)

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