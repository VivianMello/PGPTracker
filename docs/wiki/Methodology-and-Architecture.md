# Methodology and Architecture

This page describes the computational design and mathematical definitions implemented in PGPTracker v1.6.0.

## 1. Stage 1: Processing and Functional Inference

### 1.1 Pure-Python `.qza` Extraction (`src/pgptracker/utils/qza_io.py`)

`.qza` archives are ZIP containers. `qza_io.py` validates archive paths, rejects Unix symlink entries (`0o120000`), and extracts sequences, BIOM tables, and classifier artifacts without importing QIIME 2.

### 1.2 QIIME2-Free Native Taxonomy (`src/pgptracker/taxonomy/native_nb.py`)

The default `--classifier-backend native` implements a clean-room `HashingVectorizer` + `MultinomialNB` classifier matching `q2-feature-classifier` semantics:

- On first use of a `.qza` classifier, an allowlisted `NumpyUnpickler` extracts model weights (rejecting unsafe globals such as `builtins.getattr`), strips unused `feature_count_` arrays, and stores weight matrices as memory-mapped files in the user cache directory.
- Inference streams query reads in bounded batches (`DEFAULT_MAX_BATCH_READS = 256`, `DEFAULT_MAX_BATCH_BUFFER_BYTES = 64 MiB`), respects BLAS/OpenMP limits via `threadpoolctl`, and closes memmaps deterministically via context managers.
- Supports `--read-orientation {auto,same,reverse-complement,both}` and `--confidence` (`[0, 1]` or `disable`, default `0.7`).
- Emits a warning if nearby `dataset_audit_report.json` hints conflict with `--classifier-preset` (for example V3-V4 reads paired with `v4`).

### 1.3 Dual-Domain Functional Inference (`src/pgptracker/inference/`)

The default `phylo16s_epang_pic` backend implements the `FunctionalInferenceBackend` contract without PICRUSt2 runtime dependencies:

1. **External reference verification (`manifest.py`, `db_builder.py`):** Verifies presence, byte size, and SHA-256 digests of every file listed in `db_manifest.json` (`bacteria`: 26,868 tips, 1,578 alignment columns, 1,529 HMM match states, 13,793 KOs; `archaea`: 1,002 tips, 1,508 alignment columns, 1,474 HMM match states, 6,297 KOs; sorted union: 14,106 KOs).
2. **Alignment (`hmmalign_runner.py`):** Runs `hmmalign` in chunks (`--epa-chunk-size`, default `2000`) and removes queries below `--min-align` (default `0.8`).
3. **Phylogenetic placement (`epa_placement.py`):** Runs `epa-ng` on active alignment columns and grafts placements into Newick trees using `gappa examine graft`. In `dual_bac_arc` mode, each ASV is evaluated against bacterial and archaeal references and routed to its best domain placement.
4. **In-process NSTI and PIC HSP (`hsp_native.py`):**
   - **NSTI (Nearest Sequenced Taxon Index):** Computed strictly on **raw** phylogenetic edge lengths.
   - **Weighted PIC HSP:** Applies `min_edge_length = 1e-5` exclusively to edges with length `<= 0.0`, leaving raw edge lengths unchanged for NSTI.
   - **Streaming KO prediction:** Processes trait columns in chunks (`--hsp-chunk-size`, default `256`) under a `psutil`-based RAM budget (`--ram-budget-gb`, default 75% of available memory).
   - **Zero marker copy guard:** If predicted `marker_copies == 0`, logs a warning without coercing `0` to `1`.
5. **Provenance (`provenance.py`):** Writes `provenance.json` with backend version, manifest SHA-256, parameters, seed, ASV funnel counts, and step timings.

### 1.4 Organelle Filtering (`src/pgptracker/stage1_processing/organelle_filter.py`)

By default, taxonomy classification executes before copy-number normalization so that organellar and non-prokaryotic ASVs (`Mitochondria`, `Chloroplast`, `Eukaryota`) are excluded from both unstratified and stratified outputs. Pass `--keep-organelles` to disable filtering.

### 1.5 Copy-Number Normalization and NSTI Filtering (`gen_ko_abun.py`)

Retained ASVs with `metadata_NSTI <= --max-nsti` (default `1.7`) are divided by predicted 16S rRNA copy number and multiplied by predicted KO profiles using chunked BLAS accumulation.

### 1.6 PLaBAse Mapping and ASV-Level Stratification

- **Unstratified (`unstrat_pgpt.py`):** Joins predicted KO abundances against the bundled `src/pgptracker/databases/pathways_plabase.txt` table and aggregates deduplicated `(KO, Lv*)` pairs across `Lv1` to `Lv5` (43 categories at `Lv3`).
- **Stratified (`strat_pgpt.py`):** Computes ASV-level functional contributions (multiplying each ASV's normalized abundance by its own KO vector) **before** aggregating by taxonomic rank. With `--keep-unclassified`, null-taxonomy ASVs are preserved as `Unclassified_<tax_level>` so total functional mass equals the unstratified table (`max_abs_error <= 1e-6`).

## 2. Stage 2: Compositional Analysis and Machine Learning

### 2.1 CLR and rCLR Normalization (`clr_normalize.py`)

- **Multiplicative CLR (default):** Applies multiplicative zero replacement on positive compositions before taking the log-ratio relative to the sample geometric mean.
- **Robust CLR (`--clr-method rclr`):** Computes the log-ratio across strictly positive entries per sample, leaving zeros unobserved without pseudocount inflation.
- Both modes preserve row sums near `0.0` (verified by `scripts/bench/audit_oracle.py`).

### 2.2 Alpha/Beta Diversity and Deterministic PERMANOVA (`diversity.py`, `ordination.py`)

- **Alpha diversity:** `observed_features`, `shannon` (`log2`, bits), `pielou_e` (`None` when `S < 2`), and `simpson` (`None` on all-zero or non-finite rows). Outputs use explicit `pl.Float64` schemas to prevent integer truncation on `n >= 100` datasets.
- **Beta diversity & ordination:** Euclidean distance on CLR matrix (Aitchison distance), PCA (`pca_scores.tsv`, `pca_loadings.tsv`, `pca_variance.tsv`), and t-SNE (`--tsne-perplexity`, default `30.0`, automatic `init="random"` fallback when `n_features < 2`).
- **PERMANOVA:** Single-threaded deterministic Anderson (2001) NumPy implementation seeded with `np.random.default_rng(seed)` (eliminates OpenMP reduction-order jitter on tie-heavy matrices).

### 2.3 Differential Abundance (`statistics.py`)

Kruskal-Wallis (3+ groups) or Mann-Whitney U (2 groups) with Benjamini-Hochberg FDR (`q_value`), plus effect sizes (`epsilon_sq` for KW, `cliffs_delta` for MWU). Singleton groups can be filtered upfront with `--min-group-size`.

### 2.4 Leak-Free Machine Learning (`clustering_ML.py`)

- **Screening:** Unsupervised prevalence (`--ml-min-prevalence 0.1`) and variance (`--ml-min-variance 0.0`) pre-filter by default, or nested-CV supervised screening (`--ml-screen supervised`).
- **Cross-validation:** Repeated 5x5 CV (`RepeatedStratifiedKFold` for classification, `RepeatedKFold` for regression) with deterministic sample-ID row sorting and automatic `n_splits` downscaling for small classes. Reports mean metrics, `metrics_std`, and per-repeat metrics in `cv_metrics.json`.
- **Models:** Random Forest (`n_estimators=500`), Boruta feature selection (`--boruta-max-depth`, `--boruta-max-iter`), and LassoCV.

### 2.5 Reporting and Exports (`report_html.py`, `export_r.py`)

- **Offline HTML (`stage2_report.html`):** Base64-embedded figures with zero external HTTP(S) URLs.
- **MultiQC (`--export-mqc`):** Wide-format `pgptracker_alpha_diversity_mqc.tsv` and companion custom-content tables (`*_mqc.tsv`).
- **R `phyloseq` (`--export-r`):** Aligned `otu_table.tsv`, `tax_table.tsv`, `sample_data.tsv`, `clr_table.tsv`, and loader script under `exports/r_phyloseq/` without requiring `rpy2`.
