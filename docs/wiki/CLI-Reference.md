# CLI Reference

Every subcommand (except `setup`, `gui`, and `-i`) accepts `--profile {production,debug,minimal}` (bare `--profile` defaults to `production`) to write `profile_report_*.tsv` and `profile_report_*.txt` via `psutil`.

Top-level options:

- `pgptracker --version` prints the installed package version.
- `pgptracker -i` launches the guided interactive menu covering all 20 commands.

---

## `process` (Full Stage 1 Pipeline)

Runs validation, export, functional inference, native taxonomy classification, organelle filtering, copy-number normalization, merge, unstratified PGPT aggregation, and optional ASV-level stratification.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--rep-seqs PATH` | required | Input sequences (`.qza` or `.fna`/`.fasta`). |
| `--feature-table PATH` | required | Input feature table (`.qza` or `.biom`). |
| `-o, --output PATH` | `results` | Output directory. |
| `--classifier-qza PATH` | `None` | Custom classifier `.qza` (overrides `--classifier-preset`). |
| `--classifier-preset` | `v4` | Greengenes2 `2024.09` preset: `v4`, `full-length`, `v3-v4`, `v1-v3` (only `v4` and `full-length` have verified auto-download URLs). |
| `--classifier-backend` | `native` | `native` (QIIME2-free) or `qiime2` (legacy subprocess). |
| `--inference-backend` | `phylo16s_epang_pic` | `phylo16s_epang_pic` or `legacy_picrust2`. |
| `--db-dir PATH` | `$PGPTRACKER_DB_DIR` | External reference directory containing `db_manifest.json`. |
| `--domain-mode` | auto | `dual_bac_arc` (when archaea is in manifest) or `single_bacteria`. |
| `--min-align FLOAT` | `0.8` | Minimum fraction of query length aligned to reference HMM. |
| `--max-nsti FLOAT` | `1.7` | Maximum NSTI cutoff for retaining ASVs. |
| `--epa-chunk-size INT` | `2000` | Query chunk size for `hmmalign`/`epa-ng` placement. |
| `--hsp-chunk-size INT` | `256` | Trait column chunk size for native PIC HSP. |
| `--chunk-size INT` | `1000` | Gene family chunk size for `legacy_picrust2` only. |
| `--seed INT` | `100` | Deterministic seed recorded in provenance. |
| `--stratified` | `False` | Generate stratified Taxon x Function x Sample output. |
| `--keep-organelles` | `False` | Retain Mitochondria, Chloroplast, and Eukaryota ASVs (filtered by default). |
| `--keep-unclassified` | `False` | Retain null-taxonomy ASVs as `Unclassified_<tax_level>` during `--stratified`. |
| `-l, --tax-level` | `Genus` | `Kingdom`, `Phylum`, `Class`, `Order`, `Family`, `Genus`, `Species`. |
| `--pgpt-level` | `Lv3` | `Lv1`, `Lv2`, `Lv3`, `Lv4`, `Lv5`. |
| `-t, --threads INT` | auto | CPU thread count. |
| `--ram-budget-gb FLOAT` | `0.75 * avail` | Maximum RAM budget in GiB. |
| `--tmp-dir PATH` | `$TMPDIR` | Disk-backed temporary directory. |
| `--strict-tmp-disk` | `False` | Fail immediately if temp dir resolves to `tmpfs`/`ramfs`. |
| `--conda-env STR` | `None` | Optional Conda environment fallback if binaries are not on `PATH`. |
| `-i, --interactive` | `False` | Launch guided interactive mode. |

---

## `analysis` (Stage 2)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i, --input-table PATH` | required | Abundance table from Stage 1 (or external TSV). |
| `-m, --metadata PATH` | required | Sample metadata TSV. |
| `-o, --output-dir PATH` | `results_stage2` | Output directory. |
| `--group-col STR` | required | Metadata column for grouping, tests, and plots. |
| `--target-col STR` | `--group-col` | Metadata column predicted by ML models. |
| `--input-format` | `wide` | `wide`, `long`, `unstratified`, `stratified`. |
| `--orientation` | `D_N` | `D_N` (Features x Samples) or `N_D` (Samples x Features). |
| `--feature-col-name STR` | `Lv3` | Feature ID column name for wide `D_N` tables. |
| `--metadata-id-col STR` | `#SampleID` | Sample ID column in metadata. |
| `--clr-method` | `multiplicative` | `multiplicative` or `rclr` (robust CLR). |
| `--no-stats` | stats on | Skip Kruskal-Wallis / Mann-Whitney U tests. |
| `--no-ml` | ML on | Skip Random Forest, Boruta, and LassoCV. |
| `--ml-type` | `classification` | `classification` or `regression`. |
| `--ml-screen` | `unsupervised` | `unsupervised` pre-filter or `supervised` nested-CV Pipeline. |
| `--ml-min-prevalence FLOAT` | `0.1` | Minimum sample prevalence `[0, 1]` for pre-filter. |
| `--ml-min-variance FLOAT` | `0.0` | Minimum CLR variance threshold for pre-filter. |
| `--ml-max-features INT` | `2000` | Maximum features retained for RF/Boruta. |
| `--lasso-max-features INT` | `None` | Optional feature cap for LassoCV. |
| `--boruta-max-depth INT` | `5` | Maximum tree depth for Boruta RF (`>= 1`). |
| `--boruta-max-iter INT` | `100` | Maximum Boruta iterations. |
| `--n-jobs INT` | `-1` | Parallel worker jobs for ML models. |
| `--min-group-size INT` | `1` | Minimum samples per `--group-col` class (`>= 1`). |
| `--seed INT` | `42` | Deterministic seed for Anderson PERMANOVA. |
| `--tsne-perplexity FLOAT` | `30.0` | Perplexity for t-SNE. |
| `--no-report` | report on | Disable offline `stage2_report.html`. |
| `--no-plots` | plots on | Skip legacy Stage 2 plots (tables/stats/ML still written). |
| `--export-mqc` | `False` | Export wide MultiQC custom-content tables (`*_mqc.tsv`). |
| `--export-r` | `False` | Export R `phyloseq` bundle under `exports/r_phyloseq/`. |
| `--plot-formats` | `png pdf` | Plot formats: `png`, `pdf`, `svg`. |
| `-v, --verbose` | `False` | Enable detailed logging. |

---

## `plot` (Stage 3, requires `[viz]`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--stage2-dir PATH` | required | Stage 2 output directory. |
| `--stratified-dir PATH` | `None` | Optional stratified Stage 2 directory (chord, turnover, tree, redundancy). |
| `--stage1-dir PATH` | `None` | Optional Stage 1 directory (NSTI reliability track on chart 11). |
| `-m, --metadata PATH` | auto | Metadata TSV (falls back to `exports/r_phyloseq/sample_data.tsv`). |
| `--group-col STR` | required | Metadata grouping column. |
| `--numeric-cols STR ...` | `None` | Numeric metadata columns for environmental gradients (`14a`/`14b`). |
| `-o, --out-dir PATH` | `results_stage3_plots` | Output directory. |
| `--journal` | `elsevier_double` | `elsevier_double`, `nature_double`, `nature_single`. |
| `--formats` | `pdf svg png` | Subset of `pdf`, `svg`, `png`. |
| `--check-cvd` | `False` | Generate 2x2 Machado (2009) CVD + Rec. 709 grayscale QA sheets. |
| `--all` | `False` | Enable all optional and advanced charts (`01c`, `01d`, `09` to `14b`). |
| `--include-chord` | `False` | Family -> PLaBAse Lv2 chord diagram (`01d`). |
| `--include-all-circular` | `False` | Supplementary circular plot with all PGPTs (`01c`). |
| `--include-multitrack` | `False` | Multi-track circular CLR heatmap (`09`). |
| `--include-synergy` | `False` | Cross-category synergy network (`10`). |
| `--include-taxonomic-tree` | `False` | Circular taxonomic tree + Lv2 repertoire (`11`). |
| `--include-sample-tree` | `False` | Circular Aitchison Ward sample dendrogram (`12`). |
| `--include-redundancy` | `False` | Functional redundancy quadrant plot and TSV (`13`). |
| `--include-gradients` | `False` | Environmental gradient envfit and heatmap (`14a`/`14b`). |

---

## `db` (External Reference Database Manager)

- `pgptracker db build --out-dir PATH (--from-dir PATH | --download-manifest) [--domains bacteria archaea] [--database-id ID] [--database-version 2024-12-04] [--force]`
  Alias: `--download-upstream` equals `--download-manifest`.
- `pgptracker db verify --db-dir PATH`
  Verifies file presence, byte size, and SHA-256 digest of every entry in `db_manifest.json`.

---

## Individual Stage 1 Commands

| Command | Key Flags |
| :--- | :--- |
| `export` | `--rep-seqs`, `--feature-table`, `-o/--output` |
| `infer` | `--rep-seqs`, `--feature-table`, `--inference-backend`, `--db-dir`, `--domain-mode`, `--ram-budget-gb`, `--tmp-dir`, `--strict-tmp-disk`, `--min-align`, `--max-nsti`, `--epa-chunk-size`, `--hsp-chunk-size`, `--seed`, `-t`, `-o`, `--conda-env` |
| `classify` | `--rep-seqs`, `--classifier-qza`, `--classifier-preset`, `--classifier-backend {native,qiime2}`, `--confidence` (`[0,1]` or `disable`, default `0.7`), `--read-orientation {auto,same,reverse-complement,both}`, `--tmp-dir`, `-t`, `-o` |
| `metagenome` | `--table-biom`, `--marker-gz`, `--ko-gz`, `--max-nsti`, `--taxonomy-tsv`, `--keep-organelles`, `--tmp-dir`, `--conda-env`, `-o` |
| `merge` | `--seqtab-norm-gz`, `--taxonomy-tsv`, `--keep-organelles`, `-o` |
| `unstratify_pgpt` | `-k/--ko-predictions`, `--pgpt-level`, `-o` |
| `stratify` | `-i/--merged-table`, `-k/--ko-predictions`, `-l/--tax-level`, `--pgpt-level`, `--keep-unclassified`, `-o` |
| `clr` | `-i/--input`, `-o/--output`, `--format/--input-format {wide,long}`, `--base-name`, `--orientation {D_N,N_D}`, `--id-col/--feature-col-name`, `--sample-col`, `--value-col`, `--clr-method {multiplicative,rclr}` |
| `place_seqs` / `hsp` | Legacy PICRUSt2 standalone wrappers (`--sequences-fna`, `--tree`, `--chunk-size`). |

---

## Utilities: `validate`, `fetch`, `denoise`, `gui`, `setup`

- **`validate`:** `-i/--input-table`, `-m/--metadata`, `--marker-nsti`, `--rep-seqs`, `--feature-table`, `--input-format {wide,long}`, `--orientation {D_N,N_D}`, `--feature-col-name`, `--metadata-id-col`, `--group-col`, `--target-col`, `--sample-col`, `--value-col`, `--max-nsti`, `--md5`, `--strict`.
- **`fetch`:** `--bioproject` (`PRJNA*`, `PRJDB*`, `PRJEB*`, `ERP*`, `SRP*`) or `--local-dir`, `-o/--output`, `--dry-run` (default) / `--download`, `--assay {16S,WGS,all}`, `--layout {PAIRED,SINGLE,all}`, `--max-samples`, `--include-regex`, `--exclude-regex`, `--api-key`, `--skip-md5`, `--no-cache`, `--workers` (default `4`).
- **`denoise` (optional QIIME 2):** `--denoiser/--method {dada2,deblur}`, `--layout {paired,single}`, `--manifest` or `--input-dir`, `-o`, `-t`, `--primer-f`, `--primer-r`, `--adapter-f`, `--adapter-r`, `--discard-untrimmed`, `--trunc-len-f`, `--trunc-len-r`, `--trim-left-f`, `--trim-left-r`, `--max-ee-f`, `--max-ee-r`, `--n-reads-learn`, `--trim-length`, `--min-reads`, `--min-size`, `--tmp-dir`, `--conda-env`.
- **`gui`:** `--port` (default `8501`), `--results-dir PATH` (accepts a single Stage 2 run folder, a parent folder containing `unstratified/` and `stratified_family/`, or a `stage2_final.tar.gz` archive; also includes 1-click built-in examples when omitted).
- **`setup`:** `-f/--force`, `--legacy-picrust2`.
