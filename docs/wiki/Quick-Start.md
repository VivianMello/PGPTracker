# Quick Start

This walkthrough runs an end-to-end 16S rRNA workflow from representative sequences and a feature table through PGPT tables, statistical and ML analysis, publication figures, and the Streamlit explorer.

## Prerequisites

1. PGPTracker installed (`pip install pgptracker`, plus `pip install "pgptracker[viz]"` for Stage 3 plots).
2. `hmmalign`, `epa-ng`, `gappa`, and `biom` available on `PATH`.
3. `$PGPTRACKER_DB_DIR` pointing to a verified dual-domain database directory.
4. A disk-backed temporary directory (for example `$HOME/tmp_work`).

```bash
export PGPTRACKER_DB_DIR="$HOME/pgptracker_dbs/bac_arc_16s_ko_ext_v1"
export TMPDIR="$HOME/tmp_work" TEMP="$HOME/tmp_work" TMP="$HOME/tmp_work"
mkdir -p "$HOME/tmp_work"
```

## Option 0: Try the Interactive GUI Immediately (No Stage 1/2 Run Needed)

Want to explore real v1.6.0 outputs right away without running Stage 1 or downloading large files?

```bash
# 1. Built-in 1-click public examples (Sorghum Drought PRJNA435634 and EMP Soil, offline)
pgptracker gui

# 2. Or load any Google Drive stage2_final.tar.gz directly (no manual extraction)
pgptracker gui --results-dir path/to/stage2_final.tar.gz
```

See [Examples and Drive Guide](Examples-and-Drive-Guide) for the full local folder map (`results_s1/`, `results_s2/`, `results_s3_plots/`) and the [GUI-Ready Examples Drive folder](https://drive.google.com/drive/folders/14ggom7-fbXKjoI4EgSGLOYFI8Olqk7qn?usp=drive_link).

## Option A: Guided Interactive Menu

PGPTracker includes a menu-driven CLI covering all 20 commands:

```bash
pgptracker -i
```

## Option B: Scripted End-to-End Workflow (EMP Soil Example)

### 1. Validate Inputs

```bash
pgptracker validate \
  --rep-seqs dna-sequences.fna \
  --feature-table feature-table.biom \
  --metadata emp_metadata.tsv \
  --group-col env_feature \
  --strict
```

### 2. Run Stage 1 (`process`)

Generate both unstratified and Family-stratified Lv3 PGPT tables using default QIIME2-free native taxonomy (`v4` preset), dual-domain `phylo16s_epang_pic` inference, default organelle filtering, and `--keep-unclassified`:

```bash
pgptracker process \
  --rep-seqs dna-sequences.fna \
  --feature-table feature-table.biom \
  -o results_s1 \
  --classifier-preset v4 \
  --stratified \
  --tax-level Family \
  --pgpt-level Lv3 \
  --keep-unclassified \
  --max-nsti 1.7 \
  -t 4 \
  --tmp-dir "$HOME/tmp_work" \
  --profile production
```

For V3-V4, V6-V8, or full-length 16S amplicons, pass `--classifier-preset full-length` (or supply a custom classifier via `--classifier-qza`).

Key outputs in `results_s1/`:

- `unstratified_pgpt_Lv3_abundances.tsv` (wide `D x N`, PGPTs x Samples)
- `family_stratified_pgpt.tsv` (long or stratified table depending on level)
- `taxonomy/taxonomy.tsv`
- `organelle_filter_summary.json` (plus TSV summary)
- `picrust2_intermediates/` (`marker_nsti_predicted.tsv.gz`, `KO_predicted.tsv.gz`, `placement_summary.tsv`, `provenance.json`, `KO_metagenome_out/`)
- `profile_report_*.tsv` and `profile_report_*.txt` (when `--profile` is enabled)

### 3. Run Stage 2 (`analysis`)

Run CLR normalization, diversity, deterministic PERMANOVA, Kruskal-Wallis / Mann-Whitney U tests with BH-FDR, Repeated 5x5 CV ML (Random Forest, Boruta, LassoCV), offline HTML report, wide MultiQC tables, and R `phyloseq` export:

```bash
pgptracker analysis \
  -i results_s1/unstratified_pgpt_Lv3_abundances.tsv \
  -m emp_metadata.tsv \
  -o results_s2/unstratified \
  --input-format wide \
  --orientation D_N \
  --feature-col-name Lv3 \
  --group-col env_feature \
  --target-col env_feature \
  --ml-type classification \
  --export-mqc \
  --export-r \
  --profile production
```

For a stratified Stage 2 run:

```bash
pgptracker analysis \
  -i results_s1/family_stratified_pgpt.tsv \
  -m emp_metadata.tsv \
  -o results_s2/stratified_family \
  --input-format stratified \
  --group-col env_feature \
  --target-col env_feature \
  --ml-type classification \
  --export-mqc \
  --export-r \
  --profile production
```

For continuous target regression (for example soil `ph`):

```bash
pgptracker analysis \
  -i results_s1/unstratified_pgpt_Lv3_abundances.tsv \
  -m emp_metadata.tsv \
  -o results_s2/unstrat_reg_ph \
  --feature-col-name Lv3 \
  --group-col env_feature \
  --target-col ph \
  --ml-type regression \
  --export-mqc \
  --export-r
```

### 4. Generate Stage 3 Publication Figures (`plot`)

Requires `pip install "pgptracker[viz]"`.

```bash
pgptracker plot \
  --stage2-dir results_s2/unstratified \
  --stratified-dir results_s2/stratified_family \
  --stage1-dir results_s1 \
  --group-col env_feature \
  --journal elsevier_double \
  --formats pdf svg png \
  --all \
  --check-cvd \
  -o results_s3_plots
```

Outputs include `01a` through `14b` figures (where applicable to the dataset), 2x2 Machado CVD + Rec. 709 grayscale QA sheets, and a standalone `stage3_report.html`.

### 5. Explore Interactively (`gui`)

```bash
# Auto-load the entire results_s2 parent folder (switch unstratified/stratified in UI)
pgptracker gui --results-dir results_s2 --port 8501

# Or load a single Stage 2 run folder or a Google Drive stage2_final.tar.gz archive
pgptracker gui --results-dir results_s2/unstratified --port 8501
pgptracker gui --results-dir path/to/stage2_final.tar.gz --port 8501
```

For the full local folder structure (`results_s1/`, `results_s2/`, `results_s3_plots/`) and Google Drive dataset guide, see [Examples and Drive Guide](Examples-and-Drive-Guide).

## Optional: Starting from Public BioProjects or Raw FASTQs

Audit a public ENA/NCBI BioProject (dry-run by default):

```bash
pgptracker fetch --bioproject PRJNA686132 -o fetch_out --assay 16S
```

Download verified FASTQs and generate a QIIME 2 Phred33V2 LF manifest:

```bash
pgptracker fetch --bioproject PRJNA686132 -o fetch_out --assay 16S --download --workers 4
```

Denoise paired-end reads (requires optional QIIME 2 environment):

```bash
pgptracker denoise \
  --denoiser dada2 \
  --manifest fetch_out/pgptracker_manifest.tsv \
  --trunc-len-f 240 --trunc-len-r 200 \
  -o denoise_out \
  -t 4 \
  --tmp-dir "$HOME/tmp_work"
```
