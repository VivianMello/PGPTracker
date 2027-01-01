# Stage 3 Visualization and GUI

PGPTracker v1.6.0 decouples publication figure rendering (`pgptracker plot`) from Stage 2 computation and includes an interactive Streamlit + Plotly Data Explorer (`pgptracker gui`).

## 1. Stage 3 Publication Figures (`pgptracker plot`)

Install the optional extra first:

```bash
pip install "pgptracker[viz]"
```

Stage 3 reads finalized Stage 2 TSV/TXT outputs (and optional stratified Stage 2 or Stage 1 directories) without altering any statistical results.

### Typography, Sizing, and Export Standards

- **Journal presets (`--journal`):** `elsevier_double` (default), `nature_double`, `nature_single`.
- **Font:** `Inter` loaded via `pyfonts` with deduplicated `400`/`500`/`700` normal and italic weights.
- **Vector fidelity:** `pdf.fonttype = 42` (editable TrueType text in PDF), `svg.fonttype = "none"`, raster PNGs at `300 DPI`.
- **Dynamic labeling:** Group-derived stems use `sanitize_group_slug(group_col)` and legends apply `format_unique_group_labels` so truncated long names sharing a prefix remain distinguishable.
- **CVD QA (`--check-cvd`):** Generates 2x2 sheets comparing original RGB against linear-RGB Machado (2009) protanopia, deuteranopia, and Rec. 709 grayscale simulations.
- **Offline gallery:** Writes `stage3_report.html` embedding all rendered PNGs as base64 with zero external URLs.

### Available Charts

| ID / Stem | Description | Enable Flag / Requirement |
| :--- | :--- | :--- |
| `01a_circular_top16_<group_slug>` | Circular top-16 significant PGPTs with dominant-group ring | Default |
| `01b_circular_top16_clean` | Clean circular top-16 overview without dominant-group ring | Default |
| `01c_circular_all43` | Supplementary circular plot of all Lv3 PGPT categories | `--include-all-circular` or `--all` |
| `01d_chord_family_pgpt` | Family to PLaBAse Lv2 chord diagram | `--include-chord` (requires `--stratified-dir`) |
| `02_heatmap_clr_centered` | Group-centered CLR heatmap with `-log10(q_FDR)` track | Default |
| `03_pca_biplot` | PCA biplot with loadings and PERMANOVA summary | Default |
| `04_functional_turnover_by_<group_slug>` | Stratified functional turnover across groups | Default when `--stratified-dir` is passed |
| `05_alpha_diversity` | Alpha diversity distribution with Kruskal-Wallis omnibus test | Default |
| `06_volcano` | Differential abundance volcano plot with BH-FDR threshold | Default |
| `07_ml_lollipop` | Random Forest importance lollipop with target, CV, and Boruta subtitle | Default |
| `09_circular_multitrack_heatmap` | Multi-track circular CLR heatmap with Boruta and redundancy rings | `--include-multitrack` or `--all` |
| `10_circular_synergy_network` | Cross-category Spearman synergy network (BH-FDR filtered) | `--include-synergy` or `--all` |
| `11_circular_taxonomic_tree_pgpt` | Circular taxonomic tree + Lv2 repertoire (+ optional NSTI track via `--stage1-dir`) | `--include-taxonomic-tree` or `--all` |
| `12_circular_sample_tree_aitchison` | Circular Aitchison Ward sample dendrogram | `--include-sample-tree` or `--all` |
| `13_functional_redundancy` | Functional redundancy quadrant plot and companion TSV | `--include-redundancy` (requires `--stratified-dir`) |
| `14a` / `14b` | Environmental gradient envfit biplot and correlation heatmap (auto-excludes IDs, `base_count`, `read_count`, `Replicate`, and `n < 10` columns) | `--include-gradients` or `--all` |

### Example Command

```bash
pgptracker plot \
  --stage2-dir results_s2/unstratified \
  --stratified-dir results_s2/stratified_family \
  --stage1-dir results_s1 \
  --group-col env_feature \
  --numeric-cols ph \
  --journal elsevier_double \
  --formats pdf svg png \
  --all \
  --check-cvd \
  -o results_s3_plots
```

## 2. Streamlit + Plotly Data Explorer (`pgptracker gui`)

The browser dashboard supports three data loading paths without changing any Stage 2 or Stage 3 output paths:

### Path A: Built-in 1-Click Examples (Zero Downloads or Uploads)

```bash
pgptracker gui --port 8501
```

Open `http://localhost:8501`, stay on the **Quick Load Example** tab, choose **Sorghum Drought (`PRJNA435634`, `n=51`, 43 PGPTs)** or **EMP Non-Saline Soil (`n=66`, 43 PGPTs)**, and click **Load Example Dataset**. Then switch to **Data Exploration** in the sidebar (`Treatment` for Sorghum, `env_feature` for EMP).

### Path B: Auto-Load a Stage 2 Folder or `stage2_final.tar.gz` Archive (Recommended)

Point `--results-dir` (or the **Auto-Load Folder or .tar.gz** tab inside the GUI) to:

```bash
# 1. A parent folder containing unstratified/ and stratified_family/ (switch in UI with 1 click)
pgptracker gui --results-dir results_s2 --port 8501

# 2. A single Stage 2 run folder
pgptracker gui --results-dir results_s2/unstratified --port 8501

# 3. A Google Drive stage2_final.tar.gz archive directly (no manual extraction required)
pgptracker gui --results-dir path/to/stage2_final.tar.gz --port 8501
```

When multiple Stage 2 runs are found (for example `unstratified` CLR, `stratified_family` CLR, and `stratified_family` raw long), the GUI loads `unstratified` (CLR) automatically and shows a **Switch Dataset** selector in the Upload view so you can switch between tables in one click.

### Path C: Manual Two-File Upload (Custom or Extracted Tables)

If you prefer to upload files manually in the **Manual TSV Upload** tab, pick **one** Stage 2 run folder (`unstratified/` or `stratified_family/`) and select these exact two files:

| GUI Slot | Path Inside Stage 2 Folder | Alternative / Notes |
| :--- | :--- | :--- |
| **1. Metadata** | `exports/r_phyloseq/sample_data.tsv` | Fallback: `sample_data.tsv` or `metadata.tsv`. |
| **2. CLR / Feature Data** | `normalization/clr_wide_N_D_data.tsv` | Use `normalization/raw_long_data.tsv` in `stratified_family/` for raw counts in LONG mode. |

Do not rename or move Stage 2 subfolders (`normalization/`, `exports/r_phyloseq/`, `diversity/`, `statistics/`, `machine_learning/`), as `pgptracker plot` (Stage 3) reads those exact relative paths.

### Ready-Made Examples on Google Drive

For ready-to-explore public datasets without running Stage 1 or Stage 2, open the [GUI-Ready Examples Drive folder](https://drive.google.com/drive/folders/14ggom7-fbXKjoI4EgSGLOYFI8Olqk7qn?usp=drive_link) or read [Examples and Drive Guide](Examples-and-Drive-Guide) for the full 10-dataset map (`02_v1.6_Validation/`) and local folder tree.

### Features

- **Auto-discovery:** Scans single Stage 2 run folders, parent folders (up to depth 3), flat GUI-ready folders, and `.tar.gz`/`.tgz`/`.tar` archives (with symlink and path-traversal guards). Looks for `normalization/clr_wide_N_D_data.tsv` (or `clr_wide_N_D*.tsv` / `raw_long_data.tsv`) paired with `exports/r_phyloseq/sample_data.tsv` (falling back to `sample_data.tsv` or `metadata.tsv`). Offers a manual sample ID selector if auto-detection misses.
- **Format support:** Detects WIDE, WIDE-STRATIFIED (`Taxon|PGPT`, parsed via `rsplit("|", 1)`), and LONG tables. Preserves leading-zero string IDs and handles `.tsv`, `.csv`, `.tsv.gz`, and `.csv.gz`.
- **Exploration views:** Interactive Plotly boxplots, scatter plots, side-by-side feature comparison, summary tables (N, mean, std, min, median, max, and `CV%` hidden automatically when `is_clr=True`), Kruskal-Wallis / Mann-Whitney U tests, Spearman / Pearson correlations with BH-FDR, and downloadable filtered CSVs / PNGs.
- **Scale-aware aggregation:** Uses the **mean** for CLR-transformed tables and the **sum** for raw count tables.
- **Headless testing:** `pytest tests/unit/test_gui_cli.py -v` validates UI flows with `streamlit.testing.v1.AppTest`.
