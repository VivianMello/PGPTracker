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

Launch the browser dashboard from any Stage 2 results directory:

```bash
pgptracker gui --results-dir results_s2/unstratified --port 8501
```

Or run manually without auto-loading:

```bash
pgptracker gui --port 8502
```

### Features

- **Auto-discovery:** Looks for `normalization/clr_wide_N_D_data.tsv` (or `clr_wide_N_D*.tsv`) and `exports/r_phyloseq/sample_data.tsv` (falling back to root `metadata.tsv`). Offers a manual sample ID selector if auto-detection misses.
- **Format support:** Detects WIDE, WIDE-STRATIFIED (`Taxon|PGPT`, parsed via `rsplit("|", 1)`), and LONG tables. Preserves leading-zero string IDs and handles `.tsv`, `.csv`, `.tsv.gz`, and `.csv.gz`.
- **Exploration views:** Interactive Plotly boxplots, scatter plots, side-by-side feature comparison, summary tables (N, mean, std, min, median, max, and `CV%` hidden automatically when `is_clr=True`), Kruskal-Wallis / Mann-Whitney U tests, Spearman / Pearson correlations with BH-FDR, and downloadable filtered CSVs / PNGs.
- **Scale-aware aggregation:** Uses the **mean** for CLR-transformed tables and the **sum** for raw count tables.
- **Headless testing:** `pytest tests/unit/test_gui_cli.py -v` validates UI flows with `streamlit.testing.v1.AppTest`.
