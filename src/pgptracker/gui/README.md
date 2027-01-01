# PGPTracker Stage 2 Data Explorer GUI

Interactive **Streamlit + Plotly** application for exploring CLR-transformed (or raw)
feature tables produced by the PGPTracker pipeline.

## Overview

The GUI allows researchers to:
- Load built-in public v1.6.0 example datasets in one click (no downloads or manual upload needed)
- Auto-load a Stage 2 results directory (single run or parent folder) or a `stage2_final.tar.gz` archive without manual extraction
- Upload custom Stage 2 feature tables and sample metadata manually
- Explore WIDE, WIDE-STRATIFIED (`Taxon|PGPT` columns) and LONG tables
- Generate interactive Plotly charts (boxplots, scatter plots, side-by-side comparisons)
- Compute summary statistics, group tests (Kruskal-Wallis / Mann-Whitney U + FDR) and
  correlation analysis (Spearman / Pearson + FDR) for continuous metadata
- Filter and download the merged data as CSV and plots as high-resolution PNG

## Architecture

```
gui/
├── __init__.py          # run_app(): launches `streamlit run app.py` (default port 8501)
├── app.py               # Streamlit entry point (page config, header, sidebar navigation)
├── discovery.py         # Auto-discovery for built-in examples, local Stage 2 folders, and .tar.gz archives
├── example_data/        # Bundled lightweight public v1.6.0 unstratified CLR examples
├── state.py             # Session state initialization (st.session_state)
├── utils.py             # Polars I/O, format detection (wide/long), CLR detection, merging
└── views/
    ├── __init__.py
    ├── upload.py        # Quick examples, auto-load folder/.tar.gz, switcher, and manual upload
    └── exploration.py   # Interactive exploration view (Plotly charts, stats, filters)
```

Streamlit server settings (upload/message size limits, headless mode, usage stats)
live in `.streamlit/config.toml` at the repository root.

## Installation

The GUI dependencies (`streamlit`, `plotly`, `polars`) are part of the package requirements:

```bash
pip install pgptracker
# or, from source
pip install -r requirements.txt
```

## Usage

### Via the CLI (recommended)

```bash
pgptracker gui                                         # http://localhost:8501 (includes 1-click examples)
pgptracker gui --port 8502                             # custom port
pgptracker gui --results-dir results_s2/unstratified   # auto-load a single Stage 2 run
pgptracker gui --results-dir results_s2                # auto-load parent folder (switch unstrat/strat in UI)
pgptracker gui --results-dir stage2_final.tar.gz       # auto-load directly from a Drive archive
```

### From the repository root (development)

```bash
python run_gui.py                                      # http://localhost:8501
python run_gui.py --port 8502 --verbose
python run_gui.py --results-dir results_s2
python run_gui.py --results-dir stage2_final.tar.gz
```

### Directly with Streamlit (optional results directory or archive for auto-loading)

```bash
streamlit run src/pgptracker/gui/app.py --server.port 8501 -- path/to/results_s2
```

## Input Files

When auto-loading a Stage 2 results directory (single run or parent folder) or a `.tar.gz` archive, the GUI checks:
- Feature table: `normalization/clr_wide_N_D_data.tsv`, `clr_wide_N_D.tsv`, `clr_wide_N_D_data.tsv`, `normalization/clr_wide_N_D_*.tsv`, or `normalization/raw_long_data.tsv`
- Metadata: `exports/r_phyloseq/sample_data.tsv` (fallback: `sample_data.tsv`, `metadata.tsv`)

### 1. Feature table

- **WIDE** (`N×D`, Samples × Features): `Sample`, `Feature1`, `Feature2`, ...
- **WIDE-STRATIFIED**: same as WIDE, with feature columns named `Taxon|PGPT`
  (e.g. `Bacillaceae|NITROGEN_FIXATION`)
- **LONG**: one row per Sample × feature, with an abundance column
  (`Total_PGPT_Abundance`, `Abundance`, `Count` or `Value`)

Example (WIDE, CLR):
```
Sample    FamA|PGPT_1    Feat_B
S1        -0.523         1.234
S2        0.891          -0.456
```

### 2. Metadata (`exports/r_phyloseq/sample_data.tsv` or `metadata.tsv`)

- Must contain a sample ID column (e.g. `Sample` or `SampleID`)
- Any grouping or continuous columns (e.g. `Treatment`, `Site`, `pH`)

```
Sample    Treatment    Site    pH
S1        Control      A       6.5
S2        Treated      B       7.2
```

## Features

### Upload Data
- One-click built-in public v1.6.0 examples (`PRJNA435634` Sorghum Drought and `EMP` Non-Saline Soil)
- Direct `.tar.gz` archive upload (`stage2_final.tar.gz`) without manual extraction
- Local folder auto-discovery (single Stage 2 run or parent folder with instant dataset switcher)
- Manual two-file upload with automatic detection of table format (WIDE / WIDE-STRATIFIED / LONG) and CLR scale

### Data Exploration
- **Boxplot**: feature (or aggregated Taxon/PGPT) distribution by a metadata group
- **Scatter Plot**: feature vs feature, or Taxon vs PGPT (dots = samples)
- **Summary Table**: N, mean, std, min, median, max and CV% per group
- **Statistical Tests**: Kruskal-Wallis / Mann-Whitney U (categorical groups) or
  Spearman / Pearson correlation (continuous metadata), all with FDR (Benjamini-Hochberg)
- **Side-by-Side Comparison** (WIDE tables) and a filterable, downloadable data table

CLR data are aggregated with the **mean** (preserving the log-ratio scale); raw counts
are aggregated with the **sum**.

## Testing

Headless unit tests (no browser) use `streamlit.testing.v1.AppTest`:

```bash
pytest tests/unit/test_gui_cli.py -v
```

## Notes

- Uses **Polars** for data handling and **Plotly** for interactive charts
- Statistical functions are reused from `pgptracker.stage2_analysis.statistics`
- Default port: **8501**
