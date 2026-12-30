# PGPTracker Stage 2 Data Explorer GUI

Interactive **Streamlit + Plotly** application for exploring CLR-transformed (or raw)
feature tables produced by the PGPTracker pipeline.

## Overview

The GUI allows researchers to:
- Upload (or auto-load from a results directory) Stage 2 feature tables and sample metadata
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
├── state.py             # Session state initialization (st.session_state)
├── utils.py             # Polars I/O, format detection (wide/long), CLR detection, merging
└── views/
    ├── __init__.py
    ├── upload.py        # Upload / auto-load view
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
pgptracker gui                               # http://localhost:8501
pgptracker gui --port 8502                   # custom port
pgptracker gui --results-dir results_stage2  # auto-load Stage 2 directory
```

### From the repository root (development)

```bash
python run_gui.py                                # http://localhost:8501
python run_gui.py --port 8502 --verbose
python run_gui.py --results-dir results_stage2
```

### Directly with Streamlit (optional results directory for auto-loading)

```bash
streamlit run src/pgptracker/gui/app.py --server.port 8501 -- path/to/results_dir
```

## Input Files

When auto-loading a Stage 2 results directory, the GUI checks:
- Feature table: `normalization/clr_wide_N_D_data.tsv`, `clr_wide_N_D.tsv`, or `normalization/clr_wide_N_D_*.tsv`
- Metadata: `exports/r_phyloseq/sample_data.tsv` (fallback: `metadata.tsv`)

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
- File upload or auto-load from a results directory
- Automatic detection of table format (WIDE / WIDE-STRATIFIED / LONG) and CLR scale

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
