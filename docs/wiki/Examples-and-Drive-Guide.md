# Examples, Output Folders, and Google Drive Guide

This page explains how PGPTracker v1.6.0 organizes its local pipeline output folders and the public [PGPTracker Examples and Validation Drive](https://drive.google.com/drive/folders/1WjeMhvXvHmz8Vc3jQtuyfnHEMVQSjCVz?usp=drive_link), and shows the fastest ways to open ready-made results in `pgptracker gui` without changing any Stage 2 or Stage 3 paths.

## 1. Fastest Way to Try PGPTracker (No Pipeline Run or Manual Upload)

### Option 1: Built-in 1-Click Examples in `pgptracker gui` (Offline)

PGPTracker bundles two lightweight, real v1.6.0 unstratified Stage 2 datasets (`PRJNA435634` Sorghum Drought, `n=51`, and `EMP` Non-Saline Soil, `n=66`):

```bash
pgptracker gui
```

Open `http://localhost:8501`, stay on the **Quick Load Example** tab, choose a dataset, and click **Load Example Dataset**. Then switch to **Data Exploration** in the sidebar and group by `Treatment` (Sorghum) or `env_feature` (EMP).

### Option 2: Load a Google Drive `stage2_final.tar.gz` Archive Directly (No Extraction)

Download any `stage2_final.tar.gz` from the [GUI-Ready Examples folder](https://drive.google.com/drive/folders/14ggom7-fbXKjoI4EgSGLOYFI8Olqk7qn?usp=drive_link) (or from `02_v1.6_Validation/`) and load it directly without extracting:

```bash
pgptracker gui --results-dir path/to/stage2_final.tar.gz
```

Or open `pgptracker gui` -> **Auto-Load Folder or .tar.gz** tab -> upload `stage2_final.tar.gz`. The GUI detects all Stage 2 runs inside the archive (`unstratified` CLR, `stratified_family` CLR, and `stratified_family` raw long) and lets you switch between them in one click.

### Option 3: Load a Local Stage 2 Folder (Parent or Single Run)

Point `--results-dir` (or the **Auto-Load Folder or .tar.gz** tab) to either a single run folder or the parent folder containing multiple runs:

```bash
pgptracker gui --results-dir results_s2/                # auto-loads unstratified; switch to stratified_family in UI
pgptracker gui --results-dir results_s2/unstratified/   # auto-loads that single run
```

---

## 2. Local Pipeline Output Folder Map (Stage 1, Stage 2, Stage 3)

Do not move or rename internal Stage 2 subfolders (`normalization/`, `diversity/`, `statistics/`, `machine_learning/`, `exports/`), because `pgptracker plot` (Stage 3) and `pgptracker gui` read those exact relative paths.

```text
project/
├── results_s1/                                # Output of `pgptracker process` (Stage 1)
│   ├── unstratified_pgpt_Lv3_abundances.tsv   # Input for Stage 2 unstratified analysis (D x N)
│   ├── family_stratified_pgpt.tsv             # Input for Stage 2 stratified analysis (--stratified)
│   ├── taxonomy/
│   │   └── taxonomy.tsv                       # Native GG2 2024.09 taxonomy assignments
│   ├── organelle_filter_summary.json          # Organelle filtering audit counts
│   └── picrust2_intermediates/
│       ├── marker_nsti_predicted.tsv.gz       # Used by Stage 3 chart 11 (--stage1-dir)
│       ├── KO_predicted.tsv.gz
│       ├── placement_summary.tsv
│       └── provenance.json
│
├── results_s2/                                # Parent folder for `pgptracker analysis` (Stage 2)
│   ├── unstratified/                          # 43 Lv3 PGPT traits across samples
│   │   ├── normalization/
│   │   │   ├── clr_wide_N_D_data.tsv          # <-- Main CLR table loaded by `pgptracker gui`
│   │   │   └── clr_wide_D_N_split_data.tsv    # CLR table used by Stage 3 charts
│   │   ├── exports/
│   │   │   ├── r_phyloseq/
│   │   │   │   └── sample_data.tsv            # <-- Main metadata table loaded by `pgptracker gui`
│   │   │   └── multiqc/                       # Wide MultiQC tables (--export-mqc)
│   │   ├── diversity/                         # alpha_diversity.tsv, pca_scores.tsv, permanova_results.txt
│   │   ├── statistics/                        # differential_abundance_results.tsv (KW/MWU + BH-FDR)
│   │   ├── machine_learning/                  # random_forest_importance.tsv, boruta_selection.tsv
│   │   └── stage2_report.html                 # Offline HTML summary report
│   │
│   └── stratified_family/                     # Taxon x PGPT Lv3 table (Family-level)
│       ├── normalization/
│       │   ├── clr_wide_N_D_data.tsv          # <-- Wide-stratified CLR (`Taxon|PGPT`) for GUI
│       │   └── raw_long_data.tsv              # <-- Raw long table (Sample, Family, PGPT_Lv3, Abundance) for GUI
│       ├── exports/r_phyloseq/sample_data.tsv # <-- Metadata table for GUI
│       └── ...                                # Same diversity/, statistics/, machine_learning/ layout
│
└── results_s3_plots/                          # Output of `pgptracker plot` (Stage 3)
    ├── 01a_circular_top16_<group>.png/pdf/svg
    ├── ...
    ├── *_cvd_qa.png                           # 2x2 Machado CVD + grayscale QA sheets (--check-cvd)
    └── stage3_report.html                     # Offline base64 figure gallery
```

### Which Two Files to Use if Uploading Manually to `pgptracker gui`

Choose **one** run folder (`unstratified/` for 43 PGPT traits, or `stratified_family/` for Family x PGPT) and upload:

| GUI Upload Slot | Exact Relative Path Inside Stage 2 Folder | Notes |
| :--- | :--- | :--- |
| **1. Metadata** | `exports/r_phyloseq/sample_data.tsv` | Fallback: root `metadata.tsv` or flat `sample_data.tsv`. |
| **2. CLR / Feature Data** | `normalization/clr_wide_N_D_data.tsv` | Use `normalization/raw_long_data.tsv` in `stratified_family/` if you want raw counts in LONG mode. |

---

## 3. Google Drive Folder Organization (`PGPTracker examples/`)

Root folder: [PGPTracker examples/](https://drive.google.com/drive/folders/1WjeMhvXvHmz8Vc3jQtuyfnHEMVQSjCVz?usp=drive_link)

### Top-Level Layout

| Top-Level Folder | What It Contains | When to Open It |
| :--- | :--- | :--- |
| [`00_GUI_Ready_Examples/`](https://drive.google.com/drive/folders/14ggom7-fbXKjoI4EgSGLOYFI8Olqk7qn?usp=drive_link) | Uncompressed `clr_wide_N_D_data.tsv` + `sample_data.tsv` (~50-100 KB) plus shortcuts to `stage2_final.tar.gz` and `stage3_report.html` for 4 flagship datasets (`PRJNA435634`, `EMP`, `PRJNA686132`, `PRJNA949124`). | **Start here** to test `pgptracker gui` or inspect Stage 3 HTML galleries immediately. |
| `00_v1.0_UFPR_Thesis_EMP/` | Legacy UFPR Bachelor's thesis PDFs, defense video, raw EMP 66-sample inputs (`emp_metadata.tsv`), and the cited `2_PGPTracker_Validacao_Profiler_Psutil_66_Samples/` folder. | Reproducing the original thesis baseline or downloading EMP Stage 1 inputs. |
| `01_v1.5_Baseline_5286284/` | Frozen v1.5 EMP 66-sample validation baseline. | Historical benchmark comparison against v1.5. |
| `02_v1.6_Validation/` | Complete 10-dataset v1.6.0 validation panel, shared Greengenes2 `2024.09` classifiers (`00_Shared_Reference_Classifiers/`), cross-dataset paper figures (`01_Cross_Dataset_Paper_Figures/`), `DATASET_REGISTRY.tsv`, and `00_README_FOLDER_GUIDE.md`. | Downloading full Stage 1/2/3 archives, raw inputs, or manuscript figures for any of the 10 public datasets. |

### Inside Each Dataset Folder in `02_v1.6_Validation/`

Validation datasets accumulated intermediate folders during development. Use this key to tell final outputs apart from intermediate archives:

| Subfolder / File | Purpose | Recommended for Users? |
| :--- | :--- | :--- |
| `05_results_v1.6_final_organelle_filtered/` | Final organelle-filtered v1.6.0 outputs (`stage1_filtered.tar.gz`, `stage2_final.tar.gz`, `stage3_report.html`, `organelle_filter_summary.json`, `vectors_pdf_svg.tar.gz`, PNG/CVD figures). Present on 6 datasets. | **Yes (final outputs)** |
| `04_results_v1.6_dual_bac_arc/` | Dual-domain (`bacteria` + `archaea`) v1.6.0 run. For the 4 datasets without a separate `05_results_v1.6_final_organelle_filtered/` folder, this folder holds the final Stage 1 and Stage 2 archives. | **Yes on the 4 datasets listed below**; pre-organelle archive on the other 6 |
| `01_original_data/` | Original `.qza`, `.biom`, `.fna`, metadata, or FASTQ `.tar` inputs. | Only if re-running Stage 1 from raw data |
| `05_paper_figures/` and root `*_stage3_v16final_*.tar.gz` / `stage3_report_v16final_fixed.html` | Final polished Stage 3 figure bundles and offline HTML reports. | Yes, for inspecting final figures |
| `02_smoke_tests/` | Early development smoke runs. | No (historical audit only) |

### Complete 10-Dataset Reference Table (`02_v1.6_Validation/`)

| Dataset Folder | System / Host | `n` | Final Stage 2 Folder | Stage 2 Archive (`pgptracker gui --results-dir`) | Main Grouping Column(s) | In `00_GUI_Ready_Examples/`? |
| :--- | :--- | ---: | :--- | :--- | :--- | :---: |
| `PRJNA435634__Sorghum_Drought_Reserve` | Sorghum rhizosphere drought | 51 | `05_results_v1.6_final_organelle_filtered/` | `stage2_final.tar.gz` (17.6 MB) | `Treatment`, `Genotype` | Yes (also built-in GUI) |
| `EMP__NonSaline_Soil_66` | EMP global non-saline soils | 66 | `05_results_v1.6_final_organelle_filtered/` | `stage2_final.tar.gz` (30.2 MB) | `env_feature` (numeric: `ph`) | Yes (also built-in GUI) |
| `PRJNA686132__Maize_Teosinte_P` | Maize / teosinte P regimen | 87 | `05_results_v1.6_final_organelle_filtered/` | `stage2_final.tar.gz` (43.4 MB) | `fertilizer regimen`, `sample type` | Yes |
| `PRJNA949124__Banana_Fusarium_TR4` | Banana Fusarium TR4 biocontrol | 60 | `05_results_v1.6_final_organelle_filtered/` | `stage2_final.tar.gz` (30.2 MB) | `samp_mat_process` | Yes |
| `PRJNA369551__Drought_Scale300` | Multi-species drought scale | 314 | `05_results_v1.6_final_organelle_filtered/` | `stage2_final.tar.gz` (57.3 MB) | Drought / compartment | No (use archive directly) |
| `PRJNA389786__WildBlueberry_Q2` | Wild blueberry (+ paired WGS) | 22 | `05_results_v1.6_final_organelle_filtered/` | `stage2_final.tar.gz` (4.4 MB) | Habitat / soil zone | No (use archive directly) |
| `PRJEB33393__China_Wheat_SingleEnd` | Wheat single-end V3-V4 | 35 | `04_results_v1.6_dual_bac_arc/` | `PRJEB33393_stage1_stage2_v16final.tar.gz` (37.7 MB) | Treatment / group | No (use archive directly) |
| `PRJNA720816__UK_Potato_Stress` | Potato stress (799F R1) | 166 | `04_results_v1.6_dual_bac_arc/` | `stage2_v2_all.tar.gz` (37.0 MB) | Stress / compartment | No (use archive directly) |
| `PRJNA723704__China_SaltTolerant_Plants` | Halophyte rhizosphere | 36 | `04_results_v1.6_dual_bac_arc/` | `stage2_v2_all.tar.gz` (27.9 MB) | Plant species / zone | No (use archive directly) |
| `PRJNA970293__US_Salinity_CoverCrop` | Salinity cover crops | 64 | `04_results_v1.6_dual_bac_arc/` | `stage2_v2_all.tar.gz` (53.0 MB) | Cover crop / salinity | No (use archive directly) |
