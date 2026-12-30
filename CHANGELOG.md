# Changelog

All notable changes to PGPTracker are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.6.0] - 2026-12-30

### Added
- **QIIME2-free native taxonomy classifier (`src/pgptracker/taxonomy/native_nb.py`):** Memory-mapped and sparse Multinomial Naive Bayes inference matching `q2-feature-classifier` semantics with 100.0% parity on EMP V4 (12,299 ASVs) and PRJNA435634 V3-V4 (8,873 ASVs), alongside pure-Python `.qza` archive extraction (`src/pgptracker/utils/qza_io.py`) with symlink rejection.
- **PICRUSt2-free dual-domain functional inference (`src/pgptracker/inference/`):** Clean-room `phylo16s_epang_pic` backend supporting Bacteria and Archaea (`dual_bac_arc`, 14,106 union KOs) using external PATH-invoked `hmmalign`, `epa-ng`, and `gappa`, raw edge lengths for NSTI, `min_edge_length=1e-5` exclusively for weighted PIC, RAM-budgeted chunking, and `--tmp-dir` / `--strict-tmp-disk` disk guards.
- **External reference database manager (`pgptracker db build / verify`):** Runtime staging from verified upstream PICRUSt2-SC `v2.6.2` (`2024-12-04`) assets (`--download-manifest` or `--from-dir`) with SHA-256 `db_manifest.json` verification outside the repository and wheel.
- **Default organelle filtering (`--keep-organelles` opt-out):** Removes Mitochondria, Chloroplast, and Eukaryota ASVs prior to normalization and merging, writing an explicit filter summary.
- **ASV-level Polars stratification with `--keep-unclassified`:** Multiplies KO abundances at ASV level before taxon aggregation and preserves unclassified mass as `Unclassified_<tax_level>` with mass conservation error `<= 1.49e-08` across validated public datasets.
- **Stage 2 compositional and ML upgrades:** Multiplicative CLR and `rclr` zero-handling, deterministic single-threaded Anderson (2001) NumPy PERMANOVA, unsupervised variance/prevalence pre-filtering, leak-free Repeated 5x5 CV (`RepeatedStratifiedKFold` / `RepeatedKFold`) with `metrics_std` and `repeat_metrics`, standalone offline HTML report (zero external URLs), wide-format MultiQC custom-content exports, and R `phyloseq` export bundle (`--export-r`).
- **Stage 3 publication visualization (`pgptracker plot`, optional `[viz]` extra):** 15+ vector/raster figures (`01a` through `14b`) with journal column-width presets (`elsevier_double`, `nature_double`, `nature_single`), `Inter` typography (`pdf.fonttype=42`, `svg.fonttype="none"`), dynamic group slugging and unique truncation disambiguation, Machado (2009) linear-RGB CVD + Rec. 709 grayscale QA sheets (`--check-cvd`), and standalone offline HTML figure gallery.
- **Data acquisition and validation utilities:** `pgptracker fetch` (ENA/NCBI BioProject auditor, parallel worker downloads with sticky HTTP fallback, HTTP 416 `.part` recovery, MD5 verification, LF manifests, SisGen Brazil review flag), `pgptracker validate --strict`, optional QIIME 2 `pgptracker denoise` (DADA2/Deblur/Cutadapt), and full 20-command interactive CLI menu (`pgptracker -i`).
- **Licensing and release governance:** Adopted **PolyForm Noncommercial License 1.0.0** (`LICENSE`), added `THIRD_PARTY_NOTICES.md`, added `scripts/check_release.py`, and published the 12-page GitHub Wiki (`docs/wiki/`).

### Changed
- `pgptracker setup` now defaults to `pgptracker-phylo.yml` and `qiime2-amplicon-2025.10.yml`; legacy `picrust2.yml` requires explicit `--legacy-picrust2`.
- `pgptracker gui` supports `--results-dir`, prefers `exports/r_phyloseq/sample_data.tsv` metadata discovery, preserves leading-zero string IDs, hides `CV%` on CLR-transformed tables, and handles `Taxon|PGPT` names containing literal `|` via `rsplit("|", 1)`.
- Hardened Polars TSV/CSV loaders across Stage 1, Stage 2, GUI, and validator with `infer_schema_length=None`, `try_parse_dates=False`, explicit `null_values`, and string overrides for ID columns.

### Fixed
- Resolved non-determinism in `skbio` OpenMP PERMANOVA on tie-heavy matrices by replacing the call with deterministic NumPy Anderson PERMANOVA.
- Resolved `pl.DataFrame` `Int64` truncation of `shannon`, `pielou_e`, and `simpson` on `n >= 100` datasets in `diversity.py`.
- Resolved `\b` underscore boundary mismatches in `fetch` regexes and CRLF manifest line endings.
- Resolved duplicate metadata sample ID handling, `all-NaN` `q_value` filtering, `all-zero` chord matrix guards, and `base_count`/`read_count` exclusion in environmental gradient auto-detection.

## [1.5.0] - 2026-12-14
- Frozen baseline (`feat/v1.5-release`) introducing ASV-level functional stratification, CLR CLI/interactive alignment, low-overhead `psutil` memory profiling, and initial GitHub Actions unit-test CI.

## [1.0.0] - 2025
- Initial Bachelor's thesis release (UFPR) providing CLI and Streamlit GUI for 16S rRNA to PLaBAse PGPT functional prediction and Stage 2 statistical/ML analysis.
