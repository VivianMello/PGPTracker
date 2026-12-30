# PGPTracker

**PGPTracker: Integration of soil metagenomic data for correlation of microbial markers with plant biochemical indicators**

> **PT-BR:** PGPTracker: desenvolvimento de uma pipeline bioinformática para predição funcional de promotores de crescimento vegetal

[![Version](https://img.shields.io/badge/version-1.6.0-blue.svg)](https://github.com/VivianMello/PGPTracker)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey.svg)](LICENSE)
[![CI](https://github.com/VivianMello/PGPTracker/actions/workflows/ci.yml/badge.svg)](https://github.com/VivianMello/PGPTracker/actions/workflows/ci.yml)

PGPTracker v1.6.0 is a command-line pipeline that converts 16S rRNA amplicon profiles (ASVs) into predicted KEGG Orthologs (KOs), maps them to PLaBAse Plant Growth-Promoting Traits (PGPTs), runs compositional statistics and machine learning, and renders publication figures alongside an interactive Streamlit explorer.

It is **source-available for non-commercial academic use** under the [PolyForm Noncommercial License 1.0.0](LICENSE).

**Resources:** [Bachelor's Thesis (PT-BR, UFPR)](https://acervodigital.ufpr.br/xmlui/bitstream/handle/1884/101377/R_G_VIVIAN_MELLO_MASCARENHAS.pdf?sequence=1&isAllowed=y) | [Examples & Validation Drive](https://drive.google.com/drive/folders/1WjeMhvXvHmz8Vc3jQtuyfnHEMVQSjCVz?usp=drive_link) | [Profiler Validation Folder](https://drive.google.com/drive/folders/1TNR0pnHJR1ou5JVNR4t8hTn1KFgpAz8h?usp=drive_link)

---

## Architecture Overview (v1.6.0)

| Stage | Command | Key Capabilities |
| :--- | :--- | :--- |
| **Stage 1: Processing** | `pgptracker process` | QIIME2-free native taxonomy (`native_nb.py` memmap/sparse MultinomialNB + pure-Python `qza_io.py`), PICRUSt2-free dual-domain Bacteria + Archaea inference (`phylo16s_epang_pic` via external SHA-256 `--db-dir`), default organelle filtering (`--keep-organelles` opt-out), and ASV-level Polars stratification (`--keep-unclassified`). |
| **Stage 2: Analysis** | `pgptracker analysis` | Compositional CLR/rCLR normalization, alpha diversity, PCA/t-SNE, deterministic Anderson PERMANOVA, Kruskal-Wallis / Mann-Whitney U with BH-FDR, Repeated 5x5 CV ML (Random Forest, Boruta, LassoCV), offline HTML report, R `phyloseq` bundle, and wide MultiQC exports. |
| **Stage 3: Visualization & GUI** | `pgptracker plot`, `pgptracker gui` | Optional `[viz]` suite producing 15+ vector/raster figures (300 DPI, `Inter` font, `pdf.fonttype=42`, optional Machado 2009 CVD QA sheets) and a browser-based Streamlit + Plotly Data Explorer. |
| **Utilities** | `fetch`, `validate`, `denoise`, `db`, `-i` | ENA/NCBI BioProject auditing and parallel MD5-verified downloads, strict input validation, optional QIIME 2 DADA2/Deblur denoising, external reference DB builder/verifier, and guided interactive mode. |

QIIME 2 is optional and is required only for `pgptracker denoise` or legacy `--classifier-backend qiime2`.

---

## Installation

PGPTracker requires **Python 3.10+** (tested in CI on Python 3.12). External phylogenetic binaries (`hmmer=3.1b2`, `epa-ng=0.3.8`, `gappa=0.8.5`) are invoked via `PATH` and are never bundled.

```bash
# 1. Create an environment and install PGPTracker (core or with optional Stage 3 [viz])
conda create -n pgptracker python=3.12 -y
conda activate pgptracker
pip install pgptracker            # Core pipeline + Stage 2 + Streamlit GUI
pip install "pgptracker[viz]"     # Adds Stage 3 publication plotting dependencies

# 2. Install external phylogenetic binaries on PATH (from pgptracker-phylo.yml)
conda install -c conda-forge -c bioconda hmmer=3.1b2 epa-ng=0.3.8 gappa=0.8.5 -y

# 3. Stage the external dual-domain Bacteria + Archaea reference DB (outside repo/wheel)
pgptracker db build --out-dir ~/pgptracker_dbs/bac_arc_16s_ko_ext_v1 --download-manifest
export PGPTRACKER_DB_DIR="$HOME/pgptracker_dbs/bac_arc_16s_ko_ext_v1"
```

Verify the staged database integrity at any time with `pgptracker db verify --db-dir "$PGPTRACKER_DB_DIR"`.

---

## Quick Start

```bash
# Validate Stage 1 inputs (warnings by default; add --strict to fail on objective errors)
pgptracker validate --rep-seqs dna-sequences.fna --feature-table feature-table.biom --strict

# Stage 1: ASVs to unstratified and Family-stratified Lv3 PGPT tables
pgptracker process \
  --rep-seqs dna-sequences.fna \
  --feature-table feature-table.biom \
  -o results_s1 \
  --stratified --tax-level Family --pgpt-level Lv3 \
  --keep-unclassified --max-nsti 1.7 \
  --tmp-dir "$HOME/tmp_work"

# Stage 2: CLR, PERMANOVA, KW/MWU, Repeated 5x5 CV ML, offline HTML, MultiQC, R phyloseq
pgptracker analysis \
  -i results_s1/unstratified_pgpt_Lv3_abundances.tsv \
  -m metadata.tsv \
  -o results_s2/unstratified \
  --feature-col-name Lv3 \
  --group-col env_feature \
  --ml-type classification \
  --export-mqc --export-r

# Stage 3: Publication figures + CVD QA sheets (requires [viz])
pgptracker plot \
  --stage2-dir results_s2/unstratified \
  --stage1-dir results_s1 \
  --group-col env_feature \
  -o results_s3_plots \
  --all --check-cvd

# Interactive exploration (GUI or guided CLI)
pgptracker gui --results-dir results_s2/unstratified --port 8501
pgptracker -i
```

---

## CLI Command Reference

| Command | Summary |
| :--- | :--- |
| `pgptracker process` | Full Stage 1 pipeline (inference, native taxonomy, organelle filter, merge, PGPTs). |
| `pgptracker analysis` | Stage 2 statistics, CLR/rCLR, ordination, Repeated CV ML, HTML/MultiQC/R exports. |
| `pgptracker plot` | Stage 3 publication figures (`01a` to `14b`) with optional `[viz]` extra and CVD QA. |
| `pgptracker gui` | Launch Streamlit + Plotly Data Explorer (default port `8501`). |
| `pgptracker db build / verify` | Stage and SHA-256 verify external dual-domain 16S reference databases. |
| `pgptracker classify` | Standalone QIIME2-free native MultinomialNB taxonomy classifier (or legacy `qiime2`). |
| `pgptracker infer` | Standalone pluggable functional inference (`phylo16s_epang_pic`). |
| `pgptracker metagenome` | Copy-number normalization, NSTI cutoff, and organelle filtering. |
| `pgptracker merge` | Merge taxonomy assignments with normalized ASV table. |
| `pgptracker unstratify_pgpt` | Aggregate unstratified KO predictions to PLaBAse PGPT levels (`Lv1` to `Lv5`). |
| `pgptracker stratify` | ASV-level stratified Taxon x PGPT table generation (`--keep-unclassified`). |
| `pgptracker clr` | Standalone CLR or rCLR transformation (`wide` or `long` tables). |
| `pgptracker denoise` | Optional QIIME 2 DADA2 or Deblur denoising with Cutadapt primer trimming. |
| `pgptracker export` | Export `.qza` artifacts to `.fna` / `.biom` without QIIME 2 runtime. |
| `pgptracker validate` | Pre-flight schema, ID overlap, NSTI, and MD5 verification. |
| `pgptracker fetch` | Audit and download public ENA/NCBI BioProjects or index local FASTQs. |
| `pgptracker setup` | Configure Conda environments (`pgptracker-phylo.yml` and optional `qiime2`). |
| `pgptracker -i` | Guided interactive CLI menu covering all 20 commands. |

---

## Documentation (GitHub Wiki)

| Topic | Wiki Page |
| :--- | :--- |
| Overview & Navigation | [Home](https://github.com/VivianMello/PGPTracker/wiki/Home) |
| Install & Databases | [Installation and Environments](https://github.com/VivianMello/PGPTracker/wiki/Installation-and-Environments) |
| Walkthrough | [Quick Start](https://github.com/VivianMello/PGPTracker/wiki/Quick-Start) |
| Complete Flags | [CLI Reference](https://github.com/VivianMello/PGPTracker/wiki/CLI-Reference) |
| Schemas & QC | [Input Formats and Validation](https://github.com/VivianMello/PGPTracker/wiki/Input-Formats-and-Validation) |
| Methods & Math | [Methodology and Architecture](https://github.com/VivianMello/PGPTracker/wiki/Methodology-and-Architecture) |
| Figures & GUI | [Stage 3 Visualization and GUI](https://github.com/VivianMello/PGPTracker/wiki/Stage3-Visualization-and-GUI) |
| Validation Metrics | [Benchmarks and Validation](https://github.com/VivianMello/PGPTracker/wiki/Benchmarks-and-Validation) |
| Common Issues | [Troubleshooting and FAQ](https://github.com/VivianMello/PGPTracker/wiki/Troubleshooting-and-FAQ) |
| Future & Citation | [Roadmap v2.0 and Citing](https://github.com/VivianMello/PGPTracker/wiki/Roadmap-v2.0-and-Citing) |

---

## Citing

- **Software (EN):** Mello, V.M. *PGPTracker: Integration of soil metagenomic data for correlation of microbial markers with plant biochemical indicators.* Bachelor's thesis, Universidade Federal do Paraná (UFPR), Palotina, 2025.
- **Software (PT-BR):** Mello, V.M. *PGPTracker: desenvolvimento de uma pipeline bioinformática para predição funcional de promotores de crescimento vegetal.* Trabalho de Conclusão de Curso, UFPR, Palotina, 2025.
- **PLaBAse / mgPGPT:** Patz, S., Gautam, A., Becker, M., et al. (2021), *PLaBAse*; Patz, S., Rauh, M., Gautam, A., Huson, D.H. (2024), *mgPGPT*.
- **Reference tools & databases:** PICRUSt2 (Douglas et al., 2020, *Nature Biotechnology* 38:685-688); Greengenes2 (McDonald et al., 2024, *Nature Biotechnology* 42:715-718).

---

## License and Contact

PGPTracker v1.6.0 is distributed as **source-available for non-commercial academic use** under the [PolyForm Noncommercial License 1.0.0](LICENSE). Third-party attributions, external binary licenses (including `EPA-ng` AGPL-3.0), and PLaBAse redistribution notes appear in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Contact: `vmellomasc@gmail.com`
