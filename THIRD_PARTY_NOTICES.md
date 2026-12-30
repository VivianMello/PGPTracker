# Third-Party Notices and Attribution

This document lists the license terms, external tools, runtime reference databases, and bundled resources used by PGPTracker v1.6.0.

## 1. PGPTracker Software License

PGPTracker v1.6.0 is source-available for non-commercial academic use under the **PolyForm Noncommercial License 1.0.0**. See [`LICENSE`](LICENSE) for the full text.

- Copyright (c) 2026 Vivian Mello Mascarenhas, Universidade Federal do Paraná (UFPR).
- Official contact: `vmellomasc@gmail.com`.
- **Institutional Governance Notice:** Before any commercial licensing, dual-licensing, or public PyPI publication, confirm Universidade Federal do Paraná (UFPR) institutional co-ownership and technology-transfer requirements.

## 2. Bundled Functional Mapping Table

- **File:** `src/pgptracker/databases/pathways_plabase.txt` (1.55 MB)
- **Source:** PLaBAse / mgPGPT functional trait hierarchy (University of Tübingen, Germany).
- **Mandatory Academic Citations:**
  - Patz, S., Gautam, A., Becker, M., Ruppel, S., Rodríguez-Palenzuela, P., Huson, D.H. (2021). PLaBAse: A comprehensive web resource for analyzing the plant growth-promoting potential of plant-associated bacteria. Preprint / submitted.
  - Patz, S., Rauh, M., Gautam, A., Huson, D.H. (2024). mgPGPT: Metagenomic analysis of plant growth-promoting traits. Preprint / submitted.
- **Terms and Notice:** Included for non-commercial academic functional mapping across PLaBAse hierarchical levels (Lv1 through Lv5). Confirm upstream redistribution permissions with the PLaBAse maintainers before publishing wheels to PyPI or distributing PGPTracker under commercial terms.

## 3. User-Staged External Runtime Databases (Outside Repo and Wheel)

PGPTracker does not bundle phylogenetic reference trees, alignments, HMM profiles, KO trait tables, or taxonomic classifier artifacts inside this repository or its Python wheels. Users stage them externally at runtime.

### 3.1 Dual-Domain 16S Reference Database (`pgptracker db build`)

Staged via `pgptracker db build --out-dir <DIR> --download-manifest` (or `--from-dir <LOCAL_DIR>`) with SHA-256 verification recorded in `db_manifest.json`.

- **Upstream source:** PICRUSt2-SC `v2.6.2` (`2024-12-04`) reference assets (`https://github.com/picrust/picrust2`).
- **License:** GPL-3.0.
- **Contents:** 26,868 bacterial tips (`bac_ref`, 1,578 alignment columns, 1,529 HMM match states, 13,793 KOs) and 1,002 archaeal tips (`arc_ref`, 1,508 alignment columns, 1,474 HMM match states, 6,297 KOs), yielding a union of 14,106 KO columns.
- **Underlying attributions:** Users must comply with original upstream terms for reference genome assemblies, EggNOG annotations, KEGG Ortholog definitions, and MetaCyc functional ontologies.
- **Citation:** Douglas, G.M., Maffei, V.J., Zaneveld, J.R., et al. (2020). PICRUSt2 for prediction of metagenome functions. *Nature Biotechnology*, 38, 685-688.

### 3.2 Greengenes2 2024.09 Naive Bayes Classifiers (Runtime Cache)

Downloaded on demand into the user cache directory by `pgptracker classify` or `pgptracker process` when `--classifier-qza` is omitted.

- **Verified presets:** `v4` (`2024.09.backbone.v4.nb.qza`) and `full-length` (`2024.09.backbone.full-length.nb.qza`).
- **License:** BSD-3-Clause.
- **Citation:** McDonald, D., et al. (2024). Greengenes2 unifies microbial data in a single reference tree. *Nature Biotechnology*, 42, 715-718.

## 4. External PATH-Invoked Binaries (Never Bundled)

PGPTracker invokes these external executables via subprocesses using `PATH`-first discovery. None of these binaries are bundled in the repository or wheel. A Conda environment recipe for the phylogenetic tools is provided at `src/pgptracker/environments/pgptracker-phylo.yml`.

| Tool / Version | License | Invocation Scope | Compliance Note |
| :--- | :--- | :--- | :--- |
| `HMMER 3.1b2` (`hmmalign`) | GPL-3.0 | Stage 1 alignment in `phylo16s_epang_pic` | Invoked as an external CLI process. HMMER >= 3.2 uses BSD-3-Clause; PGPTracker targets 3.1b2 for parity. |
| `EPA-ng 0.3.8` (`epa-ng`) | AGPL-3.0 | Stage 1 phylogenetic placement | Invoked as an external CLI process. Operators deploying PGPTracker as a networked service or SaaS must review AGPL-3.0 Section 13 source-availability obligations. |
| `gappa 0.8.5` (`gappa`) | GPL-3.0-only | Stage 1 JPlace grafting (`gappa examine graft`) | Invoked as an external CLI process. |
| `biom-format` (`biom`) | BSD-3-Clause | Stage 1 BIOM/TSV conversion | Core Python dependency providing the `biom` CLI. |
| `QIIME 2` (`qiime`, optional) | BSD-3-Clause | Optional: `pgptracker denoise` (DADA2/Deblur/Cutadapt) or legacy `--classifier-backend qiime2` | Not required for default QIIME2-free `process` / `classify` runs. |

## 5. Core Python and Optional `[viz]` Runtime Libraries

### 5.1 Core Dependencies (`requirements.txt`)

- Data and numerics: `numpy` (BSD-3-Clause), `pandas` (BSD-3-Clause), `polars` (MIT).
- Bioinformatics: `biom-format` (BSD-3-Clause), `bioservices` (BSD-3-Clause).
- Statistics and machine learning: `scipy` (BSD-3-Clause), `scikit-learn` (BSD-3-Clause), `statsmodels` (BSD-3-Clause), `scikit-bio` (BSD-3-Clause), `patsy` (BSD-2-Clause), `boruta` (BSD-3-Clause).
- Visualization and GUI: `matplotlib` (PSF-based), `seaborn` (BSD-3-Clause), `plotly` (MIT), `streamlit` (Apache-2.0).
- Utilities: `pyyaml` (MIT), `tqdm` (MPL-2.0/MIT), `appdirs` (MIT), `setuptools` (MIT), `psutil` (BSD-3-Clause), `requests` (Apache-2.0).

### 5.2 Optional Stage 3 Visualization Dependencies (`pip install "pgptracker[viz]"`)

- `matplotlib>=3.10,<3.12` (PSF-based)
- `ultraplot[circos]` / `pycirclize` (MIT)
- `adjustText>=1.4.0` (MIT)
- `pyfonts` (MIT)
- `drawarrow` (MIT)
- `bumplot` (MIT)
- `pillow>=10.0` (HPND / MIT-CMU)
- **Typography:** `Inter` font family, loaded via `pyfonts`, licensed under the SIL Open Font License 1.1 (OFL-1.1).

## 6. Clean-Room Implementation Statement

The default taxonomy classifier (`src/pgptracker/taxonomy/native_nb.py`), `.qza` archive reader (`src/pgptracker/utils/qza_io.py`), and phylogenetic inference backend (`src/pgptracker/inference/`) are clean-room implementations that do not copy source code, docstrings, or helper names from QIIME 2 or PICRUSt2.
