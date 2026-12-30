# Installation and Environments

PGPTracker v1.6.0 requires **Python 3.10+** (CI runs on Python 3.12). The default workflow requires neither QIIME 2 nor PICRUSt2.

## 1. Python Package Installation

### Core Package (Stage 1, Stage 2, CLI, Streamlit GUI)

```bash
conda create -n pgptracker python=3.12 -y
conda activate pgptracker
pip install pgptracker
```

From a local clone:

```bash
pip install -e .
```

### Optional Stage 3 Visualization Extra (`[viz]`)

Stage 3 publication plots (`pgptracker plot`) depend on `matplotlib>=3.10,<3.12`, `ultraplot[circos]`, `adjustText>=1.4.0`, `pyfonts`, `drawarrow`, `bumplot`, and `pillow>=10.0`.

```bash
pip install "pgptracker[viz]"
```

You can install `[viz]` either inside the main `pgptracker` environment or in a separate plotting environment, since Stage 3 reads finalized Stage 2 TSV/TXT outputs.

## 2. External Phylogenetic Binaries (`PATH`-first)

The default functional inference backend (`phylo16s_epang_pic`) invokes `hmmalign`, `epa-ng`, `gappa`, and `biom` via subprocesses. `biom` is installed automatically with `biom-format` in `requirements.txt`.

The remaining three binaries are pinned in `src/pgptracker/environments/pgptracker-phylo.yml`:

```yaml
name: pgptracker-phylo
channels:
  - conda-forge
  - bioconda
dependencies:
  - hmmer=3.1b2   # GPL-3.0
  - epa-ng=0.3.8  # AGPL-3.0
  - gappa=0.8.5   # GPL-3.0-only
```

Install them directly into your active environment (recommended):

```bash
conda install -c conda-forge -c bioconda hmmer=3.1b2 epa-ng=0.3.8 gappa=0.8.5 -y
```

Alternatively, let PGPTracker create Conda environments using:

```bash
pgptracker setup
```

`pgptracker setup` creates `pgptracker-phylo` and `qiime2-amplicon-2025.10`. Pass `--legacy-picrust2` only if you need the legacy `picrust2.yml` backend.

Verify that all binaries resolve on `PATH`:

```bash
which hmmalign epa-ng gappa biom
hmmalign -h | head -n 2
epa-ng --version
gappa --version
```

## 3. External Dual-Domain 16S Reference Database

Reference trees, MSAs, HMMs, and KO trait tables live strictly outside the repository and Python wheel.

### Download and Build (Recommended)

```bash
pgptracker db build \
  --out-dir "$HOME/pgptracker_dbs/bac_arc_16s_ko_ext_v1" \
  --download-manifest
```

This downloads the 12 verified PICRUSt2-SC `v2.6.2` (`2024-12-04`) assets (Bacteria + Archaea) over HTTPS, checks alignment columns and HMM match states, computes SHA-256 digests, and writes `db_manifest.json`.

### Build from a Local Directory

```bash
pgptracker db build \
  --out-dir "$HOME/pgptracker_dbs/bac_arc_16s_ko_ext_v1" \
  --from-dir /path/to/local/picrust2_default_files
```

Use `--domains bacteria` if you only want a single-domain reference.

### Configure Environment Variable and Verify

```bash
export PGPTRACKER_DB_DIR="$HOME/pgptracker_dbs/bac_arc_16s_ko_ext_v1"
pgptracker db verify --db-dir "$PGPTRACKER_DB_DIR"
```

When `--db-dir` is omitted from `process` or `infer`, PGPTracker reads `$PGPTRACKER_DB_DIR`.

## 4. Disk-Backed Temporary Directory (`--tmp-dir`)

On Linux servers where `/tmp` is a RAM-backed `tmpfs`, large `hmmalign` and `epa-ng` intermediates can consume memory. Set a disk-backed temporary directory:

```bash
mkdir -p "$HOME/tmp_work"
export TMPDIR="$HOME/tmp_work" TEMP="$HOME/tmp_work" TMP="$HOME/tmp_work"
```

Pass `--tmp-dir "$HOME/tmp_work"` to `process`, `infer`, `classify`, `metagenome`, or `denoise`. Add `--strict-tmp-disk` to fail immediately if the resolved path sits on `tmpfs` or `ramfs`.

## 5. Greengenes2 Taxonomy Classifier Cache

When `--classifier-qza` is omitted, `pgptracker classify` and `pgptracker process` automatically download and cache the requested Greengenes2 `2024.09` Naive Bayes `.qza` classifier (`v4` or `full-length`) in the user cache directory (`appdirs.user_cache_dir("PGPTracker", "PGPTracker")`). On first use with the native backend, weights are converted once into memory-mapped arrays and reused on subsequent runs.

## 6. Optional QIIME 2 Environment

QIIME 2 is **not** needed for default classification (`--classifier-backend native`) or `.qza` reading (`qza_io.py`). Install it only if you plan to run:

- `pgptracker denoise` (DADA2, Deblur, optional Cutadapt trimming from raw FASTQs)
- `pgptracker classify --classifier-backend qiime2` (legacy subprocess wrapper)

```bash
conda env create -n qiime2-amplicon-2025.10 -f src/pgptracker/environments/qiime2-amplicon-2025.10.yml
```
