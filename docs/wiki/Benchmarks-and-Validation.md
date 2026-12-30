# Benchmarks and Validation

All metrics on this page come from PGPTracker v1.6.0 validation runs executed on `pgptracker-vm` (8 logical CPUs, 62.80 GiB RAM, 0 B swap, disk-backed `$HOME/tmp_work`) using `--profile production` and the external dual-domain database `bac_arc_16s_ko_ext_v1` (manifest SHA-256 `a5e7e6188ef4e33881122050409ec6385287c379ca899b86ca81db40c36eb8ac`).

Only the 10 public validation datasets are reported here. External preprocessing (DADA2, Deblur, Cutadapt, FASTQ transfers) is excluded from PGPTracker profiler totals; internal subprocesses (`hmmalign`, `epa-ng`, `gappa`, `biom`) are labeled inside Stage 1 inference.

## 1. Native QIIME2-Free Taxonomy Parity and `psutil` Profile

Tested at `threads=4`, `--read-orientation auto`, `--confidence 0.7`, against `q2-feature-classifier` (`2025.10.0`).

### Parity Results

| Dataset / Test | ASVs | Classifier | Exact Agreement | Max Abs Diff | Organelles Match | Permutation Invariance |
| :--- | ---: | :--- | :---: | :---: | :---: | :---: |
| Standalone oracle (EMP + edge cases) | 200 | V4 (`auto`/`0.7`, `both`/`0.7`, `auto`/`disable`) | `200/200` (`100.0%`) | `2.76e-14` (`0.0` disable) | n/a | n/a |
| `EMP` (V4 90 nt) | 12,299 | GG2 `2024.09` V4 | `12,299/12,299` (`100.0%`) | `4.66e-14` | `169/169` | `12,299/12,299` (`0.0` diff) |
| `PRJNA435634` (V3-V4) | 8,873 | GG2 `2024.09` Full-Length | `8,873/8,873` (`100.0%`) | `3.95e-13` | `61/61` | `8,873/8,873` (`0.0` diff) |

### Runtime and Memory Profile (`psutil`)

| Dataset | Mode | Wall Time (s) | % Time | Peak RSS (MB / GiB) | CPU Time (s) | CPU% / Avg Cores | Swap Delta |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EMP` (12,299 ASVs) | Legacy QIIME 2 | 207.119 | 64.6% | 22,197.08 MB (21.677 GiB) | 294.92 | 142.4% / 1.424 | 0.0 MB |
| `EMP` (12,299 ASVs) | Native Cold | 52.862 | 16.5% | 2,616.30 MB (2.555 GiB) | 63.12 | 119.4% / 1.194 | 0.0 MB |
| `EMP` (12,299 ASVs) | Native Warm | 30.340 | 9.5% | 406.29 MB (0.397 GiB) | 37.32 | 123.0% / 1.230 | 0.0 MB |
| `EMP` (12,299 ASVs) | Native Perm | 30.220 | 9.4% | 404.85 MB (0.395 GiB) | 37.15 | 122.9% / 1.229 | 0.0 MB |
| `PRJNA435634` (8,873 ASVs) | Legacy QIIME 2 | 223.303 | 35.3% | 21,702.77 MB (21.194 GiB) | 374.51 | 167.7% / 1.677 | 0.0 MB |
| `PRJNA435634` (8,873 ASVs) | Native Cold | 177.517 | 28.1% | 3,158.83 MB (3.085 GiB) | 200.27 | 112.8% / 1.128 | 0.0 MB |
| `PRJNA435634` (8,873 ASVs) | Native Warm | 116.170 | 18.4% | 788.15 MB (0.770 GiB) | 138.81 | 119.5% / 1.195 | 0.0 MB |
| `PRJNA435634` (8,873 ASVs) | Native Perm | 114.717 | 18.2% | 788.21 MB (0.770 GiB) | 136.87 | 119.3% / 1.193 | 0.0 MB |

## 2. Dual-Domain `phylo16s_epang_pic` Inference Parity

### `arc_ref` vs. `castor` Oracle (68 EMP Archaeal ASVs x 6,297 KOs)

| Metric | Observed Value | Gate Threshold | Status |
| :--- | ---: | :--- | :---: |
| `metadata_NSTI` `max_abs_diff` | `2.2204e-16` | `<= 1e-6` | PASS |
| `metadata_NSTI` `MAE` | `1.3782e-17` | `<= 1e-8` | PASS |
| `closest_reference_genome` agreement | `100.00%` (`68/68`) | `>= 99.9%` | PASS |
| `16S_rRNA_Count` `MAE` | `7.9022e-16` | `<= 1e-5` | PASS |
| `16S_rRNA_Count` `max_abs_diff` | `5.3291e-15` | `<= 1e-4` | PASS |
| `KO_predicted` Spearman rho | `0.9999999999999998` | `>= 0.99999` | PASS |
| `KO_predicted` `MAE` | `9.8524e-17` | `<= 1e-4` | PASS |
| `KO_predicted` P/A agreement (`>= 0.5`) | `100.000000%` | `>= 99.9%` | PASS |

### `single_bacteria` Determinism Check (`PRJNA686132`, 1,535 ASVs x 13,793 KOs)

`nsti_max_abs_diff = 0.0`, `r16s_max_abs_diff = 0.0`, `ko_max_abs_diff = 0.0`, exact `closest_reference_genome` match `1,535/1,535`.

### External Shotgun Orthogonal Validation (`PRJNA389786`, n = 22)

Compared against paired shotgun metagenomes (`humann2_ko_unstrat.tsv`, 6,141 shared KOs):

- Within-sample Spearman rho: **median `0.8204`** (mean `0.8156`, range `0.7244` to `0.8475`).
- Presence/Absence: **recall `0.9889`**, **precision `0.6691`**, **F1 `0.7968`**, **Jaccard `0.6638`**.

## 3. Public 10-Dataset Validation Panel

All 10 public datasets are included in the v1.6.0 validation manifest (`EMP`, `PRJNA686132`, `PRJNA949124`, `PRJNA435634`, `PRJNA369551`, `PRJNA970293`, `PRJNA720816`, `PRJNA389786`, `PRJEB33393`, `PRJNA723704`).

| Dataset | `n` | ASVs | GG2 `d__Archaea` Recall | Stage 1 Wall (s) | Conservation Error | Unstrat PERMANOVA |
| :--- | ---: | ---: | :---: | ---: | :---: | :--- |
| `EMP` (Soil, V4 90 nt) | 66 | 12,299 | `66/68` (`97.1%`) | 491.73 | `7.45e-09` | `F=48.84, R2=0.762, p=0.001` |
| `PRJNA686132` (Maize, V4) | 87 | 1,553 | `25/25` (`100.0%`) | 161.75 | `1.49e-08` | `F=6.81, R2=0.198, p=0.001` |
| `PRJNA949124` (Banana, V3-V4) | 60 | 13,172 | `0/0` (n/a) | 581.82 | `3.73e-09` | `F=2.50, R2=0.154, p=0.019` |
| `PRJNA435634` (Sorghum, V3-V4) | 60 | 5,073 | (see NSTI table) | 201.11* | `3.73e-09` | `F=5.76, p=0.013` (2tp subset) |
| `PRJNA389786` (Blueberry, V6-V8) | 22 | 12,394 | `6/6` (`100.0%`) | 757.21 | `4.66e-10` | `F=1.88, R2=0.239, p=0.113` |
| `PRJNA369551` (Drought, V3-V4) | 314 | 22,771 | `16/16` (`100.0%`) | 1,154.59 | `3.73e-09` | `F=46.27, R2=0.130, p=0.001` |
| `PRJNA970293` (Salinity, V4) | 64 | 32,419 | `474/478` (`99.2%`) | 1,472.09 | `3.73e-09` | `F=13.18, R2=0.175, p=0.001` |
| `PRJNA720816` (Potato, 799F R1) | 166 | 7,750 | `10/10` (`100.0%`) | 587.11 | `1.86e-09` | `F=6.13, R2=0.036, p=0.004` |
| `PRJNA723704` (Halophytes, R1 V4) | 36 | 16,262 | `75/75` (`100.0%`) | 377.13 | `9.31e-10` | `F=3.18, R2=0.161, p=0.002` |
| `PRJEB33393` (Wheat) | 35 | Included in cross-dataset plates | Completed | Completed | Completed | Completed |

*\*`PRJNA435634` Stage 1 `201.11 s` refers to the `single_bacteria` inference profile (`--profile production`); `dual_bac_arc` NSTI counts are listed in Section 5.*

## 4. Stage 1 `psutil` Breakdown: EMP `dual_bac_arc` (`-t 4`)

| Step | Wall Time (s) | % Time | Peak RSS (MB / GiB) | CPU Time (s) | CPU% / Avg Cores | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `run` (`phylo16s_epang_pic` total) | 491.73 | 100.0% | 6,844.60 MB (6.68 GiB) | 1,415.74 | 287.9% / 2.88 | Includes KO union merge |
| `run_hmmalign_chunked` (bacteria) | 39.67 | 8.1% | 805.97 MB (0.79 GiB) | 51.17 | 129.0% / 1.29 | Subprocess: `hmmalign` |
| `run_epa_ng_and_graft` (bacteria) | 269.57 | 54.8% | 6,844.60 MB (6.68 GiB) | 1,113.22 | 413.0% / 4.13 | Subprocesses: `epa-ng`, `gappa` |
| `run_marker_and_nsti_hsp` (bacteria) | 1.05 | 0.2% | 195.80 MB (0.19 GiB) | 1.38 | 130.8% / 1.31 | In-process NumPy |
| `run_hmmalign_chunked` (archaea) | 13.86 | 2.8% | 236.93 MB (0.23 GiB) | 17.44 | 125.8% / 1.26 | Subprocess: `hmmalign` |
| `run_epa_ng_and_graft` (archaea) | 9.81 | 2.0% | 463.34 MB (0.45 GiB) | 31.19 | 318.0% / 3.18 | Subprocesses: `epa-ng`, `gappa` |
| `run_marker_and_nsti_hsp` (archaea) | 0.46 | 0.1% | 197.77 MB (0.19 GiB) | 0.56 | 121.4% / 1.21 | In-process NumPy |
| `run_ko_hsp_streaming` (bacteria) | 100.78 | 20.5% | 2,198.16 MB (2.15 GiB) | 130.33 | 129.3% / 1.29 | In-process NumPy/Polars |
| `run_ko_hsp_streaming` (archaea) | 3.86 | 0.8% | 843.96 MB (0.82 GiB) | 5.01 | 129.9% / 1.30 | In-process NumPy/Polars |
| `pgptracker metagenome` | 15.27 | 2.8% | 1,007.84 MB (0.98 GiB) | 49.16 | 322.0% / 3.22 | Subprocess: `biom` |
| `pgptracker merge` | 0.20 | <0.1% | 504.26 MB (0.49 GiB) | 0.42 | 214.0% / 2.14 | In-process Polars |
| `pgptracker unstratify_pgpt` | 0.30 | 0.1% | 619.04 MB (0.60 GiB) | 0.70 | 230.6% / 2.31 | In-process Polars |
| `pgptracker stratify` (`classified_only`) | 12.19 | 2.3% | 2,715.11 MB (2.65 GiB) | 33.59 | 275.6% / 2.76 | In-process Polars |
| `pgptracker stratify --keep-unclassified` | 13.34 | 2.5% | 2,854.34 MB (2.79 GiB) | 37.10 | 278.0% / 2.78 | In-process Polars |
| **Stage 1 Profiled Total** | **533.03** | **100.0%** | **6,844.60 MB (6.68 GiB)** | **1,536.71** | **288.3% / 2.88** | **Swap delta: 0.0 MB** |

## 5. NSTI Threshold Ablation (`1.7` vs `2.0`)

Across 5 public datasets (295 samples, 44,463 placed ASVs):

| Dataset | Placed ASVs | `<= 1.7` Retained | `(1.7, 2.0]` Excluded | `> 2.0` Excluded |
| :--- | ---: | ---: | ---: | ---: |
| `EMP` | 12,297 | 12,282 (`99.878%`) | 13 (`0.106%`) | 2 (`0.016%`) |
| `PRJNA686132` | 1,535 | 1,461 (`95.179%`) | 3 (`0.195%`) | 71 (`4.625%`) |
| `PRJNA949124` | 13,172 | 13,095 (`99.415%`) | 37 (`0.281%`) | 40 (`0.304%`) |
| `PRJNA435634` | 5,068 | 5,031 (`99.270%`) | 12 (`0.237%`) | 25 (`0.493%`) |
| `PRJNA389786` | 12,391 | 12,377 (`99.887%`) | 6 (`0.048%`) | 8 (`0.065%`) |
| **Total** | **44,463** | **44,246 (`99.512%`)** | **71 (`0.160%`)** | **146 (`0.328%`)** |

In the three datasets with pre-filter BIOM tables (15,842,180 reads), `(1.7, 2.0]` accounted for only `2,867` reads (`0.0181%`), primarily `Patescibacteria`. Raising the cutoff to `2.0` added `0.00324%` total Lv3 PGPT mass in `PRJNA686132` and `0.02112%` in `PRJNA435634`, with global Spearman rho `1.00000000`.
