# PGPTracker v1.6.0 Wiki

Welcome to the official documentation for **PGPTracker v1.6.0**, a Python command-line pipeline and Streamlit explorer that converts 16S rRNA amplicon profiles (ASVs) into predicted KEGG Orthologs (KOs) and PLaBAse Plant Growth-Promoting Traits (PGPTs).

> **Official Title (EN):** PGPTracker: Integration of soil metagenomic data for correlation of microbial markers with plant biochemical indicators
>
> **Official Title (PT-BR):** PGPTracker: desenvolvimento de uma pipeline bioinformática para predição funcional de promotores de crescimento vegetal

PGPTracker is **source-available for non-commercial academic use** under the PolyForm Noncommercial License 1.0.0.

## Pipeline Architecture

```text
FASTQ (optional) -> [denoise: QIIME 2 DADA2/Deblur] -> rep-seqs (.fna/.qza) + feature-table (.biom/.qza)
                                                              |
                                         +--------------------+--------------------+
                                         v                                         v
                      [phylo16s_epang_pic (dual_bac_arc)]              [native_nb.py + qza_io.py]
                      hmmalign -> epa-ng -> gappa -> PIC HSP           QIIME2-free MultinomialNB
                      (external SHA-256 --db-dir)                      (GG2 2024.09 cached .qza)
                                         |                                         |
                                         +--------------------+--------------------+
                                                              v
                      [Organelle Filter (default ON)] -> [Copy-Number Norm & NSTI <= 1.7]
                                                              |
                                         +--------------------+--------------------+
                                         v                                         v
                        Unstratified PGPT (Lv1-Lv5)              ASV-level Stratified PGPT
                                         |                       (--keep-unclassified option)
                                         +--------------------+--------------------+
                                                              v
                      [Stage 2: analysis] CLR/rCLR, Alpha/Beta, Anderson PERMANOVA, KW/MWU (BH-FDR),
                                          Repeated 5x5 CV (RF, Boruta, LassoCV), HTML, MultiQC, R phyloseq
                                                              |
                                         +--------------------+--------------------+
                                         v                                         v
                      [Stage 3: plot ([viz])]                          [gui (Streamlit + Plotly)]
                      15+ figures + Machado CVD QA                     Interactive Data Explorer
```

## Documentation Map

- **Getting Started:** [Installation and Environments](Installation-and-Environments) | [Quick Start](Quick-Start)
- **Usage & Schemas:** [CLI Reference](CLI-Reference) | [Input Formats and Validation](Input-Formats-and-Validation) | [Examples and Drive Guide](Examples-and-Drive-Guide)
- **Science & Outputs:** [Methodology and Architecture](Methodology-and-Architecture) | [Stage 3 Visualization and GUI](Stage3-Visualization-and-GUI) | [Benchmarks and Validation](Benchmarks-and-Validation)
- **Operations & Governance:** [Troubleshooting and FAQ](Troubleshooting-and-FAQ) | [Roadmap v2.0 and Citing](Roadmap-v2.0-and-Citing)

## Key Design Characteristics

- **QIIME2-free by default:** Both `.qza` archive extraction (`qza_io.py`) and Greengenes2 Naive Bayes classification (`native_nb.py`) run in pure Python, NumPy, SciPy, and scikit-learn. QIIME 2 is required only for `denoise` or legacy `--classifier-backend qiime2`.
- **PICRUSt2-free by default:** The `phylo16s_epang_pic` backend calls `hmmalign`, `epa-ng`, and `gappa` directly via `PATH` and performs Phylogenetic Independent Contrasts (PIC) HSP in-process against an external, SHA-256 verified Bacteria + Archaea reference directory.
- **Deterministic and memory-profiled:** Built-in `psutil` profiling (`--profile production`), RAM-budgeted chunking, `--tmp-dir` disk guards, deterministic Anderson (2001) NumPy PERMANOVA, and Repeated 5x5 CV with fixed seeds.
- **Self-contained reporting:** Offline base64 HTML reports (zero external URLs), wide MultiQC exports, R `phyloseq` bundles, and 300 DPI vector/raster figures.

## Public Links

- [Repository](https://github.com/VivianMello/PGPTracker)
- [Bachelor's Thesis PDF (PT-BR, UFPR)](https://acervodigital.ufpr.br/xmlui/bitstream/handle/1884/101377/R_G_VIVIAN_MELLO_MASCARENHAS.pdf?sequence=1&isAllowed=y)
- [Public Examples and Validation Drive](https://drive.google.com/drive/folders/1WjeMhvXvHmz8Vc3jQtuyfnHEMVQSjCVz?usp=drive_link)
- [GUI-Ready Examples Folder (Drive)](https://drive.google.com/drive/folders/14ggom7-fbXKjoI4EgSGLOYFI8Olqk7qn?usp=drive_link)
- [Profiler Validation Folder](https://drive.google.com/drive/folders/1TNR0pnHJR1ou5JVNR4t8hTn1KFgpAz8h?usp=drive_link)
