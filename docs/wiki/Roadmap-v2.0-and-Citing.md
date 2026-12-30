# Roadmap v2.0 and Citing

## 1. Planned Roadmap (v2.0)

Future major releases (v2.0) are planned around four architectural extensions:

1. **Nextflow DSL2 workflow:** Reproducible, container-ready execution across HPC clusters and cloud backends with native caching and resume support.
2. **Whole-genome sequencing (WGS) and MAG integration:** Direct gene-catalog and MAG functional profiling alongside amplicon inference.
3. **Genomic language models (gLMs):** Representation-based functional annotation for uncharacterized soil and rhizosphere taxa with high NSTI.
4. **Neural ODE dynamics:** Longitudinal modeling of microbial community and PGPT trait trajectories across crop phenology and abiotic stress regimes.

## 2. How to Cite PGPTracker

If you use PGPTracker v1.6.0 in academic work, please cite the software thesis along with the core databases and tools used in your run.

### PGPTracker Software

- **English:** Mello, V.M. *PGPTracker: Integration of soil metagenomic data for correlation of microbial markers with plant biochemical indicators.* Bachelor's thesis (Trabalho de Conclusão de Curso), Universidade Federal do Paraná (UFPR), Palotina, 2025.
- **Portuguese (official UFPR record):** Mello, V.M. *PGPTracker: desenvolvimento de uma pipeline bioinformática para predição funcional de promotores de crescimento vegetal.* Trabalho de Conclusão de Curso, Universidade Federal do Paraná (UFPR), Palotina, 2025. [PDF](https://acervodigital.ufpr.br/xmlui/bitstream/handle/1884/101377/R_G_VIVIAN_MELLO_MASCARENHAS.pdf?sequence=1&isAllowed=y).

```bibtex
@thesis{mello2025pgptracker,
  author      = {Mello Mascarenhas, Vivian},
  title       = {{PGPTracker: desenvolvimento de uma pipeline bioinform{\'a}tica para predi{\c{c}}{\~a}o funcional de promotores de crescimento vegetal}},
  type        = {Bachelor's thesis},
  institution = {Universidade Federal do Paran{\'a} (UFPR)},
  address     = {Palotina, Brazil},
  year        = {2025},
  url         = {https://acervodigital.ufpr.br/xmlui/bitstream/handle/1884/101377/R_G_VIVIAN_MELLO_MASCARENHAS.pdf?sequence=1&isAllowed=y}
}
```

### PLaBAse and mgPGPT

- Patz, S., Gautam, A., Becker, M., Ruppel, S., Rodríguez-Palenzuela, P., Huson, D.H. (2021). *PLaBAse: A comprehensive web resource for analyzing the plant growth-promoting potential of plant-associated bacteria.* Submitted / preprint.
- Patz, S., Rauh, M., Gautam, A., Huson, D.H. (2024). *mgPGPT: Metagenomic analysis of plant growth-promoting traits.* Submitted / preprint.

### Reference Databases and External Binaries

- **PICRUSt2 / PICRUSt2-SC reference files:** Douglas, G.M., Maffei, V.J., Zaneveld, J.R., et al. (2020). PICRUSt2 for prediction of metagenome functions. *Nature Biotechnology*, 38, 685-688.
- **Greengenes2:** McDonald, D., et al. (2024). Greengenes2 unifies microbial data in a single reference tree. *Nature Biotechnology*, 42, 715-718.
- **HMMER, EPA-ng, and gappa:** Eddy, S.R. (2011), *PLoS Computational Biology*; Barbera, P., et al. (2019), *Systematic Biology* (EPA-ng); Czech, L., Barbera, P., Stamatakis, A. (2020), *Bioinformatics* (gappa).
- **Optional QIIME 2:** Bolyen, E., Rideout, J.R., Dillon, M.R., et al. (2019). Reproducible, interactive, scalable and extensible microbiome data science using QIIME 2. *Nature Biotechnology*, 37, 852-857.

## 3. Licensing and Governance

- PGPTracker v1.6.0 is **source-available for non-commercial academic use** under the **PolyForm Noncommercial License 1.0.0** (`LICENSE`).
- Third-party notices, including `EPA-ng` (AGPL-3.0), `HMMER 3.1b2` (GPL-3.0), `gappa 0.8.5` (GPL-3.0-only), PICRUSt2-SC reference files (GPL-3.0), Greengenes2 (BSD-3-Clause), and PLaBAse attribution/redistribution notes, are listed in `THIRD_PARTY_NOTICES.md`.
- UFPR institutional co-ownership and PLaBAse redistribution terms must be confirmed before any commercial licensing or public PyPI publication.
- Contact: `vmellomasc@gmail.com`.
