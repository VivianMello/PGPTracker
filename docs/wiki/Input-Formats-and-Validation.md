# Input Formats and Validation

This page documents the file schemas expected by PGPTracker v1.6.0 and how `pgptracker validate` and `pgptracker fetch` check input integrity before compute-heavy runs.

## 1. Stage 1 Inputs (`process`, `infer`, `classify`)

| Input | Accepted Formats | Notes |
| :--- | :--- | :--- |
| Representative sequences (`--rep-seqs`) | `.qza` (`FeatureData[Sequence]`), `.fna`, `.fasta` | `.qza` archives are extracted by pure-Python `src/pgptracker/utils/qza_io.py` with symlink-escape rejection. |
| Feature table (`--feature-table`) | `.qza` (`FeatureTable[Frequency]`), `.biom` | Standard HDF5 or JSON BIOM table. |
| Custom classifier (`--classifier-qza`) | `.qza` (`TaxonomicClassifier`) | Must contain a `HashingVectorizer` + `MultinomialNB` pipeline for the default `native` backend. |
| Raw FASTQ manifest (`denoise --manifest`) | QIIME 2 `Phred33V2` TSV | Must use Unix LF (`\n`) line endings (never CRLF `\r\n`). |

## 2. Stage 2 Inputs (`analysis`, `clr`)

### Wide `D x N` (Features x Samples, default for unstratified outputs)

```tsv
Lv3	S001	S002	S003
NITROGEN_ACQUISITION	12450.2	11980.5	13120.0
PHOSPHATE_SOLUBILIZATION	8420.1	9102.4	7980.8
```

### Wide `N x D` (Samples x Features)

```tsv
Sample	Feature_A	Feature_B
001	12.5	4.2
002	9.1	7.8
```

### Stratified and Long Formats

- **Stratified (`--input-format stratified`):** Accepts the ASV-level Taxon x Function x Sample table emitted by `pgptracker process --stratified` (or `pgptracker stratify`). Literal `|` characters inside taxon names are disambiguated using `rsplit("|", 1)` when parsing `Taxon|PGPT`.
- **Long (`--input-format long`):** One row per Sample x Feature observation with columns specified by `--sample-col` (default `Sample`) and `--value-col` (default `Total_PGPT_Abundance`).

### Sample Metadata (`-m, --metadata`)

Tab-separated file with a sample ID column (`#SampleID` by default; override with `--metadata-id-col`).

- **Leading-zero IDs preserved:** Polars readers enforce `pl.String` overrides for ID columns alongside `infer_schema_length=None` and `try_parse_dates=False`, so numeric-looking sample IDs such as `"001"` and `"002"` never lose leading zeros during joins.
- **Duplicate sample IDs rejected:** `validate_dataset`, Stage 2 statistics, PERMANOVA, and ML loaders raise explicit errors on duplicate metadata sample IDs to prevent silent row multiplication.
- **Missing values:** `"NA"`, `"nan"`, `"NaN"`, `"null"`, and empty strings are parsed as missing values.

## 3. Pre-Flight Validation (`pgptracker validate`)

By default, `pgptracker validate` prints findings as non-blocking notices (`[OK (non-blocking)]` when zero errors and zero warnings occur). Add `--strict` to exit with code `1` on objective errors (missing or empty files, MD5 mismatches, zero sample ID overlap, missing required columns, or duplicate metadata sample IDs).

```bash
pgptracker validate \
  -i results_s1/unstratified_pgpt_Lv3_abundances.tsv \
  -m metadata.tsv \
  --marker-nsti results_s1/picrust2_intermediates/marker_nsti_predicted.tsv.gz \
  --group-col Treatment \
  --target-col Treatment \
  --strict
```

## 4. Public BioProject Acquisition (`pgptracker fetch`)

`pgptracker fetch` queries ENA and NCBI BioProject metadata to audit run assays (`16S`, `ITS_OR_FUNGI`, `WGS`, `OTHER_AMPLICON`), library layouts (`PAIRED`, `SINGLE`), estimated download size, and regional hints before downloading any FASTQ files.

- **Dry-run by default:** Without `--download`, `fetch` writes `fetch_plan.tsv`, `metadata_raw.tsv`, `metadata_clean.tsv`, and `dataset_audit_report.json` with Unix LF (`\n`) line endings.
- **Parallel verified downloads:** With `--download --workers 4`, FASTQs download concurrently with MD5 verification, automatic sticky ENA HTTP fallback if port `443` refuses connections, and automatic `.part` reset recovery on HTTP `416`.
- **Jurisdiction review notice:** Studies whose metadata indicate Brazilian origin trigger an automatic `[SISGEN]` review notice in stdout and `dataset_audit_report.json`.
- **Local FASTQ scanning:** Use `--local-dir /path/to/fastqs` to build a LF-formatted `pgptracker_manifest.tsv` and `metadata_template.tsv` without network access.
