"""
Unit tests for the merge_tax_abun.py module.

Tests two parts:
1. The pure Polars logic in _process_taxonomy_polars.
2. The Polars streaming merge in merge_taxonomy_to_table.

Run with: pytest tests/unit/test_merge.py -v
"""

import gzip
from unittest.mock import patch

import polars as pl
import pytest

from pgptracker.stage1_processing.merge_tax_abun import (
    _process_taxonomy_polars,
    merge_taxonomy_to_table,
)


@pytest.fixture
def mock_lazy_frame() -> pl.LazyFrame:
    """Provides a realistic Polars LazyFrame for taxonomy processing."""
    data = {
        "ASV_ID": ["ASV_1", "ASV_2", "ASV_3", "ASV_4"],
        "SampleA": [10, 0, 5, 8],
        "SampleB": [20, 30, 0, 15],
        "taxonomy": [
            "k__Bacteria; p__Proteobacteria; c__Gammaproteobacteria; o__Enterobacterales; f__Enterobacteriaceae; g__Escherichia; s__coli",
            "k__Bacteria; p__Firmicutes; c__Bacilli; o__Lactobacillales; f__Lactobacillaceae; g__Lactobacillus",
            "k__Archaea; p__Crenarchaeota; c__Thermoprotei; o__Sulfolobales; f__Sulfolobaceae; g__; s__",
            "k__Bacteria; p__Bacteroidota; c__Bacteroidia; o__Bacteroidales; f__Bacteroidaceae; g__Bacteroides; s__fragilis",
        ],
        "confidence": [0.99, 0.95, 0.80, 0.98],
    }
    return pl.DataFrame(data).lazy()


def test_process_taxonomy_polars_logic(mock_lazy_frame):
    """
    Tests _process_taxonomy_polars with a real Polars frame,
    validating splitting, prefix cleaning, and column reordering.
    """
    processed_lazy = _process_taxonomy_polars(mock_lazy_frame)
    result_df = processed_lazy.collect()

    expected_columns = [
        "ASV_ID",
        "Kingdom",
        "Phylum",
        "Class",
        "Order",
        "Family",
        "Genus",
        "Species",
        "SampleA",
        "SampleB",
    ]
    assert result_df.columns == expected_columns

    assert result_df.item(0, "Kingdom") == "Bacteria"
    assert result_df.item(0, "Genus") == "Escherichia"
    assert result_df.item(0, "Species") == "coli"

    assert result_df.item(1, "Genus") == "Lactobacillus"
    assert result_df.item(1, "Species") is None

    assert result_df.item(2, "Genus") is None
    assert result_df.item(2, "Species") is None

    assert result_df.item(3, "ASV_ID") == "ASV_4"
    assert result_df.item(3, "SampleB") == 15


def test_process_taxonomy_polars_gtdb_code_fallback():
    """
    Tests GTDB alphanumeric code fallback in _process_taxonomy_polars:
    alphanumeric or hyphenated placeholder codes are prefixed with the last
    valid Latin ancestor taxon across consecutive levels.
    """
    lf = pl.DataFrame({
        "ASV_ID": ["ASV_GTDB_1", "ASV_GTDB_2", "ASV_GTDB_3"],
        "SampleA": [12.0, 7.0, 3.0],
        "taxonomy": [
            "d__Bacteria; p__Proteobacteria; c__Gammaproteobacteria; o__Burkholderiales; f__UBA11358; g__UBA11358; s__",
            "d__Bacteria; p__Acidobacteriota; c__Vicinamibacteria; o__Vicinamibacterales; f__UBA2999; g__2013-40CM-41-45; s__2013-40CM-41-45 sp001",
            "d__Bacteria; p__Actinomycetota; c__Actinomycetia; o__Mycobacteriales; f__Mycobacteriaceae; g__Mycobacterium; s__",
        ],
        "confidence": [0.95, 0.90, 0.99],
    }).lazy()

    result = _process_taxonomy_polars(lf).collect()

    # Row 0: o__Burkholderiales; f__UBA11358 -> Burkholderiales-UBA11358
    assert result.item(0, "Order") == "Burkholderiales"
    assert result.item(0, "Family") == "Burkholderiales-UBA11358"
    assert result.item(0, "Genus") == "Burkholderiales-UBA11358"
    assert result.item(0, "Species") is None

    # Row 1: consecutive alphanumeric/hyphenated codes inherit the last Latin ancestor (Vicinamibacterales)
    assert result.item(1, "Order") == "Vicinamibacterales"
    assert result.item(1, "Family") == "Vicinamibacterales-UBA2999"
    assert result.item(1, "Genus") == "Vicinamibacterales-2013-40CM-41-45"
    assert result.item(1, "Species") == "Vicinamibacterales-2013-40CM-41-45 sp001"

    # Row 2: purely Latin names are untouched
    assert result.item(2, "Family") == "Mycobacteriaceae"
    assert result.item(2, "Genus") == "Mycobacterium"


def test_merge_taxonomy_to_table_happy_path(tmp_path):
    """Tests end-to-end Polars merge_taxonomy_to_table with real temporary files."""
    seqtab_norm_gz = tmp_path / "seqtab_norm.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy.tsv"
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)

    df_norm = pl.DataFrame({
        "normalized": ["ASV_1", "ASV_2", "ASV_3"],
        "SampleA": [10.0, 0.0, 5.0],
        "SampleB": [20.0, 30.0, 0.0],
    })
    with gzip.open(seqtab_norm_gz, "wb") as f:
        df_norm.write_csv(f, separator="\t")

    taxonomy_tsv.write_text(
        "#OTU/ASV_ID\ttaxonomy\tconfidence\n"
        "ASV_1\tk__Bacteria; p__Proteobacteria; c__Gammaproteobacteria; o__Enterobacterales; f__Enterobacteriaceae; g__Escherichia; s__coli\t0.99\n"
        "ASV_2\tk__Bacteria; p__Firmicutes; c__Bacilli; o__Lactobacillales; f__Lactobacillaceae; g__; s__\t0.95\n",
        encoding="utf-8",
    )

    result_path = merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, output_dir)

    assert result_path == output_dir / "norm_wt_feature_table.tsv"
    assert result_path.exists()

    merged = pl.read_csv(result_path, separator="\t")
    assert merged.height == 3  # Left join preserves ASV_3 with null taxonomy
    assert "OTU/ASV_ID" in merged.columns
    assert "Family" in merged.columns
    assert merged.filter(pl.col("OTU/ASV_ID") == "ASV_1")["Genus"].item() == "Escherichia"
    assert merged.filter(pl.col("OTU/ASV_ID") == "ASV_2")["Genus"].item() is None
    assert merged.filter(pl.col("OTU/ASV_ID") == "ASV_3")["Family"].item() is None


def test_merge_taxonomy_missing_input_fails(tmp_path):
    """Ensures missing input files raise FileNotFoundError."""
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(FileNotFoundError):
        merge_taxonomy_to_table(
            tmp_path / "missing_seqtab.tsv.gz",
            tmp_path / "missing_taxonomy.tsv",
            output_dir,
        )


def test_merge_taxonomy_polars_failure_propagates(tmp_path):
    """Ensures unexpected Polars processing errors propagate cleanly."""
    seqtab_norm_gz = tmp_path / "seqtab_norm.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy.tsv"
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)

    with gzip.open(seqtab_norm_gz, "wb") as f:
        pl.DataFrame({"normalized": ["ASV_1"], "SampleA": [1.0]}).write_csv(f, separator="\t")
    taxonomy_tsv.write_text("#OTU/ASV_ID\ttaxonomy\tconfidence\nASV_1\tk__Bacteria\t0.99\n")

    with patch(
        "pgptracker.stage1_processing.merge_tax_abun._process_taxonomy_polars",
        side_effect=RuntimeError("Polars failed"),
    ):
        with pytest.raises(RuntimeError, match="Polars failed"):
            merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, output_dir)


@pytest.mark.parametrize(
    "header_line",
    [
        "Feature ID\ttaxonomy\tconfidence\n",
        "Feature ID\tTaxon\tConfidence\n",
    ],
)
def test_merge_taxonomy_accepts_feature_id_header(tmp_path, header_line):
    """Verifies merge_taxonomy_to_table accepts 'Feature ID' (both QIIME2 and custom headers)."""
    seqtab_norm_gz = tmp_path / "seqtab_norm.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy.tsv"
    output_dir = tmp_path / "out"
    output_dir.mkdir(parents=True, exist_ok=True)

    df_norm = pl.DataFrame({
        "normalized": ["ASV_1", "ASV_2"],
        "SampleA": [10.0, 5.0],
        "SampleB": [20.0, 15.0],
    })
    with gzip.open(seqtab_norm_gz, "wb") as f:
        df_norm.write_csv(f, separator="\t")

    taxonomy_tsv.write_text(
        header_line
        + "ASV_1\tk__Bacteria; p__Proteobacteria; c__Gammaproteobacteria; o__Enterobacterales; f__Enterobacteriaceae; g__Escherichia; s__coli\t0.99\n"
        + "ASV_2\tk__Bacteria; p__Firmicutes; c__Bacilli; o__Lactobacillales; f__Lactobacillaceae; g__Lactobacillus; s__\t0.95\n",
        encoding="utf-8",
    )

    result_path = merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, output_dir)
    merged = pl.read_csv(result_path, separator="\t")

    assert merged.height == 2
    assert "OTU/ASV_ID" in merged.columns
    assert merged.filter(pl.col("OTU/ASV_ID") == "ASV_1")["Genus"].item() == "Escherichia"
    assert merged.filter(pl.col("OTU/ASV_ID") == "ASV_2")["Genus"].item() == "Lactobacillus"


def test_merge_taxonomy_creates_missing_output_dir(tmp_path):
    """Verifies merge_taxonomy_to_table creates nonexistent nested output directories."""
    seqtab_norm_gz = tmp_path / "seqtab_norm.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy.tsv"
    nested_out = tmp_path / "does_not_exist" / "nested_merge_out"

    with gzip.open(seqtab_norm_gz, "wb") as f:
        pl.DataFrame({"normalized": ["ASV_1"], "SampleA": [5.0]}).write_csv(f, separator="\t")
    taxonomy_tsv.write_text(
        "Feature ID\tTaxon\tConfidence\n"
        "ASV_1\tk__Bacteria; p__Firmicutes; c__Bacilli; o__Bacillales; f__Bacillaceae; g__Bacillus; s__\t0.99\n",
        encoding="utf-8",
    )

    result_path = merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, nested_out)
    assert nested_out.is_dir()
    assert result_path == nested_out / "norm_wt_feature_table.tsv"
    assert result_path.is_file()


def test_merge_taxonomy_without_spaces_and_trailing_semicolon(tmp_path):
    """Regression test for BUG-ST1-002: split ';' without spaces and strip trailing ';' cleanly."""
    seqtab_norm_gz = tmp_path / "seqtab_norm.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy.tsv"
    out_dir = tmp_path / "out_nospace"

    with gzip.open(seqtab_norm_gz, "wb") as f:
        pl.DataFrame({"normalized": ["ASV_1", "ASV_2"], "S1": [10.0, 20.0]}).write_csv(f, separator="\t")
    taxonomy_tsv.write_text(
        "Feature ID\tTaxon\tConfidence\n"
        "ASV_1\td__Bacteria;p__Firmicutes;c__Bacilli;o__Bacillales;f__Bacillaceae;g__Bacillus;s__;\t0.98\n"
        "ASV_2\td__Bacteria;p__Pseudomonadota;c__Gammaproteobacteria;o__Burkholderiales;f__;\t0.95\n",
        encoding="utf-8",
    )

    result_path = merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, out_dir)
    merged = pl.read_csv(result_path, separator="\t")

    r1 = merged.filter(pl.col("OTU/ASV_ID") == "ASV_1")
    assert r1["Kingdom"].item() == "Bacteria"
    assert r1["Phylum"].item() == "Firmicutes"
    assert r1["Family"].item() == "Bacillaceae"
    assert r1["Genus"].item() == "Bacillus"
    assert r1["Species"].item() is None

    r2 = merged.filter(pl.col("OTU/ASV_ID") == "ASV_2")
    assert r2["Order"].item() == "Burkholderiales"
    assert r2["Family"].item() is None


def test_merge_taxonomy_preserves_hash_comment_handling_on_seqtab(tmp_path):
    """Regression test for BUG-ST1-004: leading '#' comment rows before header are skipped safely."""
    seqtab_norm_gz = tmp_path / "seqtab_comment.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy.tsv"
    out_dir = tmp_path / "out_comment"

    with gzip.open(seqtab_norm_gz, "wt", encoding="utf-8") as f:
        f.write("# Constructed from biom file\n")
        f.write("normalized\tS1\n")
        f.write("ASV_1\t42.0\n")
    taxonomy_tsv.write_text(
        "Feature ID\tTaxon\tConfidence\n"
        "ASV_1\td__Bacteria;p__Bacillota;c__Bacilli;o__Bacillales;f__Bacillaceae;g__Bacillus;s__\t0.99\n",
        encoding="utf-8",
    )

    result_path = merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, out_dir)
    merged = pl.read_csv(result_path, separator="\t")
    assert merged.height == 1
    assert merged["OTU/ASV_ID"].item() == "ASV_1"
    assert merged["S1"].item() == pytest.approx(42.0)
    assert merged["Family"].item() == "Bacillaceae"


def test_merge_taxonomy_sparse_over_100_rows_and_leading_zero_ids(tmp_path):
    """Regression test for BUG-ST1-014: >100 zero rows before float, leading-zero IDs, and '#' comment in taxonomy."""
    n_rows = 106
    seqtab_norm_gz = tmp_path / "seqtab_sparse.tsv.gz"
    taxonomy_tsv = tmp_path / "taxonomy_comment.tsv"
    out_dir = tmp_path / "out_sparse_merge"

    with gzip.open(seqtab_norm_gz, "wt", encoding="utf-8") as f:
        f.write("normalized\tS_sparse\n")
        for i in range(1, n_rows + 1):
            val = "12.5" if i == n_rows else "0"
            f.write(f"{i:04d}\t{val}\n")

    tax_lines = ["# QIIME2 taxonomy header comment", "Feature ID\tTaxon\tConfidence"]
    for i in range(1, n_rows + 1):
        tax_lines.append(f"{i:04d}\td__Bacteria;p__Bacillota;c__Bacilli;o__Bacillales;f__Bacillaceae;g__Bacillus;s__\t0.99")
    taxonomy_tsv.write_text("\n".join(tax_lines) + "\n", encoding="utf-8")

    result_path = merge_taxonomy_to_table(seqtab_norm_gz, taxonomy_tsv, out_dir)
    merged = pl.read_csv(result_path, separator="\t", schema_overrides={"OTU/ASV_ID": pl.String})
    assert merged.height == n_rows
    assert merged["OTU/ASV_ID"][0] == "0001"
    assert merged.filter(pl.col("OTU/ASV_ID") == "0106")["S_sparse"].item() == pytest.approx(12.5)

