"""Unit tests for pure-Python R/phyloseq export (no R or rpy2 dependency)."""

import polars as pl
import pytest

from pgptracker.stage2_analysis.export_r import export_for_r_phyloseq


def test_export_for_r_phyloseq_unstratified(tmp_path):
    df_raw = pl.DataFrame(
        {
            "Sample": ["S2", "S1", "S_EXTRA"],
            "PGPT_A": [20.0, 10.0, 5.0],
            "PGPT_B": [30.0, 40.0, 15.0],
        }
    )
    df_clr = pl.DataFrame(
        {
            "Sample": ["S1", "S2"],
            "PGPT_A": [-0.693, -0.203],
            "PGPT_B": [0.693, 0.203],
        }
    )
    df_meta = pl.DataFrame(
        {
            "Sample": ["S2", "S1", "S_ONLY_META"],
            "Treatment": ["Treated", "Control", "Control"],
            "pH": [6.8, 6.2, 7.0],
        }
    )

    outputs = export_for_r_phyloseq(df_raw, df_clr, df_meta, tmp_path)

    expected_dir = tmp_path / "exports" / "r_phyloseq"
    assert outputs["export_dir"] == expected_dir
    for key in ("otu_table", "clr_table", "tax_table", "sample_data", "r_script"):
        assert outputs[key].exists()

    otu = pl.read_csv(outputs["otu_table"], separator="\t")
    clr = pl.read_csv(outputs["clr_table"], separator="\t")
    tax = pl.read_csv(outputs["tax_table"], separator="\t")
    meta = pl.read_csv(outputs["sample_data"], separator="\t")

    # Aligned sample order follows CLR table: S1, S2
    assert otu.columns == ["Feature", "S1", "S2"]
    assert clr.columns == ["Feature", "S1", "S2"]
    assert otu["Feature"].to_list() == ["PGPT_A", "PGPT_B"]
    assert otu.filter(pl.col("Feature") == "PGPT_A")["S1"].item() == pytest.approx(10.0)
    assert otu.filter(pl.col("Feature") == "PGPT_A")["S2"].item() == pytest.approx(20.0)
    assert tax.columns == ["Feature", "PGPT"]
    assert meta["Sample"].to_list() == ["S1", "S2"]
    assert meta["Treatment"].to_list() == ["Control", "Treated"]

    r_code = outputs["r_script"].read_text(encoding="utf-8")
    assert "phyloseq::otu_table" in r_code
    assert "ps_raw" in r_code and "ps_clr" in r_code
    non_comment_lines = [
        line for line in r_code.splitlines() if not line.lstrip().startswith("#")
    ]
    assert all("rpy2" not in line.lower() for line in non_comment_lines)


def test_export_for_r_phyloseq_stratified_splits_taxon_and_pgpt(tmp_path):
    df_raw = pl.DataFrame(
        {
            "Sample": ["S1", "S2"],
            "Bacillaceae|NITROGEN_FIXATION": [12.0, 24.0],
            "Rhizobiaceae|IAA_SYNTHESIS": [8.0, 16.0],
        }
    )
    df_clr = pl.DataFrame(
        {
            "Sample": ["S1", "S2"],
            "Bacillaceae|NITROGEN_FIXATION": [0.2, 0.2],
            "Rhizobiaceae|IAA_SYNTHESIS": [-0.2, -0.2],
        }
    )
    df_meta = pl.DataFrame({"Sample": ["S1", "S2"], "Group": ["A", "B"]})

    outputs = export_for_r_phyloseq(df_raw, df_clr, df_meta, tmp_path)
    tax = pl.read_csv(outputs["tax_table"], separator="\t")
    assert tax.columns == ["Feature", "Taxon", "PGPT"]
    assert tax["Taxon"].to_list() == ["Bacillaceae", "Rhizobiaceae"]
    assert tax["PGPT"].to_list() == ["NITROGEN_FIXATION", "IAA_SYNTHESIS"]


def test_export_for_r_phyloseq_zero_overlap_raises(tmp_path):
    df_raw = pl.DataFrame({"Sample": ["S1"], "F1": [10.0]})
    df_clr = pl.DataFrame({"Sample": ["S1"], "F1": [0.0]})
    df_meta = pl.DataFrame({"Sample": ["S99"], "Group": ["A"]})

    with pytest.raises(ValueError, match="zero overlapping samples"):
        export_for_r_phyloseq(df_raw, df_clr, df_meta, tmp_path)


def test_export_for_r_phyloseq_duplicate_metadata_ids_warns_and_keeps_1_to_1(tmp_path, caplog):
    """Duplicate Sample IDs in metadata must warn and deduplicate to stay 1:1 with otu_table.tsv."""
    import logging

    df_raw = pl.DataFrame({"Sample": ["S1", "S2"], "F1": [10.0, 20.0], "F2": [30.0, 40.0]})
    df_clr = pl.DataFrame({"Sample": ["S1", "S2"], "F1": [-0.5, -0.3], "F2": [0.5, 0.3]})
    df_meta = pl.DataFrame(
        {
            "Sample": ["S1", "S1", "S2"],
            "Group": ["Control", "DuplicateIgnored", "Treated"],
        }
    )

    with caplog.at_level(logging.WARNING, logger="pgptracker.stage2_analysis.export_r"):
        outputs = export_for_r_phyloseq(df_raw, df_clr, df_meta, tmp_path)

    assert any("Duplicate Sample ID" in rec.message for rec in caplog.records)
    otu = pl.read_csv(outputs["otu_table"], separator="\t")
    meta = pl.read_csv(outputs["sample_data"], separator="\t")
    assert otu.columns[1:] == ["S1", "S2"]
    assert meta.height == len(otu.columns) - 1
    assert meta["Sample"].to_list() == ["S1", "S2"]
    assert meta["Group"].to_list() == ["Control", "Treated"]
