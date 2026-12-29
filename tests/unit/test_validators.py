"""
Unit tests for validators module.

Run with: pytest tests/unit/test_validators.py -v
"""

import pytest
from pathlib import Path
import tempfile
from pgptracker.utils.validator import validate_inputs, ValidationError

@pytest.fixture
def temp_dir():
    """Creates a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def valid_fasta_file(temp_dir):
    """Creates a valid FASTA file for testing."""
    fasta_path = temp_dir / "rep_seqs.fna"
    with open(fasta_path, 'w') as f:
        f.write(">ASV_001\n")
        f.write("ATCGATCGATCG\n")
        f.write(">ASV_002\n")
        f.write("GCTAGCTAGCTA\n")
    return fasta_path


@pytest.fixture
def valid_biom_file(temp_dir):
    """Creates a valid BIOM file (just a non-empty file for testing)."""
    biom_path = temp_dir / "feature_table.biom"
    biom_path.write_text("dummy biom content")
    return biom_path


@pytest.fixture
def valid_qza_sequences(temp_dir):
    """Creates a mock .qza sequences file."""
    qza_path = temp_dir / "rep_seqs.qza"
    qza_path.write_text("dummy qza content")
    return qza_path


@pytest.fixture
def valid_qza_table(temp_dir):
    """Creates a mock .qza feature table file."""
    qza_path = temp_dir / "feature_table.qza"
    qza_path.write_text("dummy qza content")
    return qza_path


@pytest.fixture
def empty_file(temp_dir):
    """Creates an empty file."""
    empty_path = temp_dir / "empty.fna"
    empty_path.touch()
    return empty_path


class TestValidateInputsSuccess:
    """Tests for successful validation scenarios."""
    
    def test_valid_fasta_and_biom(self, valid_fasta_file, valid_biom_file, temp_dir):
        """Test with valid .fna and .biom files."""
        output_dir = temp_dir / "output"
        
        result = validate_inputs(
            str(valid_fasta_file),
            str(valid_biom_file),
            str(output_dir)
        )
        
        assert result['sequences'] == valid_fasta_file
        assert result['table'] == valid_biom_file
        assert result['output'] == output_dir
        assert result['seq_format'] == 'fasta'
        assert result['table_format'] == 'biom'
        assert output_dir.exists()
        assert output_dir.is_dir()
    
    def test_valid_qza_files(self, valid_qza_sequences, valid_qza_table, temp_dir):
        """Test with valid .qza files for both inputs."""
        output_dir = temp_dir / "output"
        
        result = validate_inputs(
            str(valid_qza_sequences),
            str(valid_qza_table),
            str(output_dir)
        )
        
        assert result['sequences'] == valid_qza_sequences
        assert result['table'] == valid_qza_table
        assert result['seq_format'] == 'qza'
        assert result['table_format'] == 'qza'
        assert output_dir.exists()
    
    def test_creates_output_directory(self, valid_fasta_file, valid_biom_file, temp_dir):
        """Test that output directory is created if it doesn't exist."""
        output_dir = temp_dir / "new" / "nested" / "output"
        
        assert not output_dir.exists()
        
        result = validate_inputs(
            str(valid_fasta_file),
            str(valid_biom_file),
            str(output_dir)
        )
        
        assert output_dir.exists()
        assert output_dir.is_dir()
        assert result['output'] == output_dir
    
    def test_existing_output_directory(self, valid_fasta_file, valid_biom_file, temp_dir):
        """Test with existing output directory."""
        output_dir = temp_dir / "existing"
        output_dir.mkdir()
        
        result = validate_inputs(
            str(valid_fasta_file),
            str(valid_biom_file),
            str(output_dir)
        )
        
        assert result['output'] == output_dir
    
    def test_fasta_extension_variants(self, valid_biom_file, temp_dir):
        """Test that all FASTA extensions are accepted (.fna, .fasta, .fa)."""
        output_dir = temp_dir / "output"
        
        for ext in ['.fna', '.fasta', '.fa']:
            seq_file = temp_dir / f"sequences{ext}"
            seq_file.write_text(">seq1\nATCG\n")
            
            result = validate_inputs(
                str(seq_file),
                str(valid_biom_file),
                str(output_dir)
            )
            
            assert result['seq_format'] == 'fasta'


class TestValidateInputsSequenceErrors:
    """Tests for sequence file validation errors."""
    
    def test_sequences_not_found(self, valid_biom_file, temp_dir):
        """Test with non-existent sequences file."""
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                "nonexistent.fna",
                str(valid_biom_file),
                str(output_dir)
            )
        
        assert "not found" in str(exc_info.value).lower()
        assert "nonexistent.fna" in str(exc_info.value)
    
    def test_sequences_empty_file(self, empty_file, valid_biom_file, temp_dir):
        """Test with empty sequences file."""
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(empty_file),
                str(valid_biom_file),
                str(output_dir)
            )
        
        assert "empty" in str(exc_info.value).lower()
        assert "sequences" in str(exc_info.value).lower()
    
    def test_sequences_invalid_extension(self, valid_biom_file, temp_dir):
        """Test with invalid sequences file extension."""
        invalid_file = temp_dir / "sequences.txt"
        invalid_file.write_text("some content")
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(invalid_file),
                str(valid_biom_file),
                str(output_dir)
            )
        
        assert "invalid" in str(exc_info.value).lower()
        assert ".txt" in str(exc_info.value)
    
    def test_sequences_is_directory(self, valid_biom_file, temp_dir):
        """Test when sequences path is a directory, not a file."""
        seq_dir = temp_dir / "sequences_dir"
        seq_dir.mkdir()
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(seq_dir),
                str(valid_biom_file),
                str(output_dir)
            )
        
        assert "not a file" in str(exc_info.value).lower()


class TestValidateInputsTableErrors:
    """Tests for feature table validation errors."""
    
    def test_table_not_found(self, valid_fasta_file, temp_dir):
        """Test with non-existent feature table."""
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(valid_fasta_file),
                "nonexistent.biom",
                str(output_dir)
            )
        
        assert "not found" in str(exc_info.value).lower()
        assert "nonexistent.biom" in str(exc_info.value)
    
    def test_table_invalid_extension(self, valid_fasta_file, temp_dir):
        """Test with invalid feature table extension."""
        invalid_table = temp_dir / "table.txt"
        invalid_table.write_text("some content")
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(valid_fasta_file),
                str(invalid_table),
                str(output_dir)
            )
        
        assert "invalid" in str(exc_info.value).lower()
        assert "table" in str(exc_info.value).lower()
    
    def test_table_empty_file(self, valid_fasta_file, temp_dir):
        """Test with empty feature table file."""
        empty_table = temp_dir / "table.biom"
        empty_table.touch()
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(valid_fasta_file),
                str(empty_table),
                str(output_dir)
            )
        
        assert "empty" in str(exc_info.value).lower()


class TestValidateInputsFormatMismatch:
    """Tests for format compatibility errors."""
    
    def test_qza_sequences_with_biom_table(self, valid_qza_sequences, valid_biom_file, temp_dir):
        """Test format mismatch: .qza sequences with .biom table."""
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(valid_qza_sequences),
                str(valid_biom_file),
                str(output_dir)
            )
        
        error_msg = str(exc_info.value).lower()
        assert "mismatch" in error_msg
        assert ".qza" in str(exc_info.value)
        assert ".biom" in str(exc_info.value)
    
    def test_fasta_sequences_with_qza_table(self, valid_fasta_file, valid_qza_table, temp_dir):
        """Test format mismatch: .fna sequences with .qza table (Gemini's bug catch)."""
        output_dir = temp_dir / "output"
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(valid_fasta_file),
                str(valid_qza_table),
                str(output_dir)
            )
        
        error_msg = str(exc_info.value).lower()
        assert "mismatch" in error_msg
        assert ".fna" in str(exc_info.value) or ".fasta" in str(exc_info.value)
        assert ".qza" in str(exc_info.value)


class TestValidateInputsOutputErrors:
    """Tests for output directory validation errors."""
    
    def test_output_is_file_not_directory(self, valid_fasta_file, valid_biom_file, temp_dir):
        """Test when output path exists but is a file, not a directory."""
        output_file = temp_dir / "output.txt"
        output_file.write_text("content")
        
        with pytest.raises(FileExistsError):
            validate_inputs(
                str(valid_fasta_file),
                str(valid_biom_file),
                str(output_file)
            )


class TestValidateInputsMultipleErrors:
    """Tests for scenarios with multiple validation errors."""
    
    def test_all_files_invalid(self, temp_dir):
        """Test when all inputs are invalid."""
        output_file = temp_dir / "output.txt"
        output_file.write_text("content")
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                "nonexistent_seqs.fna",
                "nonexistent_table.biom",
                str(output_file)
            )
        
        error_msg = str(exc_info.value).lower()
        # Should contain errors about both files
        assert "sequences" in error_msg or "seqs" in error_msg
        assert "table" in error_msg
    
    def test_combines_all_error_messages(self, empty_file, temp_dir):
        """Test that all errors are reported together."""
        output_file = temp_dir / "output.txt"
        output_file.write_text("content")
        
        with pytest.raises(ValidationError) as exc_info:
            validate_inputs(
                str(empty_file),
                "nonexistent.biom",
                str(output_file)
            )
        
        error_msg = str(exc_info.value)
        # Should contain multiple error messages (bullet points)
        assert error_msg.count('-') >= 2  # At least 2 bullet points
        assert "empty" in error_msg.lower()
        assert "not found" in error_msg.lower()


class TestValidateInputsReturnValues:
    """Tests for correct return value structure."""
    
    def test_return_structure(self, valid_fasta_file, valid_biom_file, temp_dir):
        """Test that return dictionary has correct structure."""
        output_dir = temp_dir / "output"
        
        result = validate_inputs(
            str(valid_fasta_file),
            str(valid_biom_file),
            str(output_dir)
        )
        
        # Check all expected keys exist
        assert 'sequences' in result
        assert 'table' in result
        assert 'output' in result
        assert 'seq_format' in result
        assert 'table_format' in result
        
        # Check types
        assert isinstance(result['sequences'], Path)
        assert isinstance(result['table'], Path)
        assert isinstance(result['output'], Path)
        assert isinstance(result['seq_format'], str)
        assert isinstance(result['table_format'], str)
        
        # Check format values
        assert result['seq_format'] in ['qza', 'fasta']
        assert result['table_format'] in ['qza', 'biom']


class TestValidateDatasetAndCLI:
    """Tests for validate_dataset and `pgptracker validate` (warning vs --strict)."""

    def test_default_warning_mode_never_blocks_and_strict_blocks_objective_errors(self, tmp_path):
        from pgptracker.utils.validator import validate_dataset, compute_file_md5

        tbl = tmp_path / "pgpt.tsv"
        meta = tmp_path / "meta.tsv"
        tbl.write_text("Lv3\tS1\tS2\nP1\t10\t20\n", encoding="utf-8")
        # Zero ID overlap with table
        meta.write_text("#SampleID\tGroup\nS99\tA\nS100\tB\n", encoding="utf-8")

        md5_file = tmp_path / "checksums.md5"
        md5_file.write_text(f"deadbeef000000000000000000000000  {tbl.name}\n", encoding="utf-8")

        # Default (warning) mode: non-blocking (exit_code == 0)
        rep_warn = validate_dataset(
            input_table=tbl,
            metadata=meta,
            group_col="MissingCol",
            md5_file=md5_file,
            strict=False,
        )
        assert rep_warn.passed is True
        assert rep_warn.exit_code == 0
        assert len(rep_warn.errors) >= 3  # invalid MD5, missing group_col, zero intersection

        # Strict mode: fails on objective errors (exit_code == 1)
        rep_strict = validate_dataset(
            input_table=tbl,
            metadata=meta,
            group_col="MissingCol",
            md5_file=md5_file,
            strict=True,
        )
        assert rep_strict.passed is False
        assert rep_strict.exit_code == 1
        summary = rep_strict.format_summary()
        assert "MD5 mismatch" in summary
        assert "MissingCol" in summary
        assert "Zero sample ID intersection" in summary

        # Valid MD5 + matching IDs + valid column passes in strict mode
        good_meta = tmp_path / "good_meta.tsv"
        good_meta.write_text("#SampleID\tGroup\nS1\tA\nS2\tB\n", encoding="utf-8")
        good_md5 = tmp_path / "good.md5"
        good_md5.write_text(f"{compute_file_md5(tbl)}  {tbl.name}\n", encoding="utf-8")
        rep_ok = validate_dataset(
            input_table=tbl,
            metadata=good_meta,
            group_col="Group",
            md5_file=good_md5,
            strict=True,
        )
        assert rep_ok.passed is True
        assert rep_ok.exit_code == 0
        assert rep_ok.errors == []

    def test_informational_warnings_never_fail_even_in_strict_mode(self, tmp_path):
        """Low sample retention (<50%), high NSTI, proportions, and class imbalance are warnings only."""
        from pgptracker.utils.validator import validate_dataset

        # Proportions (<= 1.0), 10 samples in table, only 3 in metadata (30% retention)
        tbl = tmp_path / "proportions.tsv"
        header = "\t".join(["Lv3"] + [f"S{i}" for i in range(1, 11)])
        row1 = "\t".join(["P1"] + ["0.25"] * 10)
        row2 = "\t".join(["P2"] + ["0.75"] * 10)
        tbl.write_text(f"{header}\n{row1}\n{row2}\n", encoding="utf-8")

        # Severe class imbalance (10:1)
        meta_lines = ["#SampleID\tGroup", "S1\tA", "S2\tA", "S3\tA"] + [
            f"S_extra_{i}\tA" for i in range(7)
        ] + ["S_minor\tB"]
        meta = tmp_path / "meta.tsv"
        meta.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

        # High NSTI (100% above 1.7)
        nsti = tmp_path / "marker_nsti.tsv"
        nsti.write_text("sequence\t16S_rRNA_Count\tmetadata_NSTI\nASV1\t2\t2.5\nASV2\t1\t3.1\n", encoding="utf-8")

        rep = validate_dataset(
            input_table=tbl,
            metadata=meta,
            marker_nsti=nsti,
            group_col="Group",
            strict=True,
        )
        assert rep.passed is True
        assert rep.exit_code == 0
        assert rep.errors == []
        joined_warnings = "\n".join(rep.warnings).lower()
        assert "proportion" in joined_warnings
        assert "retention" in joined_warnings
        assert "imbalance" in joined_warnings
        assert "nsti" in joined_warnings

    def test_cli_validate_subcommand(self, tmp_path):
        from pgptracker.cli.cli import create_parser

        missing = tmp_path / "does_not_exist.tsv"
        parser = create_parser()

        args_warn = parser.parse_args(["validate", "-i", str(missing)])
        assert args_warn.func(args_warn) == 0

        args_strict = parser.parse_args(["validate", "-i", str(missing), "--strict"])
        assert args_strict.func(args_strict) == 1

    def test_validate_dataset_biom_comment_header_csv_nsti_and_non_numeric_guard(self, tmp_path):
        """
        Verifies validate_dataset handles:
        - BIOM '# Constructed from biom file' + '#OTU ID' header lines
        - Comma-separated .csv feature tables and metadata
        - '#' comment lines in marker_nsti files
        - Non-numeric abundance columns recorded as structured validation errors (no crash)
        """
        from pgptracker.utils.validator import validate_dataset

        # 1. BIOM-converted TSV with '# Constructed from biom file' and '#OTU ID'
        biom_tsv = tmp_path / "biom_table.tsv"
        biom_tsv.write_text(
            "# Constructed from biom file\n"
            "#OTU ID\tS1\tS2\n"
            "ASV1\t10\t20\n"
            "ASV2\t30\t40\n",
            encoding="utf-8",
        )
        meta_csv = tmp_path / "meta.csv"
        meta_csv.write_text("#SampleID,Group\nS1,Control\nS2,Treated\n", encoding="utf-8")
        nsti_tsv = tmp_path / "marker_nsti.tsv"
        nsti_tsv.write_text(
            "# PICRUSt2 marker NSTI predictions\n"
            "sequence\t16S_rRNA_Count\tmetadata_NSTI\n"
            "ASV1\t2\t0.15\n"
            "ASV2\t1\t0.42\n",
            encoding="utf-8",
        )

        rep_biom = validate_dataset(
            input_table=biom_tsv,
            metadata=meta_csv,
            marker_nsti=nsti_tsv,
            group_col="Group",
            strict=True,
        )
        assert rep_biom.passed is True
        assert rep_biom.errors == []

        # 2. Comma-delimited .csv wide table
        tbl_csv = tmp_path / "pgpt.csv"
        tbl_csv.write_text("Lv3,S1,S2\nP1,12,24\nP2,18,36\n", encoding="utf-8")
        rep_csv = validate_dataset(
            input_table=tbl_csv,
            metadata=meta_csv,
            group_col="Group",
            strict=True,
        )
        assert rep_csv.passed is True
        assert rep_csv.errors == []

        # 3. Non-numeric column in wide D_N must produce a structured error, not crash
        bad_tbl = tmp_path / "bad_wide.tsv"
        bad_tbl.write_text("Lv3\tS1\tS2\nP1\t10\tnot_a_number\n", encoding="utf-8")
        rep_bad = validate_dataset(
            input_table=bad_tbl,
            metadata=meta_csv,
            group_col="Group",
            strict=True,
        )
        assert rep_bad.passed is False
        assert any("non-numeric" in err.lower() for err in rep_bad.errors)

    def test_validate_dataset_no_partial_retention_warning_at_100pct_table_match(self, tmp_path):
        """100% table sample match against a larger metadata file must log [INFO], not a partial-retention warning."""
        from pgptracker.utils.validator import validate_dataset

        tbl = tmp_path / "pgpt.tsv"
        tbl.write_text("Lv3\tS1\tS2\tS3\nP1\t10\t20\t30\nP2\t40\t50\t60\n", encoding="utf-8")
        meta = tmp_path / "meta.tsv"
        meta.write_text(
            "#SampleID\tGroup\nS1\tA\nS2\tA\nS3\tB\nS4_extra\tB\nS5_extra\tA\n",
            encoding="utf-8",
        )

        rep = validate_dataset(input_table=tbl, metadata=meta, group_col="Group", strict=True)
        assert rep.passed is True
        assert not any("partial sample retention" in w.lower() for w in rep.warnings)
        assert any("100.0% retention" in info for info in rep.info)
        assert any("unmatched metadata sample(s) ignored" in info for info in rep.info)

    def test_validation_report_header_shows_ok_when_zero_warnings_and_errors(self):
        """Regression test for BUG-GEN-007: zero errors/warnings must not show [WARNING (non-blocking)]."""
        from pgptracker.utils.validator import ValidationReport

        clean = ValidationReport(info=["All checks passed"], strict=False)
        clean_summary = clean.format_summary()
        assert "[OK (non-blocking)]" in clean_summary
        assert "[WARNING (non-blocking)]" not in clean_summary

        warned = ValidationReport(warnings=["Minor note"], strict=False)
        assert "[WARNING (non-blocking)]" in warned.format_summary()

        strict_rep = ValidationReport(strict=True)
        assert "[STRICT]" in strict_rep.format_summary()

