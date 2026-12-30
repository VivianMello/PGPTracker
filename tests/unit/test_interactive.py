"""
Tests for interactive mode.

These tests mock user input to verify the interactive prompts
work correctly for all subcommands.
runs with: pytest tests/unit/test_interactive.py -v
"""
import pytest
from unittest.mock import patch
from pgptracker.cli.interactive import (
    run_interactive_mode,
    _ask_yes_no,
    _ask_int,
    _ask_float,
    _ask_choice,
    _display_and_ask_resources
)

# --- Helper Function Tests ---

def test_ask_yes_no_yes():
    """Test _ask_yes_no returns True for 'y'."""
    with patch('builtins.input', return_value='y'):
        assert _ask_yes_no("Test?") is True

def test_ask_yes_no_no():
    """Test _ask_yes_no returns False for 'n'."""
    with patch('builtins.input', return_value='n'):
        assert _ask_yes_no("Test?") is False

def test_ask_yes_no_default_true():
    """Test _ask_yes_no uses default True on empty input."""
    with patch('builtins.input', return_value=''):
        assert _ask_yes_no("Test?", default=True) is True

def test_ask_yes_no_default_false():
    """Test _ask_yes_no uses default False on empty input."""
    with patch('builtins.input', return_value=''):
        assert _ask_yes_no("Test?", default=False) is False

def test_ask_yes_no_retry_on_invalid():
    """Test _ask_yes_no retries on invalid input."""
    with patch('builtins.input', side_effect=['invalid', 'y']):
        assert _ask_yes_no("Test?") is True

def test_ask_int_valid():
    """Test _ask_int accepts valid integer."""
    with patch('builtins.input', return_value='8'):
        assert _ask_int("Threads?", default=4) == 8

def test_ask_int_default():
    """Test _ask_int uses default on empty input."""
    with patch('builtins.input', return_value=''):
        assert _ask_int("Threads?", default=4) == 4

def test_ask_int_retry_on_invalid():
    """Test _ask_int retries on invalid input."""
    with patch('builtins.input', side_effect=['invalid', '8']):
        assert _ask_int("Threads?", default=4) == 8

def test_ask_float_valid():
    """Test _ask_float accepts valid float."""
    with patch('builtins.input', return_value='1.9'):
        assert _ask_float("NSTI?", default=1.7) == 1.9

def test_ask_float_default():
    """Test _ask_float uses default on empty input."""
    with patch('builtins.input', return_value=''):
        assert _ask_float("NSTI?", default=1.7) == 1.7

def test_ask_float_retry_on_invalid():
    """Test _ask_float retries on invalid input."""
    with patch('builtins.input', side_effect=['invalid', '1.9']):
        assert _ask_float("NSTI?", default=1.7) == 1.9

def test_ask_choice_valid():
    """Test _ask_choice accepts valid selection."""
    choices = ['Lv1', 'Lv2', 'Lv3']
    with patch('builtins.input', return_value='2'):
        assert _ask_choice("Level?", choices, default='Lv3') == 'Lv2'

def test_ask_choice_default():
    """Test _ask_choice uses default on empty input."""
    choices = ['Lv1', 'Lv2', 'Lv3']
    with patch('builtins.input', return_value=''):
        assert _ask_choice("Level?", choices, default='Lv3') == 'Lv3'

def test_ask_choice_retry_on_invalid():
    """Test _ask_choice retries on invalid input."""
    choices = ['Lv1', 'Lv2', 'Lv3']
    with patch('builtins.input', side_effect=['99', '1']):
        assert _ask_choice("Level?", choices, default='Lv3') == 'Lv1'

@patch('pgptracker.cli.interactive.detect_available_cores', return_value=8)
@patch('pgptracker.cli.interactive.detect_available_memory', return_value=64)
def test_display_and_ask_resources(mock_mem, mock_cores):
    """Test _display_and_ask_resources displays info and asks for threads."""
    with patch('builtins.input', return_value='4'):
        result = _display_and_ask_resources()
        assert result == 4
        mock_cores.assert_called_once()
        mock_mem.assert_called_once()

# --- Interactive Mode Tests ---

def test_interactive_mode_quit():
    """Test quitting interactive mode."""
    with patch('builtins.input', return_value='q'):
        assert run_interactive_mode() == 0

def test_interactive_mode_invalid_then_quit():
    """Test invalid choice then quit."""
    with patch('builtins.input', side_effect=['invalid', 'q']):
        assert run_interactive_mode() == 0

def test_interactive_mode_keyboard_interrupt():
    """Test Ctrl+C cancellation."""
    with patch('builtins.input', side_effect=KeyboardInterrupt):
        assert run_interactive_mode() == 1

@patch('pgptracker.cli.interactive.export_command')
def test_interactive_export_command(mock_export):
    """Test selecting export command."""
    mock_export.return_value = 0
    inputs = [
        '3',  # Select export
        '/path/to/rep_seqs.qza',  # rep_seqs
        '/path/to/feature_table.qza',  # feature_table
        ''  # default output
    ]
    
    with patch('builtins.input', side_effect=inputs):
        with patch('pathlib.Path.exists', return_value=True):
            result = run_interactive_mode()
            assert result == 0
            mock_export.assert_called_once()


def test_cli_clr_command_wide_and_long_real_integration(tmp_path):
    """Tests CLI parser + clr_command real integration with apply_clr (wide and long)."""
    import polars as pl
    from pgptracker.cli.cli import create_parser

    parser = create_parser()

    # 1. Wide D_N input
    wide_in = tmp_path / "unstrat_lv3.tsv"
    pl.DataFrame({
        "Lv3": ["PGPT_A", "PGPT_B"],
        "S1": [10.0, 15.0],
        "S2": [5.0, 20.0],
    }).write_csv(wide_in, separator="\t")

    wide_out = tmp_path / "out_wide"
    args_wide = parser.parse_args([
        "clr",
        "-i", str(wide_in),
        "-o", str(wide_out),
        "--format", "wide",
        "--orientation", "D_N",
        "--id-col", "Lv3",
    ])
    assert args_wide.func(args_wide) == 0

    clr_wide_path = wide_out / "clr_wide_N_D_unstrat_lv3.tsv"
    assert clr_wide_path.exists()
    df_clr_wide = pl.read_csv(clr_wide_path, separator="\t")
    assert df_clr_wide.columns == ["Sample", "PGPT_A", "PGPT_B"]
    assert df_clr_wide.filter(pl.col("Sample") == "S1")["PGPT_A"].item() == pytest.approx(-0.20273, abs=1e-4)

    # 2. Long stratified input
    long_in = tmp_path / "family_strat.tsv"
    pl.DataFrame({
        "Family": ["Fam1", "Fam1", "Fam2", "Fam2"],
        "Lv3": ["PGPT_A", "PGPT_A", "PGPT_B", "PGPT_B"],
        "Sample": ["S1", "S2", "S1", "S2"],
        "Total_PGPT_Abundance": [10.0, 5.0, 15.0, 20.0],
    }).write_csv(long_in, separator="\t")

    long_out = tmp_path / "out_long"
    args_long = parser.parse_args([
        "clr",
        "-i", str(long_in),
        "-o", str(long_out),
        "--format", "long",
        "--sample-col", "Sample",
        "--value-col", "Total_PGPT_Abundance",
        "--base-name", "strat_run",
    ])
    assert args_long.func(args_long) == 0

    clr_long_path = long_out / "clr_wide_N_D_strat_run.tsv"
    assert clr_long_path.exists()
    df_clr_long = pl.read_csv(clr_long_path, separator="\t")
    assert "Fam1|PGPT_A" in df_clr_long.columns
    assert "Fam2|PGPT_B" in df_clr_long.columns
    assert df_clr_long.filter(pl.col("Sample") == "S2")["Fam1|PGPT_A"].item() == pytest.approx(-0.69315, abs=1e-4)


def test_interactive_prompt_clr_real_integration(tmp_path):
    """Tests _prompt_clr -> clr_command -> real apply_clr integration for both wide and long modes."""
    import polars as pl
    from pgptracker.cli.interactive import _prompt_clr
    from pgptracker.cli.subcommands import clr_command

    # 1. Interactive wide mode
    wide_in = tmp_path / "table_wide.tsv"
    pl.DataFrame({
        "Lv3": ["PGPT_1", "PGPT_2"],
        "S1": [10.0, 15.0],
        "S2": [5.0, 20.0],
    }).write_csv(wide_in, separator="\t")
    wide_out = tmp_path / "interactive_wide_out"

    wide_inputs = [
        str(wide_in),   # input path
        str(wide_out),  # output dir
        "",             # base_name default (table_wide)
        "1",            # format: wide
        "1",            # orientation: D_N
        "Lv3",          # wide_id_col
        "",             # clr_method: default multiplicative
    ]
    with patch("builtins.input", side_effect=wide_inputs):
        args = _prompt_clr()

    assert clr_command(args) == 0
    assert (wide_out / "clr_wide_N_D_table_wide.tsv").exists()
    assert (wide_out / "raw_wide_N_D_table_wide.tsv").exists()

    # 2. Interactive long mode via run_interactive_mode option '11'
    long_in = tmp_path / "table_long.tsv"
    pl.DataFrame({
        "Family": ["F1", "F2", "F1", "F2"],
        "Lv3": ["P1", "P2", "P1", "P2"],
        "SampleID": ["S1", "S1", "S2", "S2"],
        "Abun": [10.0, 15.0, 5.0, 20.0],
    }).write_csv(long_in, separator="\t")
    long_out = tmp_path / "interactive_long_out"

    long_menu_inputs = [
        "11",           # select CLR
        str(long_in),   # input path
        str(long_out),  # output dir
        "custom_long",  # base_name
        "2",            # format: long
        "SampleID",     # long_sample_col
        "Abun",         # long_value_col
        "",             # clr_method: default multiplicative
    ]
    with patch("builtins.input", side_effect=long_menu_inputs):
        rc = run_interactive_mode()

    assert rc == 0
    clr_out = long_out / "clr_wide_N_D_custom_long.tsv"
    assert clr_out.exists()
    df_out = pl.read_csv(clr_out, separator="\t")
    assert set(df_out.columns) == {"Sample", "F1|P1", "F2|P2"}


def test_interactive_prompt_analysis_sets_ml_defaults_and_matches_cli(tmp_path):
    """Verify _prompt_analysis sets safe defaults for all ML/v1.6 flags and output_dir."""
    from pgptracker.cli.interactive import _prompt_analysis
    from pgptracker.cli.cli import create_parser

    table_path = tmp_path / "pgpt.tsv"
    meta_path = tmp_path / "meta.tsv"
    table_path.write_text("Lv3\tS1\nP1\t10\n", encoding="utf-8")
    meta_path.write_text("#SampleID\tGroup\nS1\tA\n", encoding="utf-8")

    inputs = [
        str(table_path),  # input_table
        str(meta_path),   # metadata
        "",               # output_dir -> default 'results_stage2'
        "",               # metadata_id_col -> '#SampleID'
        "1",              # input_format -> 'wide'
        "1",              # orientation -> 'D_N'
        "",               # feature_col_name -> 'Lv3'
        "",               # clr_method -> 'multiplicative'
        "Group",          # group_col
        "",               # min_group_size -> 1
        "y",              # run_stats -> True
        "y",              # run_ml -> True
        "1",              # ml_type -> 'classification'
        "",               # target_col -> default group_col
        "y",              # generate_report -> True
        "y",              # run_plots -> True
        "n",              # export_mqc -> False
        "n",              # export_r -> False
    ]
    with patch("builtins.input", side_effect=inputs):
        interactive_args = _prompt_analysis()

    parser = create_parser()
    cli_args = parser.parse_args([
        "analysis",
        "-i", str(table_path),
        "-m", str(meta_path),
        "--group-col", "Group",
    ])

    assert interactive_args.output_dir == "results_stage2"
    for attr in (
        "clr_method",
        "min_group_size",
        "ml_screen",
        "ml_min_prevalence",
        "ml_min_variance",
        "ml_max_features",
        "lasso_max_features",
        "boruta_max_depth",
        "boruta_max_iter",
        "n_jobs",
        "generate_report",
        "run_plots",
        "export_mqc",
        "export_r",
    ):
        assert hasattr(interactive_args, attr), f"Missing attribute {attr} on interactive args"
        assert getattr(interactive_args, attr) == getattr(cli_args, attr)


@patch("pgptracker.cli.interactive.analysis_command", return_value=0)
def test_interactive_option_10_dispatches_analysis_with_ml_defaults(mock_analysis, tmp_path):
    """Verify option 10 in interactive mode builds complete args without AttributeError."""
    table_path = tmp_path / "pgpt.tsv"
    meta_path = tmp_path / "meta.tsv"
    out_dir = tmp_path / "stage2_out"
    table_path.write_text("Lv3\tS1\nP1\t10\n", encoding="utf-8")
    meta_path.write_text("#SampleID\tGroup\nS1\tA\n", encoding="utf-8")

    inputs = [
        "10",             # select analysis
        str(table_path),  # input_table
        str(meta_path),   # metadata
        str(out_dir),     # output_dir
        "",               # metadata_id_col
        "1",              # wide
        "1",              # D_N
        "",               # Lv3
        "",               # clr_method -> multiplicative
        "Group",          # group_col
        "",               # min_group_size -> 1
        "y",              # run_stats -> True
        "n",              # run_ml -> False
        "y",              # generate_report -> True
        "y",              # run_plots -> True
        "n",              # export_mqc -> False
        "n",              # export_r -> False
    ]
    with patch("builtins.input", side_effect=inputs):
        rc = run_interactive_mode()

    assert rc == 0
    mock_analysis.assert_called_once()
    dispatched_args = mock_analysis.call_args[0][0]
    assert dispatched_args.run_ml is False
    assert dispatched_args.ml_screen == "unsupervised"
    assert dispatched_args.ml_min_prevalence == 0.1
    assert dispatched_args.ml_min_variance == 0.0
    assert dispatched_args.ml_max_features == 2000
    assert dispatched_args.boruta_max_iter == 100
    assert dispatched_args.n_jobs == -1
    assert dispatched_args.generate_report is True
    assert dispatched_args.run_plots is True
    assert dispatched_args.export_mqc is False
    assert dispatched_args.export_r is False


@patch("pgptracker.cli.interactive.validate_command", return_value=0)
def test_interactive_option_12_dispatches_validate(mock_validate, tmp_path):
    """Verify option 13 in interactive mode dispatches validate_command."""
    table_path = tmp_path / "pgpt.tsv"
    meta_path = tmp_path / "meta.tsv"
    table_path.write_text("Lv3\tS1\nP1\t10\n", encoding="utf-8")
    meta_path.write_text("#SampleID\tGroup\nS1\tA\n", encoding="utf-8")

    inputs = [
        "13",             # select validate
        str(table_path),  # input_table
        str(meta_path),   # metadata
        "",               # marker_nsti (skip)
        "1",              # wide
        "1",              # D_N
        "",               # metadata_id_col (#SampleID)
        "Group",          # group_col
        "",               # md5 (skip)
        "y",              # strict -> True
    ]
    with patch("builtins.input", side_effect=inputs):
        rc = run_interactive_mode()

    assert rc == 0
    mock_validate.assert_called_once()
    args = mock_validate.call_args[0][0]
    assert args.strict is True
    assert args.group_col == "Group"


def test_interactive_prompt_stratify_keep_unclassified(tmp_path):
    """Verify _prompt_stratify collects keep_unclassified boolean."""
    from pgptracker.cli.interactive import _prompt_stratify

    merged = tmp_path / "merged.tsv"
    ko = tmp_path / "ko.tsv.gz"
    merged.write_text("ASV_ID\tGenus\tS1\n", encoding="utf-8")
    ko.write_text("sequence\tko:K00001\n", encoding="utf-8")

    inputs = [
        str(merged),
        str(ko),
        "",   # output default
        "5",  # Family
        "3",  # Lv3
        "y",  # keep_unclassified -> True
    ]
    with patch("builtins.input", side_effect=inputs):
        args = _prompt_stratify()

    assert args.tax_level == "Family"
    assert args.pgpt_level == "Lv3"
    assert args.keep_unclassified is True


def test_interactive_prompt_unstratify_pgpt_has_no_keep_unclassified(tmp_path):
    """Verify _prompt_unstratify_pgpt does not prompt for unused keep_unclassified."""
    from pgptracker.cli.interactive import _prompt_unstratify_pgpt

    ko = tmp_path / "pred_metagenome_unstrat.tsv.gz"
    ko.write_text("function\tS1\nko:K00001\t1.0\n", encoding="utf-8")

    inputs = [
        str(ko),
        "",   # output default
        "3",  # Lv3
    ]
    with patch("builtins.input", side_effect=inputs):
        args = _prompt_unstratify_pgpt()

    assert args.pgpt_level == "Lv3"
    assert not hasattr(args, "keep_unclassified")
