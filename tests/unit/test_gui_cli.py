"""
Unit tests for GUI/CLI cleanup (no browser required).

Covers:
- run_gui.py: no invalid ``debug`` kwarg passed to ``run_app``, default port 8501,
  no residual Dash/werkzeug logging configuration.
- pgptracker CLI: ``gui --port`` defaults to 8501, dynamic ``--version``.
- gui/views/exploration.py (executed headlessly through
  ``streamlit.testing.v1.AppTest``):
    * LONG mode with Taxon + PGPT columns no longer raises UnboundLocalError
      (entity_x / entity_y) when building the scatter download filename.
    * Continuous metadata correlation analysis has ``fdr_correction`` in scope.
    * The "Invalid WIDE-STRATIFIED" ``st.stop()`` only fires when the table is
      flagged as wide-stratified.
"""

import importlib.util
import inspect
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_GUI_PATH = REPO_ROOT / "run_gui.py"
GUI_README = REPO_ROOT / "src" / "pgptracker" / "gui" / "README.md"


# ---------------------------------------------------------------------------
# run_gui.py
# ---------------------------------------------------------------------------

@pytest.fixture
def run_gui_module():
    spec = importlib.util.spec_from_file_location("run_gui_under_test", RUN_GUI_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_gui_default_port_is_8501(run_gui_module, monkeypatch):
    mock_run = MagicMock()
    monkeypatch.setattr(run_gui_module, "run_app", mock_run)

    run_gui_module.main([])

    mock_run.assert_called_once()
    assert mock_run.call_args.kwargs == {"port": 8501}


def test_run_gui_custom_port_and_no_debug_kwarg(run_gui_module, monkeypatch):
    mock_run = MagicMock()
    monkeypatch.setattr(run_gui_module, "run_app", mock_run)

    run_gui_module.main(["--port", "9100", "--verbose"])

    kwargs = mock_run.call_args.kwargs
    assert kwargs["port"] == 9100
    assert "debug" not in kwargs


def test_run_gui_kwargs_bind_to_real_run_app_signature(run_gui_module, monkeypatch):
    """Whatever run_gui passes must be accepted by the real run_app."""
    from pgptracker.gui import run_app as real_run_app

    captured = {}
    monkeypatch.setattr(run_gui_module, "run_app", lambda *a, **k: captured.update(k))
    run_gui_module.main([])

    # Raises TypeError if an unknown kwarg (e.g. 'debug') is passed
    inspect.signature(real_run_app).bind(**captured)
    assert "debug" not in inspect.signature(real_run_app).parameters


def test_run_gui_has_no_dash_leftovers():
    source = RUN_GUI_PATH.read_text(encoding="utf-8")
    assert "8050" not in source
    assert "werkzeug" not in source
    assert "getLogger('dash')" not in source
    assert "debug=" not in source


def test_gui_readme_documents_streamlit_only():
    text = GUI_README.read_text(encoding="utf-8")
    assert "Streamlit" in text
    assert "8501" in text
    for forbidden in ("Dash", "dash", "layout.py", "callbacks.py", "dash-ag-grid", "8050"):
        assert forbidden not in text, f"GUI README still mentions {forbidden!r}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_gui_default_port_is_8501():
    from pgptracker.cli.cli import create_parser

    args = create_parser().parse_args(["gui"])
    assert args.port == 8501


def test_cli_version_is_dynamic(capsys):
    from pgptracker.cli import cli

    with pytest.raises(SystemExit):
        cli.create_parser().parse_args(["--version"])
    out = capsys.readouterr().out.strip()
    assert out == f"pgptracker {cli.get_version()}"


def test_cli_get_version_fallback_dev(monkeypatch):
    import importlib.metadata as md
    from pgptracker.cli import cli

    def _raise(_name):
        raise md.PackageNotFoundError("pgptracker")

    monkeypatch.setattr(md, "version", _raise)
    assert cli.get_version() == "dev"


def test_cli_get_version_uses_importlib_metadata(monkeypatch):
    import importlib.metadata as md
    from pgptracker.cli import cli

    monkeypatch.setattr(md, "version", lambda name: "9.9.9" if name == "pgptracker" else "x")
    assert cli.get_version() == "9.9.9"


# ---------------------------------------------------------------------------
# exploration.py (headless Streamlit AppTest)
# ---------------------------------------------------------------------------

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

EXPLORATION_SCRIPT = """
from pgptracker.gui.views import exploration
exploration.render()
"""


def _make_app(state: dict):
    at = AppTest.from_string(EXPLORATION_SCRIPT, default_timeout=60)
    for key, value in state.items():
        at.session_state[key] = value
    return at


def _exception_messages(at):
    return [getattr(e, "message", str(e)) for e in at.exception]


def test_exploration_long_mode_taxon_pgpt_no_unbound_error():
    rows = []
    for s_idx, sample in enumerate(["S1", "S2", "S3", "S4"]):
        treat = "A" if s_idx < 2 else "B"
        for taxon in ["Bacillaceae", "Rhizobiaceae"]:
            for pgpt in ["NITROGEN_FIXATION", "IAA_SYNTHESIS"]:
                rows.append({
                    "Sample": sample,
                    "Taxon": taxon,
                    "PGPT": pgpt,
                    "Total_PGPT_Abundance": float(s_idx + 1),
                    "Treatment": treat,
                })
    df = pl.DataFrame(rows)

    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["Treatment"],
        "feature_cols": ["Taxon", "PGPT"],
        "format_type": "long",
        "is_clr": False,
    })
    at.run()

    msgs = _exception_messages(at)
    assert not msgs, msgs
    assert not any("entity_x" in m or "entity_y" in m for m in msgs)
    # Taxon vs PGPT selectors were rendered (not the generic fallback)
    labels = [sb.label for sb in at.selectbox]
    assert "X-axis (Taxon):" in labels
    assert "Y-axis (PGPT):" in labels


def test_exploration_continuous_correlation_has_fdr_correction():
    rng = np.random.default_rng(0)
    n = 15
    ph = np.round(np.linspace(5.0, 8.0, n), 2)
    df = pl.DataFrame({
        "Sample": [f"S{i}" for i in range(n)],
        "pH": ph,
        "Feat_A": ph * 2 + rng.normal(0, 0.1, n),
        "Feat_B": rng.normal(0, 1, n),
        "Feat_C": -ph + rng.normal(0, 0.1, n),
    })

    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["pH"],
        "feature_cols": ["Feat_A", "Feat_B", "Feat_C"],
        "format_type": "wide",
        "is_clr": True,
    })
    at.run()
    assert not _exception_messages(at), _exception_messages(at)

    corr_buttons = [b for b in at.button if "Correlation" in b.label]
    assert corr_buttons, "Correlation analysis button not rendered for continuous variable"
    corr_buttons[0].click().run()

    msgs = _exception_messages(at)
    assert not msgs, msgs
    assert not any("fdr_correction" in m for m in msgs)
    assert any("Correlation analysis completed" in s.value for s in at.success)


def test_exploration_wide_without_pipes_does_not_stop():
    """Plain WIDE tables (no 'Taxon|PGPT' columns) must not hit the stratified stop."""
    df = pl.DataFrame({
        "Sample": ["S1", "S2", "S3", "S4"],
        "Treatment": ["A", "A", "B", "B"],
        "Feat_A": [1.0, 2.0, 3.0, 4.0],
        "Feat_B": [0.5, 0.1, 0.9, 0.3],
        "Feat_C": [2.0, 1.0, 0.0, 1.5],
    })
    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["Treatment"],
        "feature_cols": ["Feat_A", "Feat_B", "Feat_C"],
        "format_type": "wide",
        "is_clr": False,
    })
    at.run()

    assert not _exception_messages(at), _exception_messages(at)
    assert not any("Invalid WIDE-STRATIFIED" in e.value for e in at.error)
    # The page kept rendering past the format check (plot controls exist)
    assert any(sb.label == "Feature (Abundance):" for sb in at.selectbox)


def test_exploration_wide_stratified_without_pipes_stops():
    df = pl.DataFrame({
        "Sample": ["S1", "S2"],
        "Treatment": ["A", "B"],
        "Feat_A": [1.0, 2.0],
    })
    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["Treatment"],
        "feature_cols": ["Feat_A"],
        "format_type": "wide-stratified",
        "is_clr": False,
    })
    at.run()

    assert any("Invalid WIDE-STRATIFIED" in e.value for e in at.error)
    # Execution stopped before the plot controls were rendered
    assert len(at.selectbox) == 0


def test_exploration_continuous_does_not_offer_kruskal_wallis():
    """Continuous metadata must NOT repopulate Kruskal-Wallis in radio test options."""
    rng = np.random.default_rng(7)
    n = 15
    ph = np.round(np.linspace(5.0, 8.0, n), 2)
    df = pl.DataFrame({
        "Sample": [f"S{i}" for i in range(n)],
        "pH": ph,
        "Feat_A": ph * 2 + rng.normal(0, 0.1, n),
        "Feat_B": rng.normal(0, 1, n),
        "Feat_C": -ph + rng.normal(0, 0.1, n),
    })
    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["pH"],
        "feature_cols": ["Feat_A", "Feat_B", "Feat_C"],
        "format_type": "wide",
        "is_clr": False,
    })
    at.run()

    assert not _exception_messages(at), _exception_messages(at)
    all_radio_options = [opt for r in at.radio for opt in r.options]
    assert not any("Kruskal-Wallis" in opt for opt in all_radio_options)
    assert any("Spearman" in opt for opt in all_radio_options)


def test_gui_upload_discover_clr_and_long_sample_count(tmp_path):
    """Verify _discover_clr_file search priority and unique sample count in long mode."""
    from pgptracker.gui.views.upload import _discover_clr_file, _count_samples

    # 1. Glob fallback normalization/clr_wide_N_D_*.tsv
    norm_dir = tmp_path / "normalization"
    norm_dir.mkdir()
    custom_clr = norm_dir / "clr_wide_N_D_custom.tsv"
    custom_clr.write_text("Sample\tF1\nS1\t0.0\n", encoding="utf-8")
    assert _discover_clr_file(tmp_path) == custom_clr

    # 2. Root clr_wide_N_D.tsv takes priority over glob
    root_clr = tmp_path / "clr_wide_N_D.tsv"
    root_clr.write_text("Sample\tF1\nS1\t0.0\n", encoding="utf-8")
    assert _discover_clr_file(tmp_path) == root_clr

    # 3. normalization/clr_wide_N_D_data.tsv takes highest priority
    data_clr = norm_dir / "clr_wide_N_D_data.tsv"
    data_clr.write_text("Sample\tF1\nS1\t0.0\n", encoding="utf-8")
    assert _discover_clr_file(tmp_path) == data_clr

    # 4. _count_samples counts unique samples in long mode, rows in wide mode
    df_long = pl.DataFrame({
        "Sample": ["S1", "S1", "S1", "S2", "S2"],
        "Taxon": ["T1", "T2", "T3", "T1", "T2"],
        "Total_PGPT_Abundance": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    assert _count_samples(df_long, "long") == 2
    assert _count_samples(df_long, "wide") == 5


def test_gui_is_clr_transformed_uses_negatives_and_row_mean_not_max_100():
    """Small raw counts (< 100) must NOT be misclassified as CLR; negatives and ~0 row mean must be CLR."""
    from pgptracker.gui.utils import is_clr_transformed

    # Small raw counts (max < 100): must be False (raw)
    df_small_raw = pl.DataFrame({
        "Sample": ["S1", "S2", "S3"],
        "F1": [1.0, 5.0, 12.0],
        "F2": [3.0, 8.0, 20.0],
        "F3": [2.0, 4.0, 15.0],
    })
    assert is_clr_transformed(df_small_raw, "wide") is False

    # Negative values: CLR -> True
    df_neg_clr = pl.DataFrame({
        "Sample": ["S1", "S2"],
        "F1": [-0.5, 0.25],
        "F2": [0.5, -0.25],
    })
    assert is_clr_transformed(df_neg_clr, "wide") is True

    # Non-negative all-zero row mean (e.g. uniform CLR = 0.0): |mean(row)| < 1e-3 -> True
    df_zero_mean = pl.DataFrame({
        "Sample": ["S1", "S2"],
        "F1": [0.0, 0.0],
        "F2": [0.0, 0.0],
    })
    assert is_clr_transformed(df_zero_mean, "wide") is True


def test_gui_is_clr_transformed_long_mode():
    """Verify is_clr_transformed behavior in long format across raw counts, negatives, zero means, and filenames."""
    from pgptracker.gui.utils import is_clr_transformed

    # 1. Positive raw counts -> False
    df_long_raw = pl.DataFrame({
        "Sample": ["S1", "S1", "S2", "S2"],
        "Family": ["FamA", "FamB", "FamA", "FamB"],
        "Total_PGPT_Abundance": [5.0, 12.0, 8.0, 15.0],
    })
    assert is_clr_transformed(df_long_raw, "long") is False

    # 2. Negative values in long format -> True
    df_long_neg = pl.DataFrame({
        "Sample": ["S1", "S1", "S2", "S2"],
        "Family": ["FamA", "FamB", "FamA", "FamB"],
        "Total_PGPT_Abundance": [-0.5, 0.5, -0.2, 0.2],
    })
    assert is_clr_transformed(df_long_neg, "long") is True

    # 3. Non-negative values with per-sample mean == 0.0 -> True
    df_long_zero = pl.DataFrame({
        "Sample": ["S1", "S1", "S2", "S2"],
        "Family": ["FamA", "FamB", "FamA", "FamB"],
        "Total_PGPT_Abundance": [0.0, 0.0, 0.0, 0.0],
    })
    assert is_clr_transformed(df_long_zero, "long") is True

    # 4. Filename hints take precedence
    assert is_clr_transformed(df_long_raw, "long", filename="clr_long_data.tsv") is True
    assert is_clr_transformed(df_long_neg, "long", filename="raw_long_data.tsv") is False


def test_cli_gui_results_dir_forwarded(monkeypatch):
    from pgptracker.cli import cli
    import pgptracker.gui as gui_pkg

    mock_run = MagicMock()
    monkeypatch.setattr(gui_pkg, "run_app", mock_run)

    args = cli.create_parser().parse_args(["gui", "--port", "8503", "--results-dir", "/tmp/demo_s2"])
    assert args.results_dir == "/tmp/demo_s2"
    rc = args.func(args)
    assert rc == 0
    mock_run.assert_called_once_with(results_dir="/tmp/demo_s2", port=8503)


def test_merge_data_sample_and_sampleid_no_duplicate_error():
    """UX-10: metadata containing both Sample and SampleID must not raise DuplicateError."""
    from pgptracker.gui.utils import merge_data

    df_clr = pl.DataFrame({"Sample": ["S1", "S2"], "F1": [-0.5, 0.5], "F2": [0.5, -0.5]})
    df_meta = pl.DataFrame({
        "Sample": ["desc_1", "desc_2"],
        "SampleID": ["S1", "S2"],
        "Group": ["A", "B"],
    })
    merged, meta_cols, feat_cols, fmt, is_clr = merge_data(df_clr, df_meta, "SampleID", clr_filename="clr_wide_N_D.tsv")
    assert merged.height == 2
    assert "Sample" in merged.columns
    assert "Group" in meta_cols
    assert feat_cols == ["F1", "F2"]
    assert fmt == "wide" and is_clr is True


def test_upload_discover_metadata_priority_and_pending_selector(tmp_path):
    """UX-04, UX-08, UX-09: sample_data.tsv priority, pending manual Sample ID selector, Clear Data flag."""
    from pgptracker.gui.views.upload import _discover_metadata_file

    root_meta = tmp_path / "metadata.tsv"
    root_meta.write_text("#SampleID\tGroup\nS1\tA\n", encoding="utf-8")
    assert _discover_metadata_file(tmp_path) == root_meta

    phylo_dir = tmp_path / "exports" / "r_phyloseq"
    phylo_dir.mkdir(parents=True)
    phylo_meta = phylo_dir / "sample_data.tsv"
    phylo_meta.write_text("Sample\tGroup\nS1\tA\n", encoding="utf-8")
    assert _discover_metadata_file(tmp_path) == phylo_meta

    # Pending manual selection UI via AppTest (UX-08)
    upload_script = "from pgptracker.gui.views import upload\nupload.render()\n"
    at = AppTest.from_string(upload_script, default_timeout=60)
    at.session_state["results_dir"] = tmp_path
    at.session_state["auto_load_status"] = "needs_manual_selection"
    at.session_state["pending_metadata"] = pl.DataFrame({"CustomID": ["S1", "S2"], "Grp": ["A", "B"]})
    at.session_state["pending_clr"] = pl.DataFrame({"Sample": ["S1", "S2"], "F1": [-0.5, 0.5], "F2": [0.5, -0.5]})
    at.session_state["pending_clr_filename"] = "clr_wide_N_D.tsv"
    at.run()

    assert not _exception_messages(at), _exception_messages(at)
    assert any(sb.label == "Which column contains the sample IDs in metadata?" for sb in at.selectbox)
    load_btns = [b for b in at.button if b.label == "Load Auto-Discovered Data"]
    assert load_btns
    load_btns[0].click().run()
    assert not _exception_messages(at), _exception_messages(at)
    assert at.session_state["data_loaded"] is True

    # Clear Data sets auto_load_cleared flag (UX-09)
    clear_btns = [b for b in at.button if "Clear Data" in b.label]
    assert clear_btns
    clear_btns[0].click().run()
    assert not _exception_messages(at), _exception_messages(at)
    assert at.session_state["auto_load_cleared"] is True


def test_exploration_long_mode_lv3_pgpt_filter_and_strat_control():
    """UX-02, UX-05, UX-13: PGPT_Lv3 matches pgpt_col, Filter Data uses multiselect for strings, strat filter renders."""
    rows = []
    for s_idx, sample in enumerate(["S1", "S2", "S3", "S4"]):
        treat = "A" if s_idx < 2 else "B"
        for fam in ["Bacillaceae", "Rhizobiaceae"]:
            for lv3 in ["NITROGEN_ACQUISITION", "PHOSPHATE_SOLUBILIZATION"]:
                rows.append({
                    "Sample": sample,
                    "Family": fam,
                    "PGPT_Lv3": lv3,
                    "Total_PGPT_Abundance": float(s_idx + 1),
                    "Treatment": treat,
                })
    df = pl.DataFrame(rows)
    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["Treatment"],
        "feature_cols": ["Family", "PGPT_Lv3"],
        "format_type": "long",
        "is_clr": False,
    })
    at.run()

    msgs = _exception_messages(at)
    assert not msgs, msgs
    sb_labels = [sb.label for sb in at.selectbox]
    assert "X-axis (Taxon):" in sb_labels
    assert "Y-axis (PGPT):" in sb_labels
    assert "Filter Family value:" in sb_labels

    # Switch Filter Data column to string feature column "Family" -> must use multiselect, not slider
    filter_sb = next(sb for sb in at.selectbox if sb.label == "Filter by column:")
    filter_sb.select("Family").run()
    assert not _exception_messages(at), _exception_messages(at)
    assert any("Select Family values:" in ms.label for ms in at.multiselect)


def test_exploration_mann_whitney_outside_button_and_clr_hides_cv():
    """UX-03 & UX-12: Mann-Whitney selectors visible before click; CV% omitted when is_clr=True."""
    df = pl.DataFrame({
        "Sample": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "Group": ["A", "A", "B", "B", "C", "C"],
        "Feat_A": [-1.0, -0.8, 0.2, 0.0, 0.8, 1.0],
        "Feat_B": [1.0, 0.8, -0.2, 0.0, -0.8, -1.0],
    })
    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["Group"],
        "feature_cols": ["Feat_A", "Feat_B"],
        "format_type": "wide",
        "is_clr": True,
    })
    at.run()
    assert not _exception_messages(at), _exception_messages(at)

    # CLR mode omits CV% in summary table
    assert any("CV% is omitted" in c.value for c in at.caption)
    for d in at.dataframe:
        assert "CV%" not in d.value.columns

    # Switch test radio to Mann-Whitney -> Group 1 / Group 2 appear BEFORE button click
    test_radio = next(r for r in at.radio if r.label == "Select test:")
    test_radio.set_value("Mann-Whitney U-test (2 groups)").run()
    assert not _exception_messages(at), _exception_messages(at)
    assert any(sb.label == "Group 1:" for sb in at.selectbox)
    assert any(sb.label == "Group 2:" for sb in at.selectbox)

    run_btn = next(b for b in at.button if b.label == "Run Statistical Test")
    run_btn.click().run()
    assert not _exception_messages(at), _exception_messages(at)
    assert any("Mann-Whitney U test completed" in s.value for s in at.success)


def test_exploration_null_groups_nan_correlation_and_single_feature():
    """UX-06, UX-07, UX-11: nulls/NaNs don't crash stats/correlation; n_features=1 avoids slider crash."""
    n = 15
    vals = [float(i) if i % 5 != 0 else None for i in range(n)]
    df = pl.DataFrame({
        "Sample": [f"S{i}" for i in range(n)],
        "pH": vals,
        "Feat_Only": [float(i) * 0.5 for i in range(n)],
    })
    at = _make_app({
        "data_loaded": True,
        "df_merged": df,
        "metadata_cols": ["pH"],
        "feature_cols": ["Feat_Only"],
        "format_type": "wide",
        "is_clr": False,
    })
    at.run()
    assert not _exception_messages(at), _exception_messages(at)
    assert any("requires at least 2 features" in i.value for i in at.info)

    corr_btn = next(b for b in at.button if "Correlation" in b.label)
    corr_btn.click().run()
    assert not _exception_messages(at), _exception_messages(at)
    assert any("Correlation analysis completed" in s.value for s in at.success)


def test_interactive_menu_full_v16_namespace_parity(monkeypatch, tmp_path):
    """Verify every CLI subcommand exists in interactive.SUBCOMMANDS with exact argparse dest parity."""
    import argparse
    from pgptracker.cli import cli, interactive

    parser = cli.create_parser()
    sub_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))

    expected_dests = {}
    for name, sp in sub_action.choices.items():
        nested = [a for a in sp._actions if isinstance(a, argparse._SubParsersAction)]
        if nested:
            for n2, sp2 in nested[0].choices.items():
                expected_dests[f"{name} {n2}"] = {
                    a.dest for a in sp2._actions if a.dest not in ("help", "func")
                }
        else:
            expected_dests[name] = {
                a.dest for a in sp._actions if a.dest not in ("help", "func")
            }

    menu_map = {cmd: prompt_fn for cmd, _desc, prompt_fn, _handler in interactive.SUBCOMMANDS.values()}
    assert set(expected_dests.keys()) == set(menu_map.keys())

    # Deterministic input stubs returning defaults for every prompt call (plus required strings/paths)
    dummy_file = tmp_path / "dummy.tsv"
    dummy_file.write_text("x\n", encoding="utf-8")

    monkeypatch.setattr(interactive, "_ask_yes_no", lambda prompt, default=None: bool(default) if default is not None else True)
    monkeypatch.setattr(interactive, "_ask_path", lambda prompt, must_exist=True, optional=False: None if optional else str(dummy_file))
    monkeypatch.setattr(interactive, "_ask_float", lambda prompt, default: default)
    monkeypatch.setattr(interactive, "_ask_int", lambda prompt, default, min_value=None: default)
    monkeypatch.setattr(interactive, "_ask_optional_positive_int", lambda prompt: None)
    monkeypatch.setattr(interactive, "_ask_choice", lambda prompt, choices, default: default)
    monkeypatch.setattr(interactive, "_ask_multi_choice", lambda prompt, choices, default: list(default))
    monkeypatch.setattr(interactive, "_ask_string", lambda prompt, default=None: default if default is not None else "val")
    monkeypatch.setattr(interactive, "_ask_optional_string", lambda prompt: None)
    monkeypatch.setattr(interactive, "_display_and_ask_resources", lambda default_threads=None: 2)

    for cmd, req_dests in expected_dests.items():
        ns = menu_map[cmd]()
        got_dests = set(vars(ns).keys())
        missing = req_dests - got_dests
        assert not missing, f"Interactive '{cmd}' missing argparse attrs: {sorted(missing)}"
        assert "save_intermediates" not in got_dests, f"Dead save_intermediates still in '{cmd}'"


def test_interactive_optional_positive_int_rejects_invalid(monkeypatch, capsys):
    from pgptracker.cli import interactive

    answers = iter(["abc", "0", "-3", "12"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    val = interactive._ask_optional_positive_int("Max samples")
    assert val == 12
    out = capsys.readouterr().out
    assert "positive integer" in out
    assert ">= 1" in out


# ---------------------------------------------------------------------------
# Automated GUI discovery: built-in examples, parent folders, and .tar.gz
# ---------------------------------------------------------------------------

def _write_stage2_run(run_dir: Path, stratified: bool = False) -> None:
    norm_dir = run_dir / "normalization"
    phylo_dir = run_dir / "exports" / "r_phyloseq"
    norm_dir.mkdir(parents=True, exist_ok=True)
    phylo_dir.mkdir(parents=True, exist_ok=True)

    phylo_dir.joinpath("sample_data.tsv").write_text(
        "Sample\tTreatment\n001\tControl\n002\tDrought\n",
        encoding="utf-8",
    )
    if stratified:
        norm_dir.joinpath("clr_wide_N_D_data.tsv").write_text(
            "Sample\tBacillaceae|NITROGEN_ACQUISITION\tRhizobiaceae|IAA\n"
            "001\t-0.5\t0.5\n002\t0.5\t-0.5\n",
            encoding="utf-8",
        )
        norm_dir.joinpath("raw_long_data.tsv").write_text(
            "Sample\tFamily\tPGPT_Lv3\tTotal_PGPT_Abundance\n"
            "001\tBacillaceae\tNITROGEN_ACQUISITION\t10.0\n"
            "002\tRhizobiaceae\tIAA\t25.0\n",
            encoding="utf-8",
        )
    else:
        norm_dir.joinpath("clr_wide_N_D_data.tsv").write_text(
            "Sample\tNITROGEN_ACQUISITION\tPHOSPHATE_SOLUBILIZATION\n"
            "001\t-0.4\t0.4\n002\t0.4\t-0.4\n",
            encoding="utf-8",
        )


def test_builtin_examples_discoverable_and_loadable_in_one_click():
    from pgptracker.gui import discovery

    examples = discovery.list_builtin_examples()
    assert len(examples) >= 2
    slugs = [ex.source_path.name for ex in examples if ex.source_path is not None]
    assert "prjna435634_sorghum_drought" in slugs
    assert "emp_non_saline_soil" in slugs

    # Verify one-click load inside Streamlit AppTest
    upload_script = "from pgptracker.gui.views import upload\nupload.render()\n"
    at = AppTest.from_string(upload_script, default_timeout=60)
    at.run()
    assert not _exception_messages(at), _exception_messages(at)

    load_btns = [b for b in at.button if b.label == "Load Example Dataset"]
    assert load_btns
    load_btns[0].click().run()
    assert not _exception_messages(at), _exception_messages(at)
    assert at.session_state["data_loaded"] is True
    assert at.session_state["n_samples"] == 51
    assert at.session_state["n_features"] == 43
    assert at.session_state["is_clr"] is True


def test_parent_folder_and_flat_folder_discovery_and_switcher(tmp_path):
    from pgptracker.gui import discovery

    stage2_root = tmp_path / "stage2"
    _write_stage2_run(stage2_root / "unstratified", stratified=False)
    _write_stage2_run(stage2_root / "stratified_family", stratified=True)

    found = discovery.discover_directory_datasets(stage2_root)
    assert len(found) == 3
    # Unstratified CLR must be sorted first
    assert "unstratified" in found[0].label
    assert found[0].table_kind == "clr"
    assert any("stratified_family" in d.label and d.table_kind == "clr" for d in found)
    assert any("stratified_family" in d.label and d.table_kind == "raw_long" for d in found)

    # Flat GUI-ready folder (clr_wide_N_D_data.tsv + sample_data.tsv side by side)
    flat_dir = tmp_path / "flat_example"
    flat_dir.mkdir()
    flat_dir.joinpath("clr_wide_N_D_data.tsv").write_text("Sample\tF1\tF2\n001\t-0.5\t0.5\n", encoding="utf-8")
    flat_dir.joinpath("sample_data.tsv").write_text("Sample\tTreatment\n001\tA\n", encoding="utf-8")
    flat_found = discovery.discover_directory_datasets(flat_dir)
    assert len(flat_found) == 1

    # Auto-load parent folder via upload.auto_load_from_path and switch to stratified_family in UI
    script = (
        "from pathlib import Path\n"
        "from pgptracker.gui.views import upload\n"
        f"upload.auto_load_from_path(Path({str(stage2_root)!r}))\n"
        "upload.render()\n"
    )
    at = AppTest.from_string(script, default_timeout=60)
    at.run()
    assert not _exception_messages(at), _exception_messages(at)
    assert at.session_state["data_loaded"] is True
    assert at.session_state["format_type"] == "wide"
    assert at.session_state["df_merged"]["Sample"].to_list() == ["001", "002"]

    switch_sb = next(sb for sb in at.selectbox if "Available Stage 2 tables" in sb.label)
    strat_opt = next(opt for opt in switch_sb.options if "stratified_family" in opt and "CLR" in opt)
    switch_sb.select(strat_opt).run()
    switch_btn = next(b for b in at.button if b.label == "Switch Dataset")
    switch_btn.click().run()
    assert not _exception_messages(at), _exception_messages(at)
    assert at.session_state["format_type"] == "wide-stratified"


def test_archive_discovery_autoload_and_traversal_guard(tmp_path):
    import io
    import tarfile
    from pgptracker.gui import discovery

    stage2_root = tmp_path / "stage2"
    _write_stage2_run(stage2_root / "unstratified", stratified=False)
    _write_stage2_run(stage2_root / "stratified_family", stratified=True)

    archive_path = tmp_path / "stage2_final.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(stage2_root, arcname="stage2")
        # Inject unsafe traversal & symlink members that must be ignored
        bad_info = tarfile.TarInfo(name="../evil/normalization/clr_wide_N_D_data.tsv")
        bad_payload = b"Sample\tF1\nS1\t0.0\n"
        bad_info.size = len(bad_payload)
        tf.addfile(bad_info, io.BytesIO(bad_payload))

        link_info = tarfile.TarInfo(name="stage2/symlink/normalization/clr_wide_N_D_data.tsv")
        link_info.type = tarfile.SYMTYPE
        link_info.linkname = "/etc/passwd"
        tf.addfile(link_info)

    found = discovery.discover_archive_datasets(archive_path)
    assert len(found) == 3
    assert all("evil" not in d.clr_ref and "symlink" not in d.clr_ref for d in found)
    assert "unstratified" in found[0].label

    # Verify loading directly from archive path (preserves leading-zero IDs)
    df_clr, df_meta, clr_name, meta_name = discovery.load_discovered_dataset(found[0])
    assert clr_name == "clr_wide_N_D_data.tsv"
    assert meta_name == "sample_data.tsv"
    assert df_clr["Sample"].to_list() == ["001", "002"]
    assert df_meta["Sample"].to_list() == ["001", "002"]

    # Verify upload.auto_load_from_path accepts archive path directly
    script = (
        "from pathlib import Path\n"
        "from pgptracker.gui.views import upload\n"
        f"upload.auto_load_from_path(Path({str(archive_path)!r}))\n"
        "upload.render()\n"
    )
    at = AppTest.from_string(script, default_timeout=60)
    at.run()
    assert not _exception_messages(at), _exception_messages(at)
    assert at.session_state["data_loaded"] is True
    assert at.session_state["n_samples"] == 2
    assert at.session_state["format_type"] == "wide"



