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

