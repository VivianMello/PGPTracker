"""Unit tests for reusable scripts/bench helpers."""

from __future__ import annotations

from pathlib import Path
import pytest
import polars as pl

from scripts.bench.common import safe_call, validate_callable_signature
from scripts.bench.check_conservation import check_mass_conservation


def _sample_target(alpha: int, beta: str = "x") -> str:
    return f"{alpha}:{beta}"


def test_validate_callable_signature_and_safe_call():
    sig = validate_callable_signature(
        _sample_target,
        required_params=("alpha", "beta"),
        provided_kwargs={"alpha": 1, "beta": "ok"},
    )
    assert "alpha" in sig.parameters
    assert safe_call(_sample_target, required_params=("alpha",), alpha=7, beta="y") == "7:y"

    with pytest.raises(TypeError, match="missing expected parameter"):
        validate_callable_signature(_sample_target, required_params=("renamed_param",))

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        safe_call(_sample_target, alpha=1, bad_kw="oops")


def test_check_mass_conservation_pass_and_fail(tmp_path: Path):
    unstrat = tmp_path / "unstrat.tsv"
    strat_ku = tmp_path / "strat_ku.tsv"
    strat_co = tmp_path / "strat_co.tsv"

    pl.DataFrame({
        "Lv3": ["PGPT_A", "PGPT_B"],
        "S1": [15.0, 20.0],
        "S2": [10.0, 30.0],
    }).write_csv(unstrat, separator="\t")

    pl.DataFrame({
        "Family": ["Fam1", "Unclassified_Family", "Fam1", "Fam1", "Fam2"],
        "Lv3":    ["PGPT_A", "PGPT_A", "PGPT_B", "PGPT_A", "PGPT_B"],
        "Sample": ["S1", "S1", "S1", "S2", "S2"],
        "Total_PGPT_Abundance": [10.0, 5.0, 20.0, 10.0, 30.0],
    }).write_csv(strat_ku, separator="\t")

    pl.DataFrame({
        "Family": ["Fam1", "Fam1", "Fam1", "Fam2"],
        "Lv3":    ["PGPT_A", "PGPT_B", "PGPT_A", "PGPT_B"],
        "Sample": ["S1", "S1", "S2", "S2"],
        "Total_PGPT_Abundance": [10.0, 20.0, 10.0, 30.0],
    }).write_csv(strat_co, separator="\t")

    res = check_mass_conservation(
        unstrat, strat_ku, strat_classified_only_tsv=strat_co, tax_level="Family", tol=1e-6
    )
    assert res["passed"] is True
    assert res["max_abs_error"] <= 1e-12
    assert res["unclassified_pct"] == pytest.approx(100.0 * 5.0 / 75.0, abs=1e-3)
    assert res["classified_only_pct_of_unstrat"] == pytest.approx(100.0 * 70.0 / 75.0, abs=1e-3)

    # Introduce discrepancy -> fails conservation check
    pl.DataFrame({
        "Family": ["Fam1", "Fam1", "Fam1", "Fam2"],
        "Lv3":    ["PGPT_A", "PGPT_B", "PGPT_A", "PGPT_B"],
        "Sample": ["S1", "S1", "S2", "S2"],
        "Total_PGPT_Abundance": [9.0, 20.0, 10.0, 30.0],
    }).write_csv(strat_ku, separator="\t")
    res_fail = check_mass_conservation(unstrat, strat_ku, tax_level="Family", tol=1e-6)
    assert res_fail["passed"] is False
    assert res_fail["max_abs_error"] == pytest.approx(6.0)
