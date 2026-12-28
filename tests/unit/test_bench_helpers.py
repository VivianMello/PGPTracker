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


def test_validate_orthogonal_correlations_and_transforms(tmp_path: Path):
    from scripts.bench.validate_orthogonal import benjamini_hochberg, compare_orthogonal

    pred_tsv = tmp_path / "pred_ko.tsv"
    ref_tsv = tmp_path / "ref_qpcr.tsv"

    pl.DataFrame({
        "function": ["ko:K02588", "ko:K01083", "ko:K99999"],
        "S1": [10.0, 100.0, 10.0],
        "S2": [20.0, 80.0, 10.0],
        "S3": [30.0, 60.0, 10.0],
        "S4": [40.0, 40.0, 10.0],
        "S5": [50.0, 20.0, 10.0],
        "S_ONLY_PRED": [99.0, 99.0, 99.0],
    }).write_csv(pred_tsv, separator="\t")

    pl.DataFrame({
        "#SampleID": ["S1", "S2", "S3", "S4", "S5", "S_ONLY_REF"],
        "ko:K02588": [1.0, 2.0, 4.0, 8.0, 20.0, 9.0],
        "ko:K01083": [10.0, 20.0, 35.0, 60.0, 100.0, 9.0],
        "ko:K99999": [5.0, 5.0, 5.0, 5.0, 5.0, 9.0],
    }).write_csv(ref_tsv, separator="\t")

    for xform in ("none", "log10", "clr"):
        df_res = compare_orthogonal(pred_tsv, ref_tsv, transform=xform)
        assert df_res.height == 3
        row_pos = df_res.filter(pl.col("feature") == "ko:K02588")
        row_neg = df_res.filter(pl.col("feature") == "ko:K01083")
        assert row_pos["n"].item() == 5
        assert row_pos["spearman_rho"].item() == pytest.approx(1.0)
        assert row_pos["kendall_tau"].item() == pytest.approx(1.0)
        assert row_neg["spearman_rho"].item() == pytest.approx(-1.0)
        assert row_neg["kendall_tau"].item() == pytest.approx(-1.0)
        assert 0.0 <= row_pos["spearman_q"].item() <= 1.0
        assert 0.0 <= row_pos["kendall_q"].item() <= 1.0

    qs = benjamini_hochberg([0.01, 0.04, 0.2, float("nan")])
    assert qs[0] == pytest.approx(0.03)
    assert qs[1] == pytest.approx(0.06)
    assert qs[2] == pytest.approx(0.2)
    assert qs[3] != qs[3]  # NaN preserved
