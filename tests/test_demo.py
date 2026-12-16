"""The demo app must agree with the published results and with the real engine."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from demo_model import FACTOR, OFFSET, OUT, DemoModel, Loan, engine, logit  # noqa: E402

M = DemoModel()
LOANS = [
    Loan(),
    Loan(credit_score=655, dti=47, orig_ltv=95, current_ltv=110, rate=6.0, has_mi=True,
         two_borrowers=False, channel="B", purpose="C", state="FL", worst_dpd_12m=1),
    Loan(credit_score=800, dti=20, orig_ltv=60, current_ltv=35, orig_balance=300_000,
         balance=150_000, term_months=180, age_months=150, channel="C", state="TX"),
]


def test_points_rebuild_the_published_scorecard():
    for f, t in M.bins.items():
        assert np.allclose(M._points(f, t["woe"]), t["points"], atol=0.5001), f


def test_score_equals_sum_of_points():
    for loan in LOANS:
        p, pts = M.scorecard(M._inputs(loan))
        assert pts["points"].sum() == pytest.approx(OFFSET - FACTOR * logit(p))


def test_portfolio_ecl_is_the_weighted_sum_of_scenarios():
    t = pd.read_csv(OUT / "ecl_by_scenario.csv", index_col=0)
    total = sum(t.ecl[k] * w for k, w in M.weights.items())
    assert total == pytest.approx(M.summary["ecl_weighted"], rel=1e-9)


@pytest.mark.parametrize("loan", LOANS)
@pytest.mark.parametrize("scenario", list(M.paths))
def test_fast_path_matches_the_engine(loan, scenario):
    port = pd.DataFrame([{
        "score_lo": logit(M.scorecard(M._inputs(loan))[0]), "current_upb": float(loan.balance),
        "current_rate": loan.rate, "remaining_months": loan.term_months - loan.age_months,
        "has_mi": int(loan.has_mi), "value_now": loan.balance / (loan.current_ltv / 100)}])
    full = engine.run_scenario(port, M.haz, M.lgd, M.paths[scenario])
    fast = M.run_one(port, M.paths[scenario])
    for k in full:
        assert np.allclose(full[k], fast[k], rtol=1e-10), k


def test_stages_follow_the_rules():
    assert M.score(Loan())["stage"] == 1
    assert M.score(Loan(dpd_now=1))["stage"] == 2           # 30 days past due backstop
    assert M.score(Loan(dpd_now=3))["stage"] == 3
    cured = M.score(Loan(credit_score=690, dti=40, worst_dpd_12m=1))
    assert cured["stage"] == 2 and cured["pd12"] >= 3 * cured["pd12_orig"]  # risk has tripled


def test_worse_borrowers_and_economies_cost_more():
    assert M.score(Loan(credit_score=640))["ecl"] > M.score(Loan(credit_score=780))["ecl"]
    e = M.score(Loan())["ecl_by_scenario"]
    assert e["Upside"] < e["Base"] < e["Downside"] < e["Severe"]


def test_app_survives_odd_inputs():
    """Drive the real page: every example, then awkward combinations of controls."""
    testing = pytest.importorskip("streamlit.testing.v1")
    app = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
    at = testing.AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception
    assert at.metric[0].value == "645"
    assert any(m.value == "\\$131.7M" for m in at.metric)      # the published total

    assert at.button_group(key="example").value == "Typical borrower"
    at.slider(key="credit_score").set_value(600).run()           # no longer the typical borrower
    assert not at.button_group(key="example").value
    at.button_group(key="example").set_value("Typical borrower").run()
    assert at.slider(key="credit_score").value == 740 and at.metric[0].value == "645"
    at.slider(key="credit_score").set_value(500)
    at.slider(key="current_ltv").set_value(150.0).run()
    assert not at.exception
    at.slider(key="age_months").set_value(340).run()
    at.selectbox(key="term_months").set_value(180).run()         # loan now older than its term
    assert not at.exception and at.slider(key="age_months").value == 168
    at.number_input(key="orig_balance").set_value(50_000).run()  # below what is still owed
    assert not at.exception and at.number_input(key="balance").value == 50_000
    at.selectbox(key="dpd_now").set_value(2).run()               # late today, so late this year
    assert not at.exception and at.selectbox(key="worst_dpd_12m").value == 2
    for k in ("Upside", "Base", "Downside", "Severe"):
        at.slider(key=f"w_{k}").set_value(0)
    at.run()
    assert not at.exception                                      # all weights at zero
