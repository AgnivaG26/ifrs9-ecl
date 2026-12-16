"""Rebuild the fitted model from the coefficient tables published in outputs/.

The demo scores one made-up loan. It needs no Freddie Mac records and no pickled
model: the scorecard bins, WoE values and coefficients, the point-in-time layer,
the two hazards and the LGD model are all in outputs/ as small CSV files. The
scenario paths, staging and expected-loss arithmetic come from src/ecl/engine.py,
the same code that produced the published results.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecl import engine, lifetime  # noqa: E402

OUT = ROOT / "outputs"

# Points scaling, as in ecl.scorecard.points_table: 600 points = 50:1 odds, +20 doubles them.
FACTOR = 20 / np.log(2)
OFFSET = 600 - FACTOR * np.log(50)

# US unemployment was 4.1% in December 2017 and 4.7% a year earlier (FRED series UNRATE).
UNEMP_CHG_AT_REPORT = -0.6


def expit(x):
    return 1 / (1 + np.exp(-np.asarray(x, float)))


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class Logit:
    """Just enough of a fitted GLM for the engine: .predict(design) on published coefficients."""

    def __init__(self, params: pd.Series):
        self.params = params

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return expit(X[self.params.index].to_numpy(float) @ self.params.to_numpy())


@dataclass(frozen=True)
class Loan:
    credit_score: int = 740
    dti: float = 35.0
    orig_ltv: float = 80.0
    current_ltv: float = 70.0
    orig_balance: float = 200_000
    balance: float = 190_000
    rate: float = 4.25
    term_months: int = 360
    age_months: int = 24
    dpd_now: int = 0          # 0 up to date, 1 = 30 days late, 2 = 60 days, 3 = 90 or more
    worst_dpd_12m: int = 0    # same scale, over the last 12 months
    has_mi: bool = False
    two_borrowers: bool = True
    channel: str = "R"
    purpose: str = "P"
    state: str = "Other"


def _edges(label: str) -> tuple[float, float]:
    lo, hi = re.match(r"\[(.+), (.+)\)", label).groups()
    return float(lo), float(hi)


class DemoModel:
    def __init__(self, out: Path = OUT):
        coef = lambda name: pd.read_csv(out / name, index_col=0)["coef"]  # noqa: E731
        self.card = coef("scorecard_coefficients.csv")
        self.features = [f for f in self.card.index if f != "const"]
        bins = pd.read_csv(out / "scorecard_points.csv", dtype={"bin": str})
        self.bins = {f: t.reset_index(drop=True) for f, t in bins.groupby("feature", sort=False)}
        self.pit = coef("pit_layer_coefficients.csv")
        self.haz = {k: Logit(coef(f"hazard_{k}_coefficients.csv")) for k in ("default", "prepay")}
        self.lgd = Logit(coef("lgd_coefficients.csv"))
        self.summary = json.loads((out / "ecl_summary.json").read_text())
        self.start = self.summary["start_macro"]
        self.paths = {s.name: engine.scenario_path(s, self.start) for s in engine.SCENARIOS}
        self.weights = {s.name: s.weight for s in engine.SCENARIOS}

    # ------------------------------------------------------------- scorecard
    def _row(self, feature: str, value) -> pd.Series:
        t = self.bins[feature]
        if t["bin"].str.startswith("[").any():
            for _, r in t[t["bin"].str.startswith("[")].iterrows():
                lo, hi = _edges(r["bin"])
                if lo <= value < hi:
                    return r
            raise ValueError(f"{feature}={value} falls in no bin")
        hit = t[t["bin"] == str(value)]
        return (hit if len(hit) else t[t["bin"] == "Other"]).iloc[0]

    def _points(self, feature: str, woe):
        k = len(self.features)
        return -(self.card[feature] * woe + self.card["const"] / k) * FACTOR + OFFSET / k

    def scorecard(self, x: dict) -> tuple[float, pd.DataFrame]:
        """12-month PD before the macro layer, and the points behind it."""
        rows, lo = [], self.card["const"]
        for f in self.features:
            r, t = self._row(f, x[f]), self.bins[f]
            lo += self.card[f] * r["woe"]
            average = float((t["share"] * self._points(f, t["woe"])).sum() / t["share"].sum())
            rows.append({"feature": f, "bin": r["bin"], "points": float(self._points(f, r["woe"])),
                         "average": average})
        return float(expit(lo)), pd.DataFrame(rows)

    def point_in_time(self, pd_ttc: float) -> float:
        p = self.pit
        return float(expit(p["const"] + p["score_logodds"] * logit(pd_ttc)
                           + p["unemp_chg_12m"] * UNEMP_CHG_AT_REPORT
                           + p["hpi_growth_12m"] * self.start["hpi_growth_12m"]))

    def run_one(self, port: pd.DataFrame, path: pd.DataFrame) -> dict:
        """engine.run_scenario for a single loan, with all quarters computed at once.

        The engine loops over quarters for 70,000 loans; for one loan that loop is
        mostly overhead, and a slider needs an answer in milliseconds.
        tests/test_demo.py checks that the two agree."""
        x = port.iloc[0]
        h = path.h.to_numpy()
        rem_q = min(max(int(np.ceil(x.remaining_months / 3)), 1), len(h))
        fit_h = np.minimum(h, lifetime.H_FIT)
        base = {"const": 1.0, "score_lo": x.score_lo, "log_h": np.log(fit_h), "h": fit_h / 4.0,
                "rate_gap": x.current_rate - path.mortgage_rate.to_numpy(),
                **{c: path[c].to_numpy() for c in ("unemployment", "unemp_chg_12m", "hpi_cum",
                                                   "hpi_growth_12m")}}
        lam = {k: expit(sum(b * base[c] for c, b in m.params.items())) for k, m in self.haz.items()}
        alive = h <= rem_q
        surv = np.cumprod(np.r_[1.0, np.where(alive, 1 - lam["default"] - lam["prepay"], 1.0)[:-1]])
        marg = np.where(alive, surv * lam["default"], 0.0)
        ead = engine.amortized_balance(x.current_upb, x.current_rate, x.remaining_months, 3 * h)
        ltv = 100 * ead / (x.value_now * np.exp(path.hpi_cum.to_numpy()))
        loss = marg * self._lgd(ltv, x.has_mi) * ead * (1 + x.current_rate / 1200) ** (-3.0 * h)
        return {"ecl12": np.array([loss[:4].sum()]), "ecl_life": np.array([loss.sum()]),
                "cum_pd": marg.cumsum()[None, :],
                "ecl_defaulted": self._lgd(100 * port.current_upb / port.value_now, x.has_mi)
                * port.current_upb.to_numpy()}

    def _lgd(self, ltv, has_mi) -> np.ndarray:
        b, ltv = self.lgd.params, np.asarray(ltv, float)
        return expit(b["const"] + b["ltv"] * ltv / 100
                     + b["ltv_above_100"] * np.maximum(ltv - 100, 0) / 100 + b["has_mi"] * has_mi)

    # ------------------------------------------------------------------ loan
    def _inputs(self, loan: Loan, at_origination: bool = False) -> dict:
        x = {"credit_score": loan.credit_score, "orig_dti": loan.dti,
             "rate_incentive": loan.rate - self.start["mortgage_rate"],
             "short_term": int(loan.term_months <= 180), "channel": loan.channel,
             "property_state": loan.state, "multi_borrower": int(loan.two_borrowers),
             "loan_purpose": loan.purpose}
        if at_origination:    # what was known on day one: clean record, nothing repaid
            return x | {"max_dpd_12m": 0, "mtm_ltv": loan.orig_ltv, "loan_age": 0, "paid_down_pct": 0.0}
        return x | {"max_dpd_12m": min(max(loan.worst_dpd_12m, loan.dpd_now), 2),
                    "mtm_ltv": loan.current_ltv, "loan_age": loan.age_months,
                    "paid_down_pct": max(1 - loan.balance / loan.orig_balance, 0.0)}

    def score(self, loan: Loan) -> dict:
        pd_ttc, points = self.scorecard(self._inputs(loan))
        pd_ttc0, _ = self.scorecard(self._inputs(loan, at_origination=True))
        port = pd.DataFrame([{
            "score_lo": logit(pd_ttc), "pd12_now": self.point_in_time(pd_ttc),
            "pd12_orig": self.point_in_time(pd_ttc0), "dpd": loan.dpd_now, "forbearance": False,
            "current_upb": float(loan.balance), "current_rate": loan.rate,
            "remaining_months": max(loan.term_months - loan.age_months, 1),
            "has_mi": int(loan.has_mi), "value_now": loan.balance / (loan.current_ltv / 100)}])
        stage = engine.assign_stage(port)
        ecl, curves = {}, {}
        for name, path in self.paths.items():
            res = self.run_one(port, path)
            ecl[name] = float(engine.ecl_by_stage(port, res, stage)[0])
            curves[name] = res["cum_pd"][0]
        quarters = int(min(np.ceil(port.remaining_months[0] / 3), engine.H_MAX))
        return {
            "stage": int(stage[0]), "ecl": sum(ecl[k] * w for k, w in self.weights.items()),
            "ecl_by_scenario": ecl, "score": round(OFFSET + FACTOR * -logit(pd_ttc)),
            "pd12": float(port.pd12_now[0]), "pd12_orig": float(port.pd12_orig[0]),
            "lgd": float(self._lgd(loan.current_ltv, int(loan.has_mi))),
            "points": points, "curves": {k: v[:quarters] for k, v in curves.items()},
        }
