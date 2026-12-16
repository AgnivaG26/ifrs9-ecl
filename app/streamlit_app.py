"""IFRS 9 demo: score a made-up mortgage with the fitted model and see the reserve it needs.

Run locally:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from demo_model import OUT, DemoModel, Loan

REPO = "https://github.com/AgnivaG26/ifrs9-ecl"
st.set_page_config(page_title="IFRS 9 credit loss demo", page_icon=":material/account_balance:",
                   layout="wide")

DARK = st.context.theme.type == "dark"
INK, MUTED = ("#efefef", "#9c9c9c") if DARK else ("#191919", "#666666")
BLUE, ORANGE = ("#338ced", "#e76624") if DARK else ("#257de0", "#f47230")
# Scenarios run from mild to severe, so they share one hue that deepens with severity.
SCENARIO_COLORS = dict(zip(["Upside", "Base", "Downside", "Severe"],
                           ["#cce3fd", "#84b9f3", "#338ced", "#1b64be"] if DARK
                           else ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))
SCENARIO_NOTE = {"Upside": "Unemployment falls to 3.8%, house prices rise 10%",
                 "Base": "Unemployment drifts to 4.6%, house prices rise 6%",
                 "Downside": "Unemployment reaches 7%, house prices fall 8%",
                 "Severe": "Unemployment reaches 10%, house prices fall 25%"}

STATES = {"TX": "Texas", "CO": "Colorado", "NC": "North Carolina", "WI": "Wisconsin",
          "MN": "Minnesota", "IN": "Indiana", "VA": "Virginia", "PA": "Pennsylvania", "OH": "Ohio",
          "WA": "Washington", "MO": "Missouri", "MA": "Massachusetts", "CA": "California",
          "MD": "Maryland", "NY": "New York", "IL": "Illinois", "MI": "Michigan", "NJ": "New Jersey",
          "GA": "Georgia", "AZ": "Arizona", "FL": "Florida", "Other": "Any other state"}
STATE_ORDER = sorted((s for s in STATES if s != "Other"), key=STATES.get) + ["Other"]
LATE = {0: "Up to date", 1: "30 days late", 2: "60 days late", 3: "90+ days late"}
CHANNEL = {"R": "Bank branch or direct", "C": "Correspondent lender", "B": "Broker",
           "T": "Third party, type unknown"}
PURPOSE = {"P": "Buying a home", "N": "Refinance, no cash out", "C": "Refinance, cash out"}
FEATURE = {"max_dpd_12m": "Missed payments, last year", "credit_score": "Credit score",
           "mtm_ltv": "Loan vs home value today", "rate_incentive": "Rate above the market",
           "channel": "Where the loan came from", "orig_dti": "Debt payments vs income",
           "short_term": "Loan length", "loan_age": "Age of the loan", "property_state": "State",
           "multi_borrower": "Number of borrowers", "paid_down_pct": "Share repaid",
           "loan_purpose": "Purpose of the loan"}

EXAMPLES = {
    "Typical borrower": Loan(),
    "Stretched borrower": Loan(credit_score=655, dti=47.0, orig_ltv=95.0, current_ltv=92.0, balance=196_000,
                               rate=5.25, age_months=18, has_mi=True, two_borrowers=False,
                               channel="B", purpose="C", state="FL"),
    "Missed one, caught up": Loan(credit_score=690, dti=40.0, worst_dpd_12m=1),
    "In default": Loan(credit_score=640, dti=45.0, orig_ltv=95.0, current_ltv=90.0, balance=192_000,
                       has_mi=True, dpd_now=3, worst_dpd_12m=3),
}


@st.cache_resource
def model() -> DemoModel:
    return DemoModel()


@st.cache_data(max_entries=500)
def score(loan: Loan) -> dict:
    return model().score(loan)


@st.cache_data
def table(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(OUT / name, **kw)


def usd(x: float) -> str:
    """Dollar amount with the $ escaped, so Streamlit does not read it as LaTeX."""
    return f"\\${x:,.0f}"


def pct(x: float) -> str:
    return f"{100 * x:.2f}%" if x < 0.1 else f"{100 * x:.1f}%"


def use_example() -> None:
    """Load an example. Clicking the selected one again resets it."""
    s = st.session_state
    s.example = s.last_example = s.example or s.last_example
    for field in Loan.__dataclass_fields__:
        s[field] = getattr(EXAMPLES[s.example], field)


def keep_record_consistent() -> None:
    """A loan that is late today has been at least that late in the past year."""
    s = st.session_state
    s.worst_dpd_12m = max(s.worst_dpd_12m, s.dpd_now)


def axis(**kw) -> alt.Axis:
    return alt.Axis(**({"grid": False, "ticks": False, "domain": False, "labelColor": MUTED,
                        "titleColor": MUTED, "titleFontWeight": "normal", "labelLimit": 260,
                        "labelFontSize": 13, "titleFontSize": 13} | kw))


def show(chart: alt.Chart, **kw) -> None:
    st.altair_chart(chart.configure_view(stroke=None), width="stretch", **kw)


# ----------------------------------------------------------------------- inputs
def loan_form() -> Loan:
    s = st.session_state
    st.subheader("The loan")
    st.slider("Credit score", 500, 850, key="credit_score")
    st.slider("Loan as a share of the home's value today", 20.0, 150.0, step=1.0, key="current_ltv",
              format="%.0f%%", help="Above 100%, the borrower owes more than the home is worth.")
    st.slider("Monthly debt payments as a share of income", 5.0, 65.0, step=1.0, key="dti", format="%.0f%%")
    st.selectbox("Payments today", list(LATE), format_func=LATE.get, key="dpd_now",
                 on_change=keep_record_consistent)
    st.selectbox("Worst in the last 12 months", [k for k in LATE if k >= s.dpd_now],
                 format_func=LATE.get, key="worst_dpd_12m")
    with st.expander("More details"):
        st.number_input("Amount borrowed ($)", 20_000, 2_000_000, step=5_000, key="orig_balance")
        s.balance = min(s.balance, s.orig_balance)
        st.number_input("Still owed ($)", 1_000, s.orig_balance, step=5_000, key="balance")
        st.slider("Loan as a share of the home's value when granted", 20.0, 100.0, step=1.0,
                  key="orig_ltv", format="%.0f%%")
        st.slider("Interest rate", 2.5, 9.0, step=0.05, key="rate", format="%.2f%%",
                  help="The average market rate was 3.95% in December 2017.")
        st.selectbox("Loan length", [180, 240, 360], format_func=lambda m: f"{m // 12} years", key="term_months")
        s.age_months = min(s.age_months, s.term_months - 12)
        st.slider("Months since it was granted", 0, s.term_months - 12, key="age_months")
        st.selectbox("Purpose", list(PURPOSE), format_func=PURPOSE.get, key="purpose")
        st.selectbox("Came through", list(CHANNEL), format_func=CHANNEL.get, key="channel")
        st.selectbox("State", STATE_ORDER, format_func=STATES.get, key="state")
        st.checkbox("Two or more borrowers", key="two_borrowers")
        st.checkbox("Has mortgage insurance", key="has_mi")
    return Loan(**{f: s[f] for f in Loan.__dataclass_fields__})


# ---------------------------------------------------------------------- results
def verdict(loan: Loan, r: dict) -> None:
    st.metric("Set aside for this loan", usd(r["ecl"]),
              help="Expected credit loss, averaged over four economic scenarios.")
    st.markdown(f"That is **{pct(r['ecl'] / loan.balance)}** of the {usd(loan.balance)} still owed.")
    ratio = r["pd12"] / r["pd12_orig"]
    if r["stage"] == 1:
        st.success("**Stage 1: performing.** The bank covers losses expected over the next 12 months. "
                   "The loan is not 30 days late, and its risk has not risen sharply since it was granted.",
                   icon=":material/check_circle:")
    elif r["stage"] == 2:
        why = ("It is at least 30 days late." if loan.dpd_now else
               f"Its risk of default is {ratio:.1f} times what it was when the loan was granted.")
        st.warning(f"**Stage 2: risk has risen.** {why} The bank must now cover losses over the loan's "
                   "remaining life, up to 10 years, which is why the amount jumps.", icon=":material/warning:")
    else:
        st.error("**Stage 3: in default.** The loan is 90 or more days late. The bank covers the loss it "
                 "expects after selling the home.", icon=":material/error:")


def risk_tiles(r: dict) -> None:
    a, b, c = st.columns(3)
    a.metric("Score", r["score"], help="Every 20 points doubles the odds of the loan staying good.")
    b.metric("Default risk, next 12 months", pct(r["pd12"]) if r["stage"] < 3 else "Defaulted",
             help=f"It was {pct(r['pd12_orig'])} on the day the loan was granted.")
    c.metric("Loss if it defaults", f"{100 * r['lgd']:.0f}%", help="Share of the balance lost at today's home value.")


def scenario_chart(r: dict) -> None:
    d = pd.DataFrame({"scenario": list(r["ecl_by_scenario"]), "ecl": list(r["ecl_by_scenario"].values())})
    d["note"] = d.scenario.map(SCENARIO_NOTE)
    d["weight"] = d.scenario.map(model().weights)
    base = alt.Chart(d).encode(
        y=alt.Y("scenario:N", sort=None, title=None, axis=axis(labelColor=INK)),
        x=alt.X("ecl:Q", title=None, axis=None, scale=alt.Scale(domain=[0, d.ecl.max() * 1.18])),
        tooltip=[alt.Tooltip("scenario", title="Scenario"), alt.Tooltip("note", title="Economy"),
                 alt.Tooltip("weight", title="Weight", format=".0%"),
                 alt.Tooltip("ecl", title="Reserve", format="$,.0f")])
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        color=alt.Color("scenario:N", legend=None,
                        scale=alt.Scale(domain=list(SCENARIO_COLORS), range=list(SCENARIO_COLORS.values()))))
    show((bars + base.mark_text(align="left", dx=6, color=INK, fontSize=13).encode(text=alt.Text("ecl:Q", format="$,.0f")))
         .properties(height=150))


def lifetime_chart(r: dict) -> None:
    d = pd.concat([pd.DataFrame({"scenario": k, "year": [(i + 1) / 4 for i in range(len(v))], "pd": v})
                   for k, v in r["curves"].items()])
    color = alt.Color("scenario:N", scale=alt.Scale(domain=list(SCENARIO_COLORS), range=list(SCENARIO_COLORS.values())),
                      legend=alt.Legend(title=None, orient="top", labelColor=INK, symbolType="stroke"))
    base = alt.Chart(d).encode(
        x=alt.X("year:Q", title="Years from now", axis=axis(tickMinStep=1, format="d")),
        y=alt.Y("pd:Q", title=None, axis=axis(format="~%", grid=True, gridOpacity=.5, tickCount=4)))
    hover = alt.selection_point(fields=["year"], nearest=True, on="pointermove", empty=False)
    wide = base.transform_pivot("scenario", value="pd", groupby=["year"])
    rule = wide.mark_rule(color=MUTED).encode(
        y=alt.Y(), opacity=alt.condition(hover, alt.value(.5), alt.value(0)),
        tooltip=[alt.Tooltip("year:Q", title="Year", format=".2f")]
        + [alt.Tooltip(f"{k}:Q", format=".2%") for k in SCENARIO_COLORS]).add_params(hover)
    show((base.mark_line(strokeWidth=2).encode(color=color) + rule).properties(height=260))


def points_chart(r: dict) -> None:
    d = r["points"].assign(name=lambda t: t.feature.map(FEATURE), diff=lambda t: t.points - t.average)
    d["effect"] = (d["diff"] >= 0).map({True: "Safer", False: "Riskier"})
    d = d[d["diff"].abs() >= 0.5]
    lim = max(d["diff"].abs().max() * 1.2, 5)
    base = alt.Chart(d).encode(
        y=alt.Y("name:N", title=None, axis=axis(labelColor=INK),
                sort=alt.EncodingSortField("diff", order="ascending")),
        x=alt.X("diff:Q", title="Points vs the average loan",
                axis=axis(tickCount=5, labelExpr="datum.value > 0 ? '+' + datum.label : datum.label"), scale=alt.Scale(domain=[-lim, lim])),
        tooltip=[alt.Tooltip("name", title="Factor"), alt.Tooltip("points", title="Points", format=".0f"),
                 alt.Tooltip("average", title="Average loan", format=".0f")])
    bars = base.mark_bar(size=14, cornerRadiusEnd=4).encode(
        color=alt.Color("effect:N", scale=alt.Scale(domain=["Safer", "Riskier"],
                                                    range=[BLUE, "#eb6263" if DARK else "#ec4647"]),
                        legend=alt.Legend(title=None, orient="top", labelColor=INK)))
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    show((bars + zero).properties(height=alt.Step(26)))


def loan_tab() -> None:
    if "credit_score" not in st.session_state:
        st.session_state.example = "Typical borrower"
        use_example()
    st.segmented_control("Start from an example", list(EXAMPLES), key="example", on_change=use_example)
    left, right = st.columns([3, 2], gap="large")
    with right:
        loan = loan_form()
    r = score(loan)
    with left:
        verdict(loan, r)
        risk_tiles(r)
        if r["stage"] < 3:
            st.subheader("The reserve depends on the economy")
            scenario_chart(r)
            st.caption("The amount set aside is the average of these four, weighted 15%, 55%, 25% and 5%.")
        else:
            st.subheader("What moves the score")
            points_chart(r)
    if r["stage"] < 3:
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader("What moves the score")
            points_chart(r)
        with right:
            st.subheader("Chance of default over time")
            lifetime_chart(r)
    with st.expander("See these numbers as tables"):
        a, b = st.columns(2)
        a.dataframe(pd.DataFrame({"Scenario": list(r["ecl_by_scenario"]),
                                  "Weight": [f"{w:.0%}" for w in model().weights.values()],
                                  "Reserve": [f"${v:,.0f}" for v in r["ecl_by_scenario"].values()],
                                  "Default within 5 years": [f"{v[min(19, len(v) - 1)]:.2%}" for v in r["curves"].values()]}),
                    hide_index=True)
        b.dataframe(pd.DataFrame({"Factor": r["points"].feature.map(FEATURE),
                                  "Points": r["points"].points.round().astype(int),
                                  "Average loan": r["points"].average.round().astype(int)}), hide_index=True)


# -------------------------------------------------------------------- portfolio
def portfolio_tab() -> None:
    s, scen = model().summary, table("ecl_by_scenario.csv", index_col=0)
    st.markdown(f"The same model run on **{s['loans']:,} real mortgages** worth \\${s['exposure'] / 1e9:.1f}B, "
                "as of December 2017. Change how likely each economy is and the total reserve moves.")
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.subheader("How likely is each economy?")
        raw = {k: st.slider(f"{k}: {SCENARIO_NOTE[k][0].lower() + SCENARIO_NOTE[k][1:]}", 0, 100,
                            round(100 * w), key=f"w_{k}") for k, w in model().weights.items()}
        total = sum(raw.values())
        if total and total != 100:
            st.caption(f"These add up to {total}, so each is scaled to make 100%.")
    weights = {k: v / total for k, v in raw.items()} if total else model().weights
    ecl = sum(scen.ecl[k] * w for k, w in weights.items())
    with left:
        a, b = st.columns(2)
        change = ecl / s["ecl_weighted"] - 1
        a.metric("Total to set aside", f"\\${ecl / 1e6:.1f}M",
                 delta=f"{change:+.1%} vs the report" if abs(change) >= 5e-4 else None, delta_color="inverse")
        b.metric("Share of all lending", f"{ecl / s['exposure']:.2%}")
        if not total:
            st.info("All four are at zero, so this shows the report's original weights.")
        colors = SCENARIO_COLORS | {"Your average": ORANGE}
        d = scen.loc[list(SCENARIO_COLORS), ["ecl"]].reset_index(names="scenario")
        d.loc[len(d)] = ["Your average", ecl]
        base = alt.Chart(d).encode(
            y=alt.Y("scenario:N", sort=None, title=None, axis=axis(labelColor=INK)),
            x=alt.X("ecl:Q", axis=None, scale=alt.Scale(domain=[0, d.ecl.max() * 1.18])),
            tooltip=[alt.Tooltip("scenario", title="If this happens"), alt.Tooltip("ecl", title="Reserve", format="$,.0f")])
        bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(color=alt.Color(
            "scenario:N", legend=None, scale=alt.Scale(domain=list(colors), range=list(colors.values()))))
        labels = base.transform_calculate(t="format(datum.ecl / 1e6, '$.0f') + 'M'").mark_text(
            align="left", dx=6, color=INK, fontSize=13).encode(text="t:N")
        show((bars + labels).properties(height=185))
        st.caption("Blue bars show the reserve if that economy were certain. The orange bar is your weighted average.")
        st.subheader("Where the money goes")
        t = table("ecl_by_stage.csv", index_col=0).loc[["1", "2", "3"]]
        st.dataframe(pd.DataFrame({
            "Stage": ["1: performing", "2: risk has risen", "3: in default"],
            "Loans": [f"{v:,.0f}" for v in t.loans], "Share of lending": [f"{v:.1f}%" for v in t.exposure_share_pct],
            "Reserve": [f"${v / 1e6:.1f}M" for v in t.ecl], "Reserve per $100 lent": [f"${v:.2f}" for v in t.coverage_pct]}),
            hide_index=True)
        share2 = t.ecl["2"] / t.ecl.sum()
        st.markdown(f"Stage 2 is only {t.exposure_share_pct['2']:.1f}% of lending but takes {share2:.0%} of the reserve. "
                    f"In a severe recession the total rises to \\${s['stress_ecl'] / 1e6:.0f}M "
                    f"({s['stress_uplift_pct']:+.0f}%), counting the extra loans that move into Stage 2.")


# ------------------------------------------------------------------- validation
def two_series(d: pd.DataFrame, x_type: str, x_title: str, x_axis: alt.Axis, names: dict[str, str], log=False) -> None:
    long = d.melt(id_vars=d.columns[0], value_vars=list(names), var_name="k", value_name="v")
    long["series"] = long.k.map(names)
    enc = alt.Chart(long).encode(
        x=alt.X(f"{d.columns[0]}:{x_type}", title=x_title, axis=x_axis),
        y=alt.Y("v:Q", title=None,
                axis=axis(format="~%", grid=True, gridOpacity=.5, **({"values": [.001, .01, .1]} if log else {"tickCount": 4})),
                scale=alt.Scale(type="log", domain=[.0003, .2]) if log else alt.Scale()),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(names.values()), range=[ORANGE, BLUE]),
                        legend=alt.Legend(title=None, orient="top", labelColor=INK)),
        tooltip=[alt.Tooltip(d.columns[0], title=x_title), alt.Tooltip("series", title="Series"),
                 alt.Tooltip("v", title="Rate", format=".2%")])
    chart = enc.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60 if x_type == "O" else 25, filled=True))
    show(chart.properties(height=280))


def validation_tab() -> None:
    m = pd.read_json(OUT / "pd_metrics.json", typ="series")
    oot = m["out_of_time"]
    st.markdown("The scoring model learned from data up to 2015. These results are for **later years it never saw**.")
    a, b, c = st.columns(3)
    a.metric("Ranking power (Gini)", f"{oot['gini_scorecard']:.2f}",
             help=f"0 is a coin toss, 1 is perfect. It was {m['holdout']['gini_scorecard']:.2f} on unseen loans from the training years.")
    b.metric("Predicted default rate", f"{oot['mean_pd_pit']:.2%}")
    c.metric("Actual default rate", f"{oot['observed_dr']:.2%}")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Predicted and actual, by risk grade")
        g = table("calibration_out_of_time.csv")[["grade", "observed_dr", "mean_pd"]]
        two_series(g, "O", "Risk grade, 1 is safest", axis(labelAngle=0),
                   {"observed_dr": "Actual", "mean_pd": "Predicted"}, log=True)
        st.caption("Log scale. Grade 9 is the weak spot: 3.49% defaulted against 2.26% predicted.")
    with right:
        st.subheader("Defaults over the five years after 2017")
        bt = table("lifetime_pd_backtest.csv").assign(year=lambda t: t.quarter / 4)[
            ["year", "observed_cum_dr", "predicted_base"]]
        two_series(bt, "Q", "Years after December 2017", axis(tickMinStep=1, format="d"),
                   {"observed_cum_dr": "Actual", "predicted_base": "Predicted"})
        st.caption("The long-run forecast is too cautious: 2.41% predicted by year five, 1.59% actual.")
    st.subheader("Where it falls short")
    st.markdown(
        "- **Recent missed payments are under-predicted.** Loans that missed a payment and caught up default more "
        "than the model expects. They need a model of their own.\n"
        "- **COVID broke the link with unemployment.** Payment holidays kept people out of default, so the model "
        "expected far more defaults in 2020 than happened.\n"
        f"- **The loans changed.** The stability index is {m['psi_score']:.2f}, above the usual 0.25 alarm, mainly because "
        "loans aged and house prices jumped.")
    st.markdown(f"The [model document]({REPO}/blob/main/docs/MODEL_DOCUMENTATION.md) lists all eight findings with fixes.")


# ------------------------------------------------------------------------- page
st.title("How much should a bank set aside for this mortgage?")
st.markdown("Banks must reserve money for loans that may go bad, under an accounting rule called IFRS 9. "
            "This model works out how much, using what happened to **180,000 real US mortgages**. "
            f"Built by Agniva Ganguly. [See the code]({REPO})")
one, many, trust = st.tabs(["Score a loan", "The whole portfolio", "Can you trust it?"])
with one:
    loan_tab()
with many:
    portfolio_tab()
with trust:
    validation_tab()
st.divider()
st.caption("A portfolio project, not a lending tool. Loans here are made up; the model was fitted on Freddie Mac's "
           "Single-Family Loan-Level Dataset and no loan records are included. Each loan is scored as of December 2017, "
           "and its risk when granted assumes the same economy. Scenarios are illustrative.")
