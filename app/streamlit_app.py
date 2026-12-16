"""IFRS 9 demo: score a made-up mortgage with the fitted model and see the reserve it needs.

Run locally:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import base64
import random
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from demo_model import OUT, DemoModel, Loan

REPO = "https://github.com/AgnivaG26/ifrs9-ecl"
st.set_page_config(page_title="IFRS 9 credit loss demo", page_icon=":material/account_balance:",
                   layout="wide")

# One light theme for everyone. Asking Streamlit for the theme returns the visitor's system
# setting, not what the page shows, so a "dark" branch would draw pale text on this white page.
INK, MUTED, BLUE, RISK, PICK = "#10233f", "#56657c", "#1f56a8", "#d9480f", "#f2a600"
# Scenarios run from mild to severe, so they share one hue that deepens with severity.
SCENARIO_COLORS = {"Upside": "#8db3e6", "Base": "#5588d0", "Downside": "#2a60b0", "Severe": "#12366f"}
SCENARIO_NOTE = {"Upside": "Unemployment falls to 3.8%, house prices rise 10%",
                 "Base": "Unemployment drifts to 4.6%, house prices rise 6%",
                 "Downside": "Unemployment reaches 7%, house prices fall 8%",
                 "Severe": "Unemployment reaches 10%, house prices fall 25%"}

SHORT_NOTE = {"Upside": "unemployment 3.8%, homes +10%", "Base": "unemployment 4.6%, homes +6%",
              "Downside": "unemployment 7%, homes −8%", "Severe": "unemployment 10%, homes −25%"}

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
    "Missed a payment": Loan(credit_score=690, dti=40.0, worst_dpd_12m=1),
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


def pct(x: float) -> str:
    return f"{100 * x:.2f}%" if x < 0.1 else f"{100 * x:.1f}%"


def use_example() -> None:
    """Load an example. Clicking the selected one again resets it."""
    s = st.session_state
    s.example = s.last_example = s.example or s.last_example
    for field in Loan.__dataclass_fields__:
        s[field] = getattr(EXAMPLES[s.example], field)


def mark_example() -> None:
    """Highlight an example only while every control still matches it."""
    s = st.session_state
    s.example = next((name for name, e in EXAMPLES.items()
                      if all(s[f] == getattr(e, f) for f in Loan.__dataclass_fields__)), None)


def keep_record_consistent() -> None:
    """A loan that is late today has been at least that late in the past year."""
    s = st.session_state
    s.worst_dpd_12m = max(s.worst_dpd_12m, s.dpd_now)


def axis(**kw) -> alt.Axis:
    return alt.Axis(**({"grid": False, "ticks": False, "domain": False, "labelColor": MUTED,
                        "titleColor": MUTED, "titleFontWeight": "normal", "labelLimit": 260, "gridColor": "#dbe4f1",
                        "labelFontSize": 14, "titleFontSize": 14} | kw))


def show(chart: alt.Chart, **kw) -> None:
    st.altair_chart(chart.configure_view(stroke=None), width="stretch", **kw)


# ----------------------------------------------------------------------- inputs
def loan_form() -> Loan:
    s = st.session_state
    st.slider("Credit score", 500, 850, key="credit_score")
    st.slider("Loan as a share of the home's value today", 20.0, 150.0, step=1.0, key="current_ltv",
              format="%.0f%%", help="Above 100%, the borrower owes more than the home is worth.")
    st.slider("Monthly debt payments as a share of income", 5.0, 65.0, step=1.0, key="dti", format="%.0f%%")
    a, b = st.columns(2, gap="small")
    a.selectbox("Payments today", list(LATE), format_func=LATE.get, key="dpd_now",
                on_change=keep_record_consistent)
    b.selectbox("Worst in past year", [k for k in LATE if k >= s.dpd_now],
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
@st.cache_data
def street_plan(lit: int) -> str:
    """1,000 houses in blocks of fifty; the first `lit` of a fixed shuffle are picked out.

    The order never changes, so raising the risk adds houses to the ones already lit."""
    order = random.Random(9).sample(range(1000), 1000)
    on, paths = set(order[:lit]), {True: [], False: []}
    for i in range(1000):
        row, col = divmod(i, 40)
        x, y = col * 12 + col // 10 * 9, row * 12 + row // 5 * 8
        paths[i in on].append(f"M{x} {y + 4.5}l4.5-4.5 4.5 4.5v4.5h-9z")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 504 329">'
           f'<path fill="#fff" fill-opacity=".3" d="{"".join(paths[False])}"/>'
           f'<path fill="#ffc53d" d="{"".join(paths[True])}"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def answer_panel(loan: Loan, r: dict) -> None:
    stage, lost = r["stage"], r["lgd"]
    if stage < 3:
        n = round(1000 * r["pd12"])
        count = (f"about <b>{n}</b> {'is' if n == 1 else 'are'}" if n else "<b>fewer than 1</b> is")
        line = f"Of 1,000 loans like this one, {count} expected to default within a year."
        picture = f'<img src="{street_plan(n)}" alt="1,000 houses, {n} of them highlighted">'
    else:
        line = "What the bank expects to lose and recover after selling the home."
        picture = (f'<div class="split"><div class="lost" style="flex:{lost:.3f}">{lost:.0%} lost</div>'
                   f'<div class="kept" style="flex:{1 - lost:.3f}">{1 - lost:.0%} recovered</div></div>')
    why = {
        1: "The bank covers losses expected over the next 12 months. The loan is not 30 days late, and its "
           "risk has not risen sharply since it was granted.",
        2: ("The loan is at least 30 days late." if loan.dpd_now else
            f"The risk of default is {r['pd12'] / r['pd12_orig']:.1f} times what it was when the loan was granted.")
           + " The bank must now cover losses over the loan's remaining life, up to 10 years, so the amount jumps.",
        3: "The loan is 90 or more days late, so the bank covers the full loss it expects.",
    }[stage]
    names = ["Stage 1: performing", "Stage 2: risk has risen", "Stage 3: in default"]
    marks = "".join(f'<li class="{"now " + ("one", "two", "three")[i] if i + 1 == stage else ""}"'
                    f'{" aria-current=true" if i + 1 == stage else ""}>{n}</li>' for i, n in enumerate(names))
    st.html(f"""<section class="plan">
      <div class="top">
        <div class="words">
          <p class="ask">Set aside for this loan</p>
          <p class="amount">${r["ecl"]:,.0f}</p>
          <p class="share">{pct(r["ecl"] / loan.balance)} of the ${loan.balance:,.0f} still owed</p>
          <p class="count">{line}</p>
        </div>
        {picture}
      </div>
      <ol class="stages">{marks}</ol>
      <p class="why">{escape(why)}</p>
    </section>""")


def risk_tiles(r: dict) -> None:
    a, b, c = st.container(key="figures").columns(3)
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
    bars = base.mark_bar(size=24, cornerRadiusEnd=4).encode(
        color=alt.Color("scenario:N", legend=None,
                        scale=alt.Scale(domain=list(SCENARIO_COLORS), range=list(SCENARIO_COLORS.values()))))
    show((bars + base.mark_text(align="left", dx=6, color=INK, fontSize=14).encode(text=alt.Text("ecl:Q", format="$,.0f")))
         .properties(height=190))


def lifetime_chart(r: dict) -> None:
    d = pd.concat([pd.DataFrame({"scenario": k, "year": [(i + 1) / 4 for i in range(len(v))], "pd": v})
                   for k, v in r["curves"].items()])
    color = alt.Color("scenario:N", scale=alt.Scale(domain=list(SCENARIO_COLORS), range=list(SCENARIO_COLORS.values())),
                      legend=alt.Legend(title=None, orient="top", labelColor=INK, symbolType="stroke", labelFontSize=14))
    base = alt.Chart(d).encode(
        x=alt.X("year:Q", title="Years from now", axis=axis(tickMinStep=1, format="d")),
        y=alt.Y("pd:Q", title=None, axis=axis(format="~%", grid=True, gridOpacity=.5, tickCount=3, labelFlush=False)))
    hover = alt.selection_point(fields=["year"], nearest=True, on="pointermove", empty=False)
    wide = base.transform_pivot("scenario", value="pd", groupby=["year"])
    rule = wide.mark_rule(color=MUTED).encode(
        y=alt.Y(), opacity=alt.condition(hover, alt.value(.5), alt.value(0)),
        tooltip=[alt.Tooltip("year:Q", title="Year", format=".2f")]
        + [alt.Tooltip(f"{k}:Q", format=".2%") for k in SCENARIO_COLORS]).add_params(hover)
    show((base.mark_line(strokeWidth=2).encode(color=color) + rule).properties(height=260))


def point_gaps(r: dict) -> pd.DataFrame:
    return r["points"].assign(name=lambda t: t.feature.map(FEATURE), diff=lambda t: t.points - t.average)


def score_story(r: dict) -> None:
    d = point_gaps(r)
    top = d.loc[d["diff"].abs().idxmax()]
    st.markdown(f"This loan scores **{r['score']}**. The average loan scores **{d.average.sum():.0f}**. "
                f"Higher is safer, and every 20 points doubles the odds of the loan staying good.\n\n"
                f"The biggest factor here is **{top['name'][0].lower() + top['name'][1:]}**: {abs(top['diff']):.0f} points "
                f"{'better' if top['diff'] > 0 else 'worse'} than the average loan.")


def points_chart(r: dict) -> None:
    d = point_gaps(r)
    d = d[d["diff"].abs() >= 0.5].sort_values("diff")
    d["effect"] = (d["diff"] > 0).map({True: "Safer", False: "Riskier"})
    d["label"] = d["diff"].map(lambda v: f"{v:+.0f}".replace("-", "\u2212"))
    lo, hi = min(d["diff"].min(), 0), max(d["diff"].max(), 0)
    room = (hi - lo) * 0.12                       # space for the numbers at the bar ends
    base = alt.Chart(d).encode(
        y=alt.Y("name:N", title=None, axis=axis(labelColor=INK),
                sort=list(d.name)),
        x=alt.X("diff:Q", axis=None, scale=alt.Scale(domain=[lo - room, hi + room], nice=False)),
        tooltip=[alt.Tooltip("name", title="Factor"), alt.Tooltip("points", title="Points", format=".0f"),
                 alt.Tooltip("average", title="Average loan", format=".0f")])
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.Color("effect:N", scale=alt.Scale(domain=["Safer", "Riskier"], range=[BLUE, RISK]),
                        legend=alt.Legend(title=None, orient="top", labelColor=INK, labelFontSize=14)))
    text = {"color": INK, "fontSize": 14}
    plus = base.transform_filter("datum.diff > 0").mark_text(align="left", dx=6, **text).encode(text="label:N")
    minus = base.transform_filter("datum.diff < 0").mark_text(align="right", dx=-6, **text).encode(text="label:N")
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED).encode(x="x:Q")
    show((bars + plus + minus + zero).properties(height=alt.Step(27)))
    st.caption("Points above or below the average loan, for each factor.")


def loan_tab() -> None:
    if "credit_score" not in st.session_state:
        st.session_state.example = "Typical borrower"
        use_example()
    mark_example()
    left, right = st.columns([3, 2], gap="medium")
    with right, st.container(key="loan"):
        live = st.container(key="live")
        st.segmented_control("Start from an example", list(EXAMPLES), key="example", on_change=use_example,
                             width="stretch")
        loan = loan_form()
    r = score(loan)
    with live:
        risk = f"{pct(r['pd12'])} default risk" if r["stage"] < 3 else "In default"
        st.html(f'<p class="live" aria-hidden="true"><strong>${r["ecl"]:,.0f}</strong>'
                f'<span>Stage {r["stage"]}</span><span>{risk}</span></p>')
    with left:
        answer_panel(loan, r)
        risk_tiles(r)
    if r["stage"] < 3:
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("The reserve depends on the economy")
            scenario_chart(r)
            st.caption("The amount set aside is the average of these four, weighted 15%, 55%, 25% and 5%.")
        with right:
            st.subheader("Chance of default over time")
            lifetime_chart(r)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("What moves the score")
        points_chart(r)
    with right, st.container(key="story"):
        score_story(r)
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
    with right, st.container(key="economies"):
        st.subheader("How likely is each economy?")
        raw = {k: st.slider(f"{k}: {SHORT_NOTE[k]}", 0, 100,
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
        colors = SCENARIO_COLORS | {"Your average": PICK}
        d = scen.loc[list(SCENARIO_COLORS), ["ecl"]].reset_index(names="scenario")
        d.loc[len(d)] = ["Your average", ecl]
        base = alt.Chart(d).encode(
            y=alt.Y("scenario:N", sort=None, title=None, axis=axis(labelColor=INK)),
            x=alt.X("ecl:Q", axis=None, scale=alt.Scale(domain=[0, d.ecl.max() * 1.18])),
            tooltip=[alt.Tooltip("scenario", title="If this happens"), alt.Tooltip("ecl", title="Reserve", format="$,.0f")])
        bars = base.mark_bar(size=24, cornerRadiusEnd=4).encode(color=alt.Color(
            "scenario:N", legend=None, scale=alt.Scale(domain=list(colors), range=list(colors.values()))))
        labels = base.transform_calculate(t="format(datum.ecl / 1e6, '$.0f') + 'M'").mark_text(
            align="left", dx=6, color=INK, fontSize=14).encode(text="t:N")
        show((bars + labels).properties(height=185))
        st.caption("Blue bars show the reserve if that economy were certain. The yellow bar is your weighted average.")
    st.subheader("Where the money goes")
    left, right = st.columns([3, 2], gap="large")
    t = table("ecl_by_stage.csv", index_col=0).loc[["1", "2", "3"]]
    rows = "".join(
        f"<tr><td>{name}</td><td>{x.loans:,.0f}</td><td>{x.exposure_share_pct:.1f}%</td>"
        f"<td>${x.ecl / 1e6:.1f}M</td><td>${x.coverage_pct:.2f}</td></tr>"
        for name, x in zip(["1: performing", "2: risk has risen", "3: in default"], t.itertuples()))
    left.html('<table class="ledger"><thead><tr><th>Stage</th><th>Loans</th><th>Share of lending</th>'
              f"<th>Reserve</th><th>Reserve per $100 lent</th></tr></thead><tbody>{rows}</tbody></table>")
    share2 = t.ecl["2"] / t.ecl.sum()
    right.markdown(f"Stage 2 is only **{t.exposure_share_pct['2']:.1f}%** of lending but takes **{share2:.0%}** of the "
                   f"reserve.\n\nIn a severe recession the total rises to **\\${s['stress_ecl'] / 1e6:.0f}M** "
                   f"({s['stress_uplift_pct']:+.0f}%), counting the extra loans that move into Stage 2.\n\n"
                   "This table uses the report's original weights.")


# ------------------------------------------------------------------- validation
def two_series(d: pd.DataFrame, x_type: str, x_title: str, x_axis: alt.Axis, names: dict[str, str], log=False) -> None:
    long = d.melt(id_vars=d.columns[0], value_vars=list(names), var_name="k", value_name="v")
    long["series"] = long.k.map(names)
    enc = alt.Chart(long).encode(
        x=alt.X(f"{d.columns[0]}:{x_type}", title=x_title, axis=x_axis),
        y=alt.Y("v:Q", title=None,
                axis=axis(format="~%", grid=True, gridOpacity=.5, labelFlush=False, **({"values": [.001, .01, .1]} if log else {"tickCount": 4})),
                scale=alt.Scale(type="log", domain=[.0003, .2]) if log else alt.Scale()),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(names.values()), range=[RISK, BLUE]),
                        legend=alt.Legend(title=None, orient="top", labelColor=INK, labelFontSize=14)),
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
st.html(Path(__file__).with_name("style.css"))
st.html(f"""<header class="masthead">
  <h1>How much should a bank set aside for this mortgage?</h1>
  <p>Banks must reserve money for loans that may go bad, under an accounting rule called IFRS&nbsp;9. This model works
  out how much, using what happened to 180,000 real US mortgages. Built by Agniva Ganguly.
  <a href="{REPO}" target="_blank" rel="noopener">See the code</a></p>
</header>""")
one, many, trust = st.tabs(["Score a loan", "The whole portfolio", "Can you trust it?"])
with one:
    loan_tab()
with many:
    portfolio_tab()
with trust:
    validation_tab()
st.html("""<footer class="colophon"><p>This is a portfolio project, not a lending tool. Loans you build on the first
tab are made up. The portfolio results come from real mortgages in Freddie Mac's Single-Family Loan-Level Dataset, shown
only as totals. Everything is scored as of December 2017, and each loan's risk when granted assumes the same economy.
The four economies are illustrative.</p></footer>""")
