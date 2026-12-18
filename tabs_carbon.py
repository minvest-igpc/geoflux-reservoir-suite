"""GeoFlux carbon scenarios: tab renderers."""
import altair as alt
import pandas as pd
import streamlit as st

import geoflux_carbon as cb
import geoflux_runs as runs


def _m(v):
    return v / 1e6


def render_scenarios(S):
    df = pd.DataFrame(S.scen)
    ref, ch = df.iloc[0], df[df["Scenario"] == S.base_name].iloc[0]
    k = st.columns(5)
    k[0].metric("NPV with no carbon cost", f"{_m(ref['NPV']):,.2f} M")
    k[1].metric(f"NPV in '{S.base_name}'", f"{_m(ch['NPV']):,.2f} M", f"{_m(ch['NPV_change']):,.2f} M")
    k[2].metric("Producing volume (EUR)", f"{ch['EUR_boe'] / 1e3:,.0f} MBOE", f"{(ch['EUR_boe'] / ref['EUR_boe'] - 1) * 100:,.0f} %")
    k[3].metric("Carbon paid (undiscounted)", f"{_m(ch['Carbon_paid']):,.2f} M")
    k[4].metric("Breakeven starting carbon price", f"{S.breakeven:,.0f}" if S.breakeven else ("already <= 0" if S.breakeven == 0 else "above range"))
    show = df.assign(NPV=_m(df["NPV"]), NPV_change=_m(df["NPV_change"]), Carbon_paid=_m(df["Carbon_paid"]), EUR_MBOE=df["EUR_boe"] / 1e3)
    st.dataframe(show[["Scenario", "Price", "Growth_pct", "Start_year", "NPV", "NPV_change", "EUR_MBOE", "Carbon_paid"]].round(2), hide_index=True)
    bars = alt.Chart(df.assign(NPV_M=_m(df["NPV"]))).mark_bar().encode(
        x=alt.X("Scenario:N", sort=None, title=None), y=alt.Y("NPV_M:Q", title="NPV (millions)"),
        color=alt.condition(alt.datum.NPV_M < 0, alt.value("#d62728"), alt.value("#1f77b4")))
    zero = alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(color="gray").encode(y="z:Q")
    st.altair_chart((bars + zero).properties(width="container", height=240, title="NPV by carbon scenario"))
    cur = S.curve.assign(NPV_M=_m(S.curve["NPV"]))
    st.altair_chart((alt.Chart(cur).mark_line().encode(
        x=alt.X("Price:Q", title="Starting carbon price (per tCO2e)"), y=alt.Y("NPV_M:Q", title="NPV (millions)"))
        + alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(color="#d62728").encode(y="z:Q")).properties(
        width="container", height=240, title=f"NPV against starting carbon price ('{S.base_name}' escalation and timing)"))
    st.caption("A carbon cost does more than trim margin: it lifts the economic limit, so the last barrels stop paying their "
               "way and EUR falls. Enter the EFFECTIVE price you pay, net of any tax-free allowances or offsets.")


def render_risk(S):
    r = S.mc
    a, b = cb.summarise(r["npv_without"]), cb.summarise(r["npv_with"])
    rows = []
    for lab, key in [("P90 (low)", "P90"), ("P50", "P50"), ("P10 (high)", "P10"), ("Mean", "Mean")]:
        rows.append({"NPV (millions)": lab, "Without carbon": _m(a[key]), "With carbon": _m(b[key]), "Change": _m(b[key] - a[key])})
    rows.append({"NPV (millions)": "Chance NPV > 0 (%)", "Without carbon": a["P_positive"] * 100, "With carbon": b["P_positive"] * 100,
                 "Change": (b["P_positive"] - a["P_positive"]) * 100})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True)
    flips = float(((r["npv_without"] > 0) & (r["npv_with"] <= 0)).mean())
    k = st.columns(3)
    k[0].metric("Expected NPV cost of carbon", f"{_m(a['Mean'] - b['Mean']):,.2f} M")
    k[1].metric("Futures where carbon flips NPV negative", f"{flips * 100:.0f} %")
    k[2].metric("Median carbon paid (undiscounted)", f"{_m(float(pd.Series(r['paid']).median())):,.2f} M")
    h = pd.concat([pd.DataFrame({"NPV": _m(r["npv_without"]), "Case": "Without carbon"}),
                   pd.DataFrame({"NPV": _m(r["npv_with"]), "Case": "With carbon"})])
    st.altair_chart(alt.Chart(h).mark_bar(opacity=0.55).encode(
        x=alt.X("NPV:Q", bin=alt.Bin(maxbins=50), title="NPV (millions)"), y=alt.Y("count():Q", stack=None), color="Case:N").properties(
        width="container", height=260, title="NPV distribution with and without carbon"))
    st.caption("Each future draws oil and gas prices, costs, the decline outcome, and a carbon price path and emissions "
               "intensity from the ranges in the sidebar. The two columns are paired: same future, with and without carbon.")


def render_abatement(S):
    df = pd.DataFrame(S.abate).assign(Reduction=lambda d: d["Reduction"] * 100, Value_M=lambda d: _m(d["Value_of_cut"]), NPV_M=lambda d: _m(d["NPV"]))
    st.write(f"At the **'{S.base_name}'** carbon scenario, cutting emissions intensity from {S.intensity:g} kg CO2e per BOE:")
    st.dataframe(df[["Reduction", "NPV_M", "Value_M"]].rename(columns={"Reduction": "Cut (%)", "NPV_M": "NPV after cut (M)",
                                                                       "Value_M": "Most worth spending (M)"}).round(2), hide_index=True)
    st.altair_chart(alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("Reduction:Q", title="Emissions cut (%)"), y=alt.Y("Value_M:Q", title="Value of the cut (millions)")).properties(
        width="container", height=240, title="Most you could justify spending on abatement, today's money"))
    st.caption("This is the gain in NPV from a cut, before paying for it. If an abatement option costs more than this, it does "
               "not pay for itself under this carbon scenario. It ignores the option's own operating cost and any "
               "regulatory or licence benefits, which can change the answer.")


def render_notes(S=None):
    st.markdown(
        "**What this does**\n"
        "- Adds a carbon cost per BOE, by month, that can start late and escalate, to the same cash flow as the "
        "other economics pages.\n"
        "- Scenarios, a breakeven starting price, a paired Monte Carlo with and without carbon, and the value of an "
        "emissions cut.\n\n"
        "**What it does not do**\n"
        "- Scope 1 and 2 only: customers' combustion (scope 3) is excluded. No offsets market, no carbon border "
        "adjustments, no pass-through of the cost into the selling price.\n"
        "- The intensity is a single number per barrel for the whole life. Real intensity changes with water cut, "
        "flaring, electrification and methane leaks.\n"
        "- Enter the effective price after allowances. Tax rules differ by jurisdiction and change; this is not tax "
        "advice, and the cost is treated as deductible like other operating costs.\n"
        "- A screening estimate, not a regulatory or reporting calculation.")


def render_record(S):
    st.write(f"Engine version **{S.rec['engine_version']}**, seed **{S.rec['seed']}**.")
    st.code(S.rec["inputs_sha256"], language=None)
    st.download_button("Download run record (JSON)", runs.record_json(S.rec), "geoflux_carbon_record.json", "application/json")


# END OF FILE: tabs_carbon.py