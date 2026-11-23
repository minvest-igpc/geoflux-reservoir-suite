"""GeoFlux portfolio NPV: tab renderers."""
import altair as alt
import pandas as pd
import streamlit as st

import geoflux_runs as runs


def _m(v):
    return v / 1e6


def render_total(S):
    s, m = S.summary, S.summary["model"]
    k = st.columns(5)
    for col, lab, v in zip(k[:4], ["Portfolio NPV P90 (low)", "P50", "P10 (high)", "Mean"], [m["P90"], m["P50"], m["P10"], m["Mean"]]):
        col.metric(lab, f"{_m(v):,.1f} M")
    k[4].metric("Chance NPV > 0", f"{s['p_positive'] * 100:.0f} %")
    st.markdown(f"**Three views of the same {S.n_wells} wells (NPV, millions)**")
    rows = [("A. Sum of each well's own percentiles (all wells move together)", s["sum_of_wells"]),
            ("B. This model: shared price, cost and geology drivers", m),
            ("C. If the wells were independent (not realistic)", s["independent"])]
    st.dataframe(pd.DataFrame([{"View": n, "P90 (low)": _m(v["P90"]), "P50": _m(v["P50"]), "P10 (high)": _m(v["P10"]),
                                "Mean": _m(v["Mean"])} for n, v in rows]).round(1), hide_index=True)
    st.caption("View B lies between A and C. Price and cost risk hits every well at once, so it does not diversify away; "
               "analog scatter between wells does. Adding well-level P90s (A) is far too pessimistic as a statement about "
               "the portfolio, and independence (C) is far too optimistic. Means agree in all three.")
    st.altair_chart((alt.Chart(pd.DataFrame({"NPV": _m(s["total"])})).mark_bar().encode(
        x=alt.X("NPV:Q", bin=alt.Bin(maxbins=50), title="Portfolio NPV (millions)"), y="count():Q")
        + alt.Chart(pd.DataFrame({"z": [0.0]})).mark_rule(color="#d62728", strokeWidth=2).encode(x="z:Q")).properties(
        width="container", height=240, title="Distribution of portfolio NPV (red line = zero)"))
    st.markdown(f"Base capital: **{_m(S.capex_total):,.0f} M** across {S.n_wells} wells "
                f"(P50 NPV per unit of capex: {m['P50'] / S.capex_total:.2f}).")
    st.warning("What this includes: one price and cost scenario shared by all wells, a shared geology factor, each well's own "
               "analog outcome, and optional staggering. What it leaves out: well-by-well cost overruns, schedule risk, "
               "interference between wells, shared facilities, fiscal changes, and netting of tax losses between wells "
               "(tax here is per well, which overstates tax when some wells lose money). A screening estimate, not a valuation.")


def render_drivers(S):
    d = S.decomp.copy()
    for c in ["P90", "P50", "P10", "Width_P10_minus_P90", "Std"]:
        d[c] = _m(d[c])
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        y=alt.Y("Case:N", sort=None, title=None), x=alt.X("Width_P10_minus_P90:Q", title="P10 minus P90 of portfolio NPV (millions)"),
        color=alt.condition(alt.datum.Case == "All drivers", alt.value("#444"), alt.value("#1f77b4"))).properties(
        width="container", height=220, title="How wide the NPV range is when only one driver varies"))
    st.dataframe(d.round(1), hide_index=True)
    st.caption("Each row varies one driver and holds the rest at base. The widths do not add up, because drivers interact. "
               "A driver with a long bar is where narrowing your uncertainty (a better price view, a hedge, better geology "
               "data) pays off most.")


def render_groups(S):
    g = S.groups.copy()
    for c in ["P90", "P50", "P10", "Mean"]:
        g[c] = _m(g[c])
    g["P_positive"] = (g["P_positive"] * 100).round(0)
    st.markdown("**By group (NPV, millions)**")
    st.dataframe(g.round(1), hide_index=True)
    st.markdown("**Development plan used**")
    st.dataframe(S.plan, hide_index=True)
    w = S.summary["wells"].copy()
    for c in ["P90", "P50", "P10", "Mean"]:
        w[c] = _m(w[c])
    with st.expander("Each planned well (NPV, millions)"):
        st.dataframe(w.round(2), hide_index=True)


def render_record(S):
    st.write(f"Engine version **{S.rec['engine_version']}**, seed **{S.rec['seed']}**.")
    st.code(S.rec["inputs_sha256"], language=None)
    st.download_button("Download run record (JSON)", runs.record_json(S.rec), "geoflux_portfolio_npv_record.json", "application/json")


# END OF FILE: tabs_pnpv.py