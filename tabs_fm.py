"""GeoFlux frac versus mine: overview, stage clearance and events tabs."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import geoflux_runs as runs

COLORS = {"Green": "#2ca02c", "Amber": "#ff9f1c", "Red": "#d62728"}


def _geometry(S, xf, yf, title, colour_by):
    d = S.d if len(S.d) <= 20000 else S.d.sample(20000, random_state=0)
    enc = (alt.Color("Dist_to_working_m:Q", scale=alt.Scale(scheme="plasma_r"), title="Distance to workings (m)")
           if colour_by == "Distance to workings" else alt.Color("Stage:N", sort=None))
    pts = alt.Chart(d).mark_circle(size=14, opacity=0.5).encode(
        x=alt.X(f"{xf}:Q", scale=alt.Scale(zero=False)), y=alt.Y(f"{yf}:Q", scale=alt.Scale(zero=False)), color=enc,
        tooltip=["Time:T", "Magnitude:Q", "Stage:N", "Dist_to_working_m:Q"])
    layers = [pts, alt.Chart(S.mine).mark_line(color="black", strokeWidth=3).encode(x=f"{xf}:Q", y=f"{yf}:Q", detail="Name:N")]
    if S.well is not None:
        layers.append(alt.Chart(S.well).mark_line(color="#1f77b4", strokeWidth=2).encode(x=f"{xf}:Q", y=f"{yf}:Q", detail="Name:N"))
    return alt.layer(*layers).properties(title=title, width="container", height=340)


def render_overview(S):
    t = S.table
    k = st.columns(6)
    k[0].metric("Events", f"{len(S.d):,}")
    k[1].metric("Closest event", f"{S.d['Dist_to_working_m'].min():,.0f} m")
    k[2].metric("Smallest clearance", f"{S.d['Clearance_m'].min():,.0f} m")
    k[3].metric("Red stages", int((t["Status"] == "Red").sum()))
    k[4].metric("Amber stages", int((t["Status"] == "Amber").sum()))
    k[5].metric("Green stages", int((t["Status"] == "Green").sum()))
    if S.gap > 500:
        st.error(f"The event cloud and the workings are {S.gap:,.0f} m apart. That usually means a coordinate-system or "
                 "Z-convention mismatch (depth against elevation, a wrong surface elevation, or different grids). Check the "
                 "settings in the sidebar before trusting any number below.")
    elif S.gap > 100:
        st.warning(f"The event cloud and the workings are {S.gap:,.0f} m apart in a bounding-box sense. That may be genuine "
                   "separation, but check the coordinate settings.")
    colour = st.radio("Colour events by", ["Stage", "Distance to workings"], horizontal=True, key="fm_colour")
    c1, c2 = st.columns(2)
    c1.altair_chart(_geometry(S, "X", "Y", "Plan view (X-Y)", colour))
    c2.altair_chart(_geometry(S, "X", "Z", "Section view (X-Z, elevation up)", colour))
    st.caption("Black = mine workings, blue = wellbore. Both are shown in the common frame after your conversions. If the "
               "picture looks wrong (workings nowhere near the events, or the section upside down), fix the settings first.")


def render_stages(S):
    t = S.table.copy()
    st.dataframe(t.round({"Closest_m": 0, "P5_m": 0, "Median_m": 0, "Min_clearance_m": 0}), hide_index=True)
    base = alt.Chart(t).encode(x=alt.X("Stage:N", sort=None))
    bars = base.mark_bar().encode(y=alt.Y("Closest_m:Q", title="Closest event to a working (m)"),
                                  color=alt.Color("Status:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))),
                                  tooltip=["Stage", "Closest_m", "Min_clearance_m", "Status", "Why"])
    rules = alt.Chart(pd.DataFrame({"y": [S.alert, S.caution]})).mark_rule(strokeDash=[5, 4], color="gray").encode(y="y:Q")
    st.altair_chart((bars + rules).properties(width="container", height=280,
                    title=f"Closest approach by stage (dashed: alert {S.alert:g} m, caution {S.caution:g} m)"))
    if "Time" in S.d:
        near = S.d[S.d["Dist_to_working_m"] <= S.alert].sort_values("Time")
        if len(near):
            near = near.assign(Cumulative=np.arange(1, len(near) + 1))
            st.altair_chart(alt.Chart(near).mark_line(point=True).encode(
                x="Time:T", y=alt.Y("Cumulative:Q", title=f"Events within {S.alert:g} m (cumulative)")).properties(
                width="container", height=200, title="When the close events happened"))
    st.caption("Red means an event's location error reaches a working; Amber means an event inside the alert distance, or a "
               "large event inside the caution distance. The thresholds are placeholders: your mine's rock engineers and "
               "regulator set the real ones. 'Clearance' is distance minus the chosen multiple of each event's location error.")


def render_events(S):
    near = S.d[S.d["Dist_to_working_m"] <= S.caution].sort_values("Clearance_m")
    st.write(f"**{len(near):,}** events within {S.caution:g} m of a working.")
    cols = [c for c in ["Time", "Stage", "Magnitude", "Dist_to_working_m", "Clearance_m", "Nearest_working", "Loc_Error_m"] if c in near]
    st.dataframe(near[cols].head(200).round({"Magnitude": 2, "Dist_to_working_m": 1, "Clearance_m": 1, "Loc_Error_m": 1}), hide_index=True)
    if len(S.d):
        sc = S.d if len(S.d) <= 8000 else S.d.sample(8000, random_state=0)
        pts = alt.Chart(sc).mark_circle(size=25, opacity=0.5).encode(
            x=alt.X("Dist_to_working_m:Q", title="Distance to nearest working (m)"),
            y=alt.Y("Magnitude:Q", scale=alt.Scale(zero=False)), tooltip=["Time:T", "Stage:N", "Magnitude:Q", "Dist_to_working_m:Q"])
        rules = alt.Chart(pd.DataFrame({"x": [S.alert, S.caution]})).mark_rule(strokeDash=[5, 4], color="gray").encode(x="x:Q")
        st.altair_chart((pts + rules).properties(width="container", height=280, title="Magnitude against distance to the workings"))


def render_record(S):
    st.write(f"Engine version **{S.rec['engine_version']}**, seed **{S.rec['seed']}**.")
    st.code(S.rec["inputs_sha256"], language=None)
    st.download_button("Download run record (JSON)", runs.record_json(S.rec), "geoflux_frac_vs_mine_record.json", "application/json")
    st.download_button("Download stage clearance (CSV)", S.table.to_csv(index=False).encode(), "stage_clearance.csv", "text/csv")


# END OF FILE: tabs_fm.py