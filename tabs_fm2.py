"""GeoFlux frac versus mine: planned-stage screening and notes tabs."""
import altair as alt
import pandas as pd
import streamlit as st

from tabs_fm import COLORS


def render_planned(S):
    if S.planned is None:
        st.info("Planned-stage screening needs a wellbore trajectory. Upload one in the sidebar, or use the demo.")
        return
    a, b, c = S.envelope
    src = "observed on this job" if S.env_observed else "set by hand"
    st.write(f"Expected cloud half-extents ({src}): **{a:,.0f} m** along X, **{b:,.0f} m** along Y, **{c:,.0f} m** vertical; "
             f"safety factor **{S.safety:g}**.")
    if S.env_table is not None and len(S.env_table):
        with st.expander("Envelope observed stage by stage (95th percentile of offsets from each stage's centre)"):
            st.dataframe(S.env_table.round(0), hide_index=True)
    t = S.planned
    k = st.columns(3)
    for col, lab in zip(k, ["Red", "Amber", "Green"]):
        col.metric(f"{lab} planned stages", int((t["Status"] == lab).sum()))
    st.dataframe(t.round({"X": 0, "Y": 0, "Z": 0, "Distance_m": 0, "Clearance_ratio": 2}), hide_index=True)
    rules = alt.Chart(pd.DataFrame({"y": [S.safety, 1.5 * S.safety]})).mark_rule(strokeDash=[5, 4], color="gray").encode(y="y:Q")
    bars = alt.Chart(t).mark_bar().encode(
        x=alt.X("Stage:O"), y=alt.Y("Clearance_ratio:Q", title="Clearance ratio (distance / expected extent)"),
        color=alt.Color("Status:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))))
    st.altair_chart((bars + rules).properties(width="container", height=260,
                    title="Planned stages: below the first line the expected cloud reaches the workings"))
    st.caption("Stages are placed evenly along the wellbore. The clearance ratio is the distance from the stage to the nearest "
               "working, scaled by the expected cloud half-extent in that direction. Red: the safety-inflated cloud reaches "
               "a working. Amber: within 1.5 times the safety factor. The expected cloud is an assumption (use the observed "
               "one, or a regional analog) and fluid can travel farther than the events: a screening aid only.")


def render_notes(S=None):
    st.markdown(
        "**What this does**\n"
        "- Converts frac and mine coordinates to one frame (elevation, positive up) and checks that they overlap.\n"
        "- Measures every event's 3-D distance to the nearest working, and a clearance that subtracts the location error.\n"
        "- Flags stages by closest approach and by large events near workings, and screens planned stages with an "
        "expected cloud size.\n\n"
        "**What it does not do**\n"
        "- A microseismic cloud is not the fracture or fluid extent: fluid can travel farther without detectable events, "
        "and events can be triggered on faults beyond the stimulated volume.\n"
        "- No ground-motion estimate, no stress or support assessment, no fault slip analysis, no use of the mine's own "
        "seismic network. The thresholds are placeholders.\n"
        "- It does not replace the mine's rock engineers, its seismic risk management plan, or regulator requirements. "
        "Do not use it as a compliance statement.\n\n"
        "**Biggest practical risk**\n"
        "- Coordinate and Z-convention mismatches between the frac contractor and the mine survey. The page checks for "
        "this, but only you can confirm the datum and grid.")


# END OF FILE: tabs_fm2.py