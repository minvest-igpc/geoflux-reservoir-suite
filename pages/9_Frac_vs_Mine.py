# geoflux/pages/9_Frac_vs_Mine.py - GeoFlux hydraulic fracturing versus mine workings (PROTOTYPE)
#
# Not validated. A screening aid for rock engineers: not a compliance statement.

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

import pandas as pd
import streamlit as st

import geoflux_fm as fm
import geoflux_fmdata as fd
import geoflux_frac as frac
import geoflux_io as gio
import geoflux_mine as mine
import geoflux_runs as runs
import tabs_fm
import tabs_fm2

try:
    st.set_page_config(page_title="GeoFlux: Frac vs Mine (prototype)", layout="wide")
except Exception:
    pass


@st.cache_data(show_spinner=False)
def demo():
    return fd.make_demo()


st.sidebar.header("Data")
f_ev = st.sidebar.file_uploader("Frac events (.csv)", type=["csv", "txt"], help="Time, X, Y, Z, Magnitude (and Loc_Error_m if known).")
f_st = st.sidebar.file_uploader("Treatment stage log (.csv, optional)", type=["csv", "txt"])
f_well = st.sidebar.file_uploader("Wellbore (.csv, optional)", type=["csv", "txt"], help="Name, X, Y, Z points.")
f_mine = st.sidebar.file_uploader("Mine workings (.csv)", type=["csv", "txt"], help="Name, X, Y, Z points; rows with the same Name form a polyline.")
notes, stages, well, is_demo = [], None, None, f_ev is None
if is_demo:
    cat, stages, well, _fault, workings = demo()
    source = "SYNTHETIC DEMONSTRATION (an invented frac pad and an invented mine, not real)"
else:
    cat, err, w = mine.load_catalogue(f_ev)
    if err:
        st.error(f"Events upload failed: {err}")
        st.stop()
    notes += w
    if f_mine is None:
        st.info("Upload the mine workings to compare against.")
        st.stop()
    workings, err, w = mine.load_workings(f_mine)
    if err:
        st.error(f"Workings upload failed: {err}")
        st.stop()
    notes += w
    for f, name in [(f_st, "stages"), (f_well, "well")]:
        if f is not None:
            obj, err, w = (gio.load_treatment_log if name == "stages" else mine.load_workings)(f)
            if err:
                st.error(f"Upload failed ({f.name}): {err}")
                st.stop()
            notes += w
            stages, well = (obj, well) if name == "stages" else (stages, obj)
    source = f"UPLOADED: {f_ev.name} ({len(cat):,} events)"

st.sidebar.header("Coordinates (check these first)")
fz = st.sidebar.radio("Frac Z is", ["Depth below surface (positive down)", "Elevation (positive up)"]).startswith("Depth")
mz = st.sidebar.radio("Mine Z is", ["Elevation (positive up)", "Depth below surface (positive down)"]).startswith("Depth")
surface = st.sidebar.number_input("Surface elevation (m)", -1000.0, 6000.0, fd.SURFACE_ELEV if is_demo else 0.0, 10.0,
                                  help="Needed to convert depth to elevation.")
dx = st.sidebar.number_input("Shift mine X (m)", -5000.0, 5000.0, 0.0, 1.0)
dy = st.sidebar.number_input("Shift mine Y (m)", -5000.0, 5000.0, 0.0, 1.0)
dz = st.sidebar.number_input("Shift mine Z (m)", -5000.0, 5000.0, 0.0, 1.0)
st.sidebar.header("Screening thresholds")
alert = st.sidebar.number_input("Alert distance (m)", 5.0, 2000.0, 100.0, 5.0)
caution = st.sidebar.number_input("Caution distance (m)", 5.0, 5000.0, 200.0, 10.0)
k_sigma = st.sidebar.number_input("Location error multiple", 0.0, 5.0, 2.0, 0.5, help="Clearance = distance minus this multiple of the event's location error.")
amber_mag = st.sidebar.number_input("Large-event magnitude", -3.0, 5.0, 1.0, 0.1)
lag = st.sidebar.number_input("Post-pumping lag assigned to a stage (min)", 0, 480, 60)
st.sidebar.caption("All thresholds are placeholders. Set them with your mine's rock engineers and regulator.")
if caution < alert:
    st.sidebar.error("The caution distance must be at least the alert distance.")
    st.stop()

ev = fm.to_elevation(cat, "depth" if fz else "elevation", surface)
mine_w = fm.shift(fm.to_elevation(workings, "depth" if mz else "elevation", surface), dx, dy, dz)
well_e = fm.to_elevation(well, "depth" if fz else "elevation", surface) if well is not None else None
if stages is not None:
    ev = ev.assign(Stage=frac.assign_stages(ev["Time"], stages, lag))
else:
    ev = ev.assign(Stage="All")
d = fm.events_with_clearance(ev, mine_w, k_sigma)
table = fm.stage_clearance(d, alert, caution, amber_mag)
gap = fm.bbox_gap(ev, mine_w)
env_tab = fm.envelope_from_events(d)

st.sidebar.header("Planned stages")
n_plan = st.sidebar.number_input("Number of planned stages", 1, 200, len(stages) if stages is not None else 12, 1)
use_obs = bool(len(env_tab)) and st.sidebar.checkbox("Use the envelope observed on this job", value=False)
if use_obs:
    envelope = tuple(float(env_tab[c].median()) for c in ["Half_X", "Half_Y", "Half_Z"])
else:
    envelope = (st.sidebar.number_input("Expected half-extent along X (m)", 5.0, 2000.0, 150.0, 10.0),
                st.sidebar.number_input("Expected half-extent along Y (m)", 5.0, 2000.0, 80.0, 10.0),
                st.sidebar.number_input("Expected half-extent vertical (m)", 5.0, 2000.0, 40.0, 5.0))
safety = st.sidebar.number_input("Safety factor", 1.0, 5.0, 1.5, 0.1)
planned = fm.planned_screen(well_e, mine_w, int(n_plan), envelope, safety) if well_e is not None else None

inputs = {"events": cat, "workings": workings, "frac_z_is_depth": fz, "mine_z_is_depth": mz, "surface_elev": surface,
          "mine_shift": [dx, dy, dz], "alert": alert, "caution": caution, "k_sigma": k_sigma, "amber_mag": amber_mag,
          "lag_min": lag, "envelope": list(envelope), "safety": safety, "n_planned": int(n_plan)}
rec = runs.make_record("frac_vs_mine", inputs, {"stage_clearance": table, "bbox_gap_m": gap,
                                                 "planned": planned if planned is not None else None}, 0)

st.title("GeoFlux: Hydraulic Fracturing vs Mine Workings")
st.warning("PROTOTYPE: not validated. A screening aid for rock engineers, not a compliance statement. A microseismic cloud "
           "is not the extent of the fracture or the fluid.")
(st.warning if is_demo else st.info)(f"DATA SOURCE: {source}")
for n_ in notes:
    st.caption(f"Data note: {n_}")

S = SimpleNamespace(d=d, table=table, mine=mine_w, well=well_e, gap=gap, alert=alert, caution=caution, planned=planned,
                    envelope=envelope, env_observed=use_obs, env_table=env_tab, safety=safety, rec=rec)
tabs = st.tabs(["Overview", "Stage clearance", "Events near workings", "Planned stages", "Notes & limits", "Run record"])
with tabs[0]:
    tabs_fm.render_overview(S)
with tabs[1]:
    tabs_fm.render_stages(S)
with tabs[2]:
    tabs_fm.render_events(S)
with tabs[3]:
    tabs_fm2.render_planned(S)
with tabs[4]:
    tabs_fm2.render_notes(S)
with tabs[5]:
    tabs_fm.render_record(S)

# END OF FILE: 9_Frac_vs_Mine.py