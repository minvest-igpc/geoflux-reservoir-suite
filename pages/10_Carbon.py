# geoflux/pages/10_Carbon.py - GeoFlux Carbon-cost scenarios (PROTOTYPE)
#
# Not validated. A screening estimate that only reflects the inputs you supply.

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st

import geoflux_agg as agg
import geoflux_carbon as cb
import geoflux_dca as dca
import geoflux_demo as demo
import geoflux_io as gio
import geoflux_models as gm
import geoflux_risk as risk
import geoflux_runs as runs
import tabs_carbon

try:
    st.set_page_config(page_title="GeoFlux: Carbon (prototype)", layout="wide")
except Exception:
    pass


@st.cache_data(show_spinner=False)
def demo_prod():
    return demo.make_synthetic_production(months=30)


@st.cache_data(show_spinner="Simulating decline uncertainty...")
def simulate(model, t, q, years, terminal, qlim, n, seed):
    f = gm.fit(model, t, q)
    return (f, gm.probabilistic(model, f, n, years, terminal, qlim, seed)) if f else (None, None)


st.sidebar.header("Production data")
prod_file = st.sidebar.file_uploader("Production history (.csv)", type=["csv", "txt"], help="Date and Rate_boed (BOE/d).")
if prod_file is not None:
    prod, err, notes = gio.load_production(prod_file)
    if err:
        st.error(f"Upload failed: {err}")
        st.stop()
    is_demo = False
else:
    prod, notes, is_demo = demo_prod(), [], True

st.sidebar.header("Forecast")
model = st.sidebar.selectbox("Decline model", list(gm.MODELS), format_func=gm.label)
terminal = st.sidebar.slider("Arps terminal decline (effective %/year)", 0.0, 15.0, 6.0, 0.5)
years = st.sidebar.slider("Horizon (years)", 5, 40, 20)
qlim = st.sidebar.number_input("Economic limit rate (BOE/d)", 0.0, 500.0, 10.0, 1.0)
n_samples = st.sidebar.slider("Monte Carlo samples", 100, 2000, 500, 100)
seed = int(st.sidebar.number_input("Random seed", 0, 10**6, 0, 1))

st.sidebar.header("Products and prices")
gas_share = st.sidebar.slider("Gas share of BOE (%)", 0, 100, 30) / 100.0
oil_price = st.sidebar.number_input("Oil price per bbl", 0.0, 500.0, 65.0, 1.0)
gas_price = st.sidebar.number_input("Gas price per Mcf", 0.0, 50.0, 3.0, 0.1)
oil_diff = st.sidebar.number_input("Oil differential per bbl", -50.0, 50.0, -3.0, 0.5)
gas_diff = st.sidebar.number_input("Gas differential per Mcf", -10.0, 10.0, -0.3, 0.1)
st.sidebar.header("Costs and fiscal terms")
royalty = st.sidebar.number_input("Royalty (%)", 0.0, 50.0, 12.5, 0.5)
ptax = st.sidebar.number_input("Production tax (% of net revenue)", 0.0, 30.0, 5.0, 0.5)
itax = st.sidebar.number_input("Income tax (%)", 0.0, 60.0, 27.0, 1.0, help="Placeholder. Set from your fiscal terms.")
dep_years = st.sidebar.number_input("Depreciation period (years)", 0.0, 30.0, 7.0, 1.0)
var_opex = st.sidebar.number_input("Variable opex per BOE", 0.0, 200.0, 8.0, 0.5)
fixed_opex = st.sidebar.number_input("Fixed opex per month", 0.0, 1e7, 15000.0, 1000.0)
capex_m = st.sidebar.number_input("Capex (millions)", 0.0, 500.0, 10.0, 0.5)
abandon = st.sidebar.number_input("Abandonment cost", 0.0, 1e8, 150000.0, 10000.0)
disc = st.sidebar.number_input("Discount rate (%/year)", 0.0, 50.0, 10.0, 0.5)

st.sidebar.header("Emissions intensity (kg CO2e per BOE)")
i_lo = st.sidebar.number_input("Low", 0.0, 1000.0, 30.0, 5.0)
i_mid = st.sidebar.number_input("Base", 0.0, 1000.0, 60.0, 5.0)
i_hi = st.sidebar.number_input("High", 0.0, 1000.0, 90.0, 5.0)
if not i_lo <= i_mid <= i_hi:
    st.sidebar.error("Need low <= base <= high.")
    st.stop()
st.sidebar.header("Carbon price uncertainty (risk view)")
p_lo = st.sidebar.number_input("Starting price: low", 0.0, 2000.0, 5.0, 5.0)
p_mid = st.sidebar.number_input("Starting price: most likely", 0.0, 2000.0, 30.0, 5.0)
p_hi = st.sidebar.number_input("Starting price: high", 0.0, 2000.0, 120.0, 5.0)
g_lo, g_mid, g_hi = (st.sidebar.number_input(f"Escalation %/yr: {n}", 0.0, 50.0, v, 1.0) for n, v in
                     [("low", 0.0), ("most likely", 5.0), ("high", 10.0)])
start_year = st.sidebar.number_input("Carbon cost starts after (years)", 0.0, 20.0, 0.0, 0.5)
if not (p_lo <= p_mid <= p_hi and g_lo <= g_mid <= g_hi):
    st.sidebar.error("Each range needs low <= most likely <= high.")
    st.stop()

deck = {"oil_price": oil_price, "gas_price": gas_price, "oil_diff": oil_diff, "gas_diff": gas_diff, "gas_share": gas_share,
        "royalty_pct": royalty, "prod_tax_pct": ptax, "var_opex": var_opex, "fixed_opex_month": fixed_opex,
        "capex": capex_m * 1e6, "abandon_cost": abandon, "tax_pct": itax, "dep_years": dep_years, "disc_rate_pct": disc}
spec = {"oil_price": (oil_price * 0.7, oil_price, oil_price * 1.3), "gas_price": (gas_price * 0.6, gas_price, gas_price * 1.4),
        "capex": (deck["capex"] * 0.85, deck["capex"], deck["capex"] * 1.15),
        "var_opex": (var_opex * 0.8, var_opex, var_opex * 1.2), "fixed_opex_month": (fixed_opex * 0.8, fixed_opex, fixed_opex * 1.2)}

t = dca.production_time_axis(prod["Date"])
q = prod["Rate_boed"].to_numpy(dtype=float)
fit, sim = simulate(model, t, q, years, terminal, qlim, n_samples, seed)
if fit is None:
    st.error("The decline model could not be fitted. Try another model or more production points.")
    st.stop()
base_rates = gm.forecast_monthly(model, fit["params"], years, terminal)

st.title("GeoFlux: Carbon-Cost Scenarios")
st.warning("PROTOTYPE: not validated. A screening estimate that only reflects the inputs you supply. Not tax or "
           "regulatory advice. Enter the effective carbon price you actually pay.")
(st.warning if is_demo else st.info)("PRODUCTION DATA SOURCE: " + (
    "SYNTHETIC DEMONSTRATION WELL (not real)" if is_demo else f"UPLOADED: {prod_file.name} ({len(prod)} points)"))
for n_ in notes:
    st.caption(f"Data note: {n_}")

st.subheader("Carbon price scenarios (edit the table)")
default = pd.DataFrame([{"Name": "Low", "Price": 10.0, "Growth_pct": 3.0, "Start_year": start_year},
                        {"Name": "Base", "Price": 30.0, "Growth_pct": 5.0, "Start_year": start_year},
                        {"Name": "High", "Price": 100.0, "Growth_pct": 7.0, "Start_year": start_year},
                        {"Name": "Stress", "Price": 300.0, "Growth_pct": 7.0, "Start_year": start_year}])
edited = st.data_editor(default, num_rows="dynamic", hide_index=True, key=f"carbon_table_{start_year}", column_config={
    "Name": st.column_config.TextColumn("Scenario"),
    "Price": st.column_config.NumberColumn("Starting price (per tCO2e)", min_value=0.0, max_value=5000.0, step=5.0),
    "Growth_pct": st.column_config.NumberColumn("Escalation (%/yr)", min_value=0.0, max_value=50.0, step=1.0),
    "Start_year": st.column_config.NumberColumn("Starts after (years)", min_value=0.0, max_value=30.0, step=0.5)})
rows = edited.dropna()
rows = rows[rows["Name"].astype(str).str.strip() != ""].to_dict("records")
if not rows:
    st.info("Add at least one scenario to the table.")
    st.stop()
names = [r["Name"] for r in rows]
base_name = st.selectbox("Scenario for the abatement view and the price curve", names, index=names.index("Base") if "Base" in names else 0)
brow = next(r for r in rows if r["Name"] == base_name)

scen = cb.scenarios(base_rates, deck, i_mid, rows)
breakeven = cb.breakeven_price(base_rates, deck, i_mid, brow["Growth_pct"], brow["Start_year"])
top = max(300.0, 1.5 * (breakeven or 0.0))
curve = pd.DataFrame([{"Price": float(c), "NPV": float(cb.npv_with_carbon(base_rates, deck, c, brow["Growth_pct"], brow["Start_year"], i_mid)[0][0])}
                      for c in np.linspace(0.0, top, 31)])
cspec = {"price": (p_lo, p_mid, p_hi), "growth": (g_lo, g_mid, g_hi), "intensity": (i_lo, i_mid, i_hi), "start_year": start_year}
mc = cb.monte_carlo(sim["rates"], deck, spec, cspec, seed)
abate = cb.abatement_value(base_rates, deck, i_mid, brow["Price"], brow["Growth_pct"], brow["Start_year"], [0.1, 0.2, 0.3, 0.4, 0.5])

rec = runs.make_record("carbon_scenarios", {"production": prod, "model": model, "terminal_pct": terminal, "horizon_years": years,
                                            "q_limit": qlim, "deck": deck, "intensity": [i_lo, i_mid, i_hi], "scenarios": rows,
                                            "carbon_ranges": cspec, "n": n_samples, "seed": seed},
                       {"scenarios": scen, "breakeven_price": breakeven, "npv_with": cb.summarise(mc["npv_with"]),
                        "npv_without": cb.summarise(mc["npv_without"])}, seed)
S = SimpleNamespace(scen=scen, base_name=base_name, breakeven=breakeven, curve=curve, mc=mc, abate=abate, intensity=i_mid, rec=rec)
tabs = st.tabs(["Scenarios", "Risk", "Abatement", "Notes & limits", "Run record"])
with tabs[0]:
    tabs_carbon.render_scenarios(S)
with tabs[1]:
    tabs_carbon.render_risk(S)
with tabs[2]:
    tabs_carbon.render_abatement(S)
with tabs[3]:
    tabs_carbon.render_notes(S)
with tabs[4]:
    tabs_carbon.render_record(S)

# END OF FILE: 10_Carbon.py