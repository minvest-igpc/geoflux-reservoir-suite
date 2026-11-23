# geoflux/pages/8_Portfolio_NPV.py - GeoFlux Portfolio NPV roll-up (PROTOTYPE)
#
# Not validated. A screening estimate that only reflects the analog wells and assumptions you supply.

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

import pandas as pd
import streamlit as st

import geoflux_models as gm
import geoflux_pnpv as pnpv
import geoflux_risk as risk
import geoflux_runs as runs
import geoflux_wells as wl
import tabs_pnpv
import tabs_tc

try:
    st.set_page_config(page_title="GeoFlux: Portfolio NPV (prototype)", layout="wide")
except Exception:
    pass

prod, meta, is_demo, notes, source = tabs_tc.load_wells_sidebar()
series = wl.well_series(prod)

st.sidebar.header("Analog model")
model = st.sidebar.selectbox("Decline model", list(gm.MODELS), format_func=gm.label)
terminal = st.sidebar.slider("Arps terminal decline (effective %/year)", 0.0, 15.0, 6.0, 0.5)
years = st.sidebar.slider("Horizon (years)", 5, 40, 30)
qlim = st.sidebar.number_input("Economic limit rate (BOE/d)", 0.0, 500.0, 10.0, 1.0)
min_points = st.sidebar.slider("Minimum months of data per well", 6, 36, 12)
min_r2 = st.sidebar.slider("Minimum fit R2", 0.5, 0.99, 0.80, 0.01)
beta = st.sidebar.slider("Lateral-length exponent", 0.3, 1.3, 1.0, 0.05, help="1.0: volume proportional to length.")

st.sidebar.header("Prices and products")
gas_share = st.sidebar.slider("Gas share of BOE (%)", 0, 100, 30) / 100.0
oil_price = st.sidebar.number_input("Oil price per bbl", 0.0, 500.0, 65.0, 1.0)
gas_price = st.sidebar.number_input("Gas price per Mcf", 0.0, 50.0, 3.0, 0.1)
oil_diff = st.sidebar.number_input("Oil differential per bbl", -50.0, 50.0, -3.0, 0.5)
gas_diff = st.sidebar.number_input("Gas differential per Mcf", -10.0, 10.0, -0.3, 0.1)
st.sidebar.header("Costs and fiscal terms")
royalty = st.sidebar.number_input("Royalty (%)", 0.0, 50.0, 12.5, 0.5)
ptax = st.sidebar.number_input("Production tax (% of net revenue)", 0.0, 30.0, 5.0, 0.5)
itax = st.sidebar.number_input("Income tax (%)", 0.0, 60.0, 27.0, 1.0, help="Placeholder. Per well; no loss netting.")
dep_years = st.sidebar.number_input("Depreciation period (years)", 0.0, 30.0, 7.0, 1.0)
var_opex = st.sidebar.number_input("Variable opex per BOE", 0.0, 200.0, 8.0, 0.5)
fixed_opex = st.sidebar.number_input("Fixed opex per well per month", 0.0, 1e7, 15000.0, 1000.0)
capex_m = st.sidebar.number_input("Capex per well (millions)", 0.0, 500.0, 9.0, 0.5)
abandon = st.sidebar.number_input("Abandonment cost per well", 0.0, 1e8, 150000.0, 10000.0)
disc = st.sidebar.number_input("Discount rate (%/year)", 0.0, 50.0, 10.0, 0.5)

st.sidebar.header("Shared risk (% of base)")
rng_in = {k: st.sidebar.slider(lab, 20, 250, lohi, 5) for k, lab, lohi in [
    ("oil_price", "Oil price", (70, 130)), ("gas_price", "Gas price", (60, 140)), ("capex", "Capex", (85, 115)),
    ("var_opex", "Variable opex", (80, 120)), ("fixed_opex_month", "Fixed opex", (80, 120))]}
price_corr = st.sidebar.slider("Oil-gas price correlation", 0.0, 1.0, 0.5, 0.1)
geo_sigma = st.sidebar.slider("Shared geology uncertainty (%)", 0, 40, 10) / 100.0
stagger = st.sidebar.slider("Stagger between wells (months)", 0.0, 12.0, 0.0, 0.5)
n_samples = st.sidebar.slider("Scenarios", 200, 3000, 1000, 200)
seed = int(st.sidebar.number_input("Random seed", 0, 10**6, 0, 1))

deck = {"oil_price": oil_price, "gas_price": gas_price, "oil_diff": oil_diff, "gas_diff": gas_diff, "gas_share": gas_share,
        "royalty_pct": royalty, "prod_tax_pct": ptax, "var_opex": var_opex, "fixed_opex_month": fixed_opex,
        "capex": capex_m * 1e6, "abandon_cost": abandon, "tax_pct": itax, "dep_years": dep_years, "disc_rate_pct": disc}
spec = {k: (deck[k] * lo / 100.0, deck[k], deck[k] * hi / 100.0) for k, (lo, hi) in rng_in.items()}

fits, rejected = tabs_tc.fit_all(series, model, terminal, years, qlim, min_points, min_r2)
if not fits:
    st.error("No well could be fitted with these settings.")
    st.stop()

forms = sorted(meta["Formation"].dropna().unique()) if "Formation" in meta else []
lat_med = float(meta["Lateral_m"].median()) if "Lateral_m" in meta and meta["Lateral_m"].notna().any() else 2000.0
if is_demo:
    default_plan = pd.DataFrame([{"Group": "Block A", "Formation": "Formation A", "Lateral_m": 2500.0, "Wells": 6},
                                 {"Group": "Block B", "Formation": "Formation B", "Lateral_m": 3000.0, "Wells": 4}])
else:
    default_plan = pd.DataFrame([{"Group": "Plan 1", "Formation": "All", "Lateral_m": lat_med, "Wells": 5}])

st.title("GeoFlux: Portfolio NPV")
st.warning("PROTOTYPE: not validated. A screening estimate that only reflects the analog wells and assumptions you supply. "
           "Not a valuation, a reserves report, or tax advice.")
(st.warning if is_demo else st.info)(f"WELL DATA SOURCE: {source}")
for n_ in notes:
    st.caption(f"Data note: {n_}")

st.subheader("Development plan (edit the table)")
edited = st.data_editor(default_plan, num_rows="dynamic", hide_index=True, key="plan_npv", column_config={
    "Group": st.column_config.TextColumn("Group"),
    "Formation": st.column_config.SelectboxColumn("Formation", options=["All"] + forms, required=True),
    "Lateral_m": st.column_config.NumberColumn("Lateral (m)", min_value=100.0, max_value=10000.0, step=50.0),
    "Wells": st.column_config.NumberColumn("Wells", min_value=1, max_value=200, step=1)})
plan = edited.dropna()
plan = plan[(plan["Wells"] >= 1) & (plan["Lateral_m"] > 0) & (plan["Group"].astype(str).str.strip() != "")].copy()
plan["Wells"] = plan["Wells"].astype(int)
if plan.empty:
    st.info("Add at least one row to the plan.")
    st.stop()
if plan["Wells"].sum() > 150:
    st.error("Too many wells (limit 150).")
    st.stop()

rows = plan.to_dict("records")
kw = dict(beta=beta, price_corr=price_corr, geo_sigma=geo_sigma, stagger_months=stagger, seed=seed)
res = pnpv.run(rows, fits, meta, deck, spec, n=n_samples, **kw)
for p_ in res["problems"]:
    st.warning(p_)
if res["npv"].shape[1] == 0:
    st.error("No planned well could be sampled.")
    st.stop()
summary = pnpv.summarise(res, seed)
decomp = pnpv.decompose(rows, fits, meta, deck, spec, n=min(n_samples, 1000), **kw)
groups = pnpv.groups_table(res)
n_wells = res["npv"].shape[1]

rec = runs.make_record("portfolio_npv", {"plan": plan, "model": model, "terminal_pct": terminal, "horizon_years": years,
                                         "q_limit": qlim, "beta": beta, "deck": deck, "ranges": spec,
                                         "price_corr": price_corr, "geo_sigma": geo_sigma, "stagger_months": stagger,
                                         "n": n_samples, "seed": seed, "analogs": sorted(fits)},
                       {"npv": summary["model"], "sum_of_wells": summary["sum_of_wells"], "independent": summary["independent"],
                        "p_positive": summary["p_positive"]}, seed)
S = SimpleNamespace(summary=summary, decomp=decomp, groups=groups, plan=plan, n_wells=n_wells,
                    capex_total=deck["capex"] * n_wells, rec=rec)
tabs = st.tabs(["Portfolio NPV", "What drives it", "Groups & wells", "Run record"])
with tabs[0]:
    tabs_pnpv.render_total(S)
with tabs[1]:
    tabs_pnpv.render_drivers(S)
with tabs[2]:
    tabs_pnpv.render_groups(S)
with tabs[3]:
    tabs_pnpv.render_record(S)

# END OF FILE: 8_Portfolio_NPV.py