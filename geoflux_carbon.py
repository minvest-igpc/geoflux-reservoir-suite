"""GeoFlux carbon-cost scenarios.

A carbon cost is a cost per BOE that can start late and escalate, so it enters the
cash flow month by month (not as a flat opex line):

    cost per BOE (month t) = carbon price(t) [currency / tCO2e] x intensity [kg CO2e / BOE] / 1000
    carbon price(t) = 0 before the start month, then c0 x (1 + growth) ^ (years since start)

Enter the EFFECTIVE price you actually pay (net of any tax-free allowances or offsets).
Scope 1 and 2 only: customers' combustion (scope 3) is not included. Whether the cost
is deductible follows the deck's income-tax treatment (it is treated as an operating cost).
"""
import numpy as np

import geoflux_agg as agg
import geoflux_ebatch as eb
import geoflux_risk as risk


def price_path(c0, growth_pct, start_year, T):
    """Carbon price by month. c0 and growth_pct may be scalars or (m,) arrays;
    returns (T,) or (m, T)."""
    scalar = np.ndim(c0) == 0 and np.ndim(growth_pct) == 0
    c0, g = np.atleast_1d(np.asarray(c0, dtype=float)), np.atleast_1d(np.asarray(growth_pct, dtype=float))
    k = np.arange(T)
    start = int(round(start_year * 12))
    yrs = np.maximum(k - start, 0) / 12.0
    path = np.where(k >= start, c0[:, None] * (1.0 + g[:, None] / 100.0) ** yrs[None, :], 0.0)
    return path[0] if scalar else path


def cost_per_boe(path, kg_per_boe):
    intensity = np.asarray(kg_per_boe, dtype=float)
    return np.asarray(path) * (intensity[:, None] if intensity.ndim == 1 else intensity) / 1000.0


def npv_with_carbon(rates, deck, c0, growth_pct, start_year, kg_per_boe, over=None):
    """NPV, EUR, life and total carbon cost (undiscounted) for each row of rates."""
    rates = np.atleast_2d(rates)
    T = rates.shape[1]
    extra = cost_per_boe(price_path(c0, growth_pct, start_year, T), kg_per_boe)
    npv, eur, life = eb.npv_batch(rates, deck, over, extra_cost=extra)
    vol = rates * 30.4375 * (np.arange(T)[None, :] < life[:, None])
    paid = (vol * np.broadcast_to(extra, rates.shape)).sum(axis=1)
    return npv, eur, life, paid


def scenarios(rates, deck, kg_per_boe, table):
    """table: rows with Name, Price, Growth_pct, Start_year. Returns one row per
    scenario, plus the no-carbon reference, for a single rate curve."""
    q = np.atleast_2d(rates)
    base_npv, base_eur, _ = eb.npv_batch(q, deck)
    out = [{"Scenario": "No carbon cost", "Price": 0.0, "Growth_pct": 0.0, "Start_year": 0.0, "NPV": float(base_npv[0]),
            "NPV_change": 0.0, "EUR_boe": float(base_eur[0]), "Carbon_paid": 0.0}]
    for r in table:
        npv, eur, _, paid = npv_with_carbon(q, deck, r["Price"], r["Growth_pct"], r["Start_year"], kg_per_boe)
        out.append({"Scenario": r["Name"], "Price": float(r["Price"]), "Growth_pct": float(r["Growth_pct"]),
                    "Start_year": float(r["Start_year"]), "NPV": float(npv[0]), "NPV_change": float(npv[0] - base_npv[0]),
                    "EUR_boe": float(eur[0]), "Carbon_paid": float(paid[0])})
    return out


def breakeven_price(rates, deck, kg_per_boe, growth_pct=0.0, start_year=0.0, hi=5000.0):
    """Starting carbon price at which NPV falls to zero. 0.0 if NPV is already <= 0
    without carbon; None if even `hi` does not reach zero (e.g. zero intensity)."""
    from scipy.optimize import brentq

    def f(c):
        return float(npv_with_carbon(rates, deck, c, growth_pct, start_year, kg_per_boe)[0][0])
    if f(0.0) <= 0:
        return 0.0
    if f(hi) > 0:
        return None
    return float(brentq(f, 0.0, hi))


def abatement_value(rates, deck, kg_per_boe, c0, growth_pct, start_year, reductions):
    """Gain in NPV from cutting emissions intensity by each fraction in `reductions`
    (the most you could justify spending on the cut, in today's money)."""
    base = float(npv_with_carbon(rates, deck, c0, growth_pct, start_year, kg_per_boe)[0][0])
    return [{"Reduction": float(r), "NPV": float(npv_with_carbon(rates, deck, c0, growth_pct, start_year,
                                                                kg_per_boe * (1.0 - r))[0][0]),
             "Value_of_cut": float(npv_with_carbon(rates, deck, c0, growth_pct, start_year, kg_per_boe * (1.0 - r))[0][0] - base)}
            for r in reductions]


def monte_carlo(rates, deck, spec, carbon_spec, seed=0, price_corr=0.5):
    """Paired Monte Carlo: each decline sample gets one economic draw and one carbon
    draw. carbon_spec: {'price': (lo, mode, hi), 'growth': (...), 'intensity': (...),
    'start_year': float}. Returns NPV without and with carbon, and carbon paid."""
    n = len(rates)
    over = risk.sample_inputs(spec, n, seed, price_corr)
    rng = np.random.default_rng(seed + 777)
    u = rng.random((n, 3))
    c0 = risk._tri_ppf(u[:, 0], *carbon_spec["price"])
    g = risk._tri_ppf(u[:, 1], *carbon_spec["growth"])
    inten = risk._tri_ppf(u[:, 2], *carbon_spec["intensity"])
    npv0, _, _ = eb.npv_batch(rates, deck, over)
    npv1, eur1, _, paid = npv_with_carbon(rates, deck, c0, g, carbon_spec["start_year"], inten, over)
    return {"npv_without": npv0, "npv_with": npv1, "paid": paid, "eur_with": eur1, "c0": c0, "growth": g, "intensity": inten}


def summarise(npv):
    return {**agg.percentiles(npv), "P_positive": float((np.asarray(npv) > 0).mean())}


# END OF FILE: geoflux_carbon.py