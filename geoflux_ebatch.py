"""GeoFlux vectorised economics: NPV for many rate curves at once.

Matches geoflux_econ.cash_flow exactly (tested), but each row can carry its own
price, cost and capex draws, so a whole Monte Carlo runs in one pass. Rows are
independent scenarios; column t is month t.
"""
import numpy as np

import geoflux_econ as econ


def npv_batch(q, deck, over=None, extra_cost=None):
    """q: (m, T) monthly rates in BOE/d. over: optional {key: scalar or (m,) array}
    that replaces a deck value per row (oil_price, gas_price, var_opex,
    fixed_opex_month, capex...). extra_cost: optional additional cost per BOE that can
    vary by month, shape (T,) or (m, T), e.g. a carbon cost. Returns
    (npv, eur_boe, life_months), each (m,)."""
    d = {**econ.DEFAULT_DECK, **deck}
    over = over or {}
    q = np.asarray(q, dtype=float)
    m, T = q.shape

    def col(key):
        return np.broadcast_to(np.asarray(over.get(key, d[key]), dtype=float), (m,))[:, None]

    vol = q * econ.DAYS_PER_MONTH
    gas_mcf = vol * d["gas_share"] * econ.MCF_PER_BOE
    oil_bbl = vol * (1.0 - d["gas_share"])
    ngl_bbl = gas_mcf / 1000.0 * d["ngl_yield"]
    mult, oil_p, gas_p = d["price_mult"], col("oil_price"), col("gas_price")
    revenue = (oil_bbl * (mult * oil_p + d["oil_diff"])
               + gas_mcf * (1.0 - d["gas_shrink"]) * (mult * gas_p + d["gas_diff"])
               + ngl_bbl * d["ngl_price_pct"] / 100.0 * mult * oil_p)
    royalty = revenue * d["royalty_pct"] / 100.0
    extra = 0.0 if extra_cost is None else np.broadcast_to(np.asarray(extra_cost, dtype=float), (m, T))
    opcf = (revenue - royalty) * (1.0 - d["prod_tax_pct"] / 100.0) - vol * (col("var_opex") + extra) - col("fixed_opex_month")
    neg = opcf < 0
    life = np.where(neg.any(axis=1), neg.argmax(axis=1), T)
    t_idx = np.arange(T)[None, :]
    alive = t_idx < life[:, None]
    capex = col("capex")
    months_dep = int(round(d["dep_years"] * 12))
    dep = np.where(t_idx < months_dep, capex / max(months_dep, 1), 0.0)
    cf = np.where(alive, opcf - np.maximum(opcf - dep, 0.0) * d["tax_pct"] / 100.0, 0.0)
    r_m = (1.0 + d["disc_rate_pct"] / 100.0) ** (1.0 / 12.0) - 1.0
    disc = (1.0 + r_m) ** (-(np.arange(T) + 1.0))
    last = np.clip(life - 1, 0, T - 1)
    abandon = np.where(life > 0, d["abandon_cost"] * disc[last], 0.0)
    npv = -capex[:, 0] + (cf * disc[None, :]).sum(axis=1) - abandon
    return npv, (vol * alive).sum(axis=1), life


# END OF FILE: geoflux_ebatch.py