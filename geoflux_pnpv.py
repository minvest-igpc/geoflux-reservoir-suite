"""GeoFlux portfolio NPV: sum of well NPVs scenario by scenario.

Each scenario (one row of the Monte Carlo) draws, ONCE for the whole portfolio:
  - oil and gas prices (correlated) and the cost environment (capex, opex);
  - a shared geology factor (mean-one lognormal) that scales every well's rates.
Each well then draws its own analog outcome (a bootstrap of fitted analog wells,
scaled by lateral length). Price, cost and shared geology therefore do NOT
diversify away across wells; analog scatter does. Wells can be staggered in time.
"""
import numpy as np
import pandas as pd

import geoflux_agg as agg
import geoflux_ebatch as eb
import geoflux_econ as econ
import geoflux_risk as risk

FREEZE_KEYS = ("price", "costs", "geology", "analog")
_PRICE, _COSTS = ("oil_price", "gas_price"), ("capex", "var_opex", "fixed_opex_month")


def run(plan, fits, meta, deck, spec, n=1000, beta=1.0, price_corr=0.5, geo_sigma=0.10,
        stagger_months=0.0, seed=0, freeze=()):
    """plan: rows with Group, Formation ('All' = any), Lateral_m, Wells.
    freeze: any of 'price', 'costs', 'geology', 'analog' holds that driver at its
    base value (used to see how much each driver contributes).
    Returns {'names', 'groups', 'npv' (n x wells), 'eur', 'problems'}."""
    lateral = dict(zip(meta["Well"], meta["Lateral_m"])) if "Lateral_m" in meta else None
    form = dict(zip(meta["Well"], meta["Formation"])) if "Formation" in meta else {}
    draws = risk.sample_inputs(spec, n, seed, price_corr)
    over = {k: (np.full(n, spec[k][1]) if (("price" in freeze and k in _PRICE) or ("costs" in freeze and k in _COSTS)) else v)
            for k, v in draws.items()}
    rng = np.random.default_rng(seed + 12345)
    g = (np.ones(n) if "geology" in freeze or geo_sigma <= 0
         else np.exp(geo_sigma * rng.standard_normal(n) - geo_sigma ** 2 / 2.0))
    d = {**econ.DEFAULT_DECK, **deck}
    r_m = (1.0 + d["disc_rate_pct"] / 100.0) ** (1.0 / 12.0) - 1.0
    names, groups, npvs, eurs, problems, k = [], [], [], [], [], 0
    for i, row in enumerate(plan):
        pool = [w for w in fits if row["Formation"] in ("All", form.get(w))]
        if len(pool) < 5:
            problems.append(f"{row['Group']}: only {len(pool)} analog wells (need at least 5); skipped.")
            continue
        C = np.vstack([fits[w]["curve"] for w in pool])
        scale = (float(row["Lateral_m"]) / np.array([lateral[w] for w in pool])) ** beta if lateral else np.ones(len(pool))
        eur_pool = np.array([fits[w]["eur"] for w in pool]) * scale
        for j in range(int(row["Wells"])):
            rs = np.random.default_rng(seed * 1000 + i * 100 + j + 7)
            idx = (np.full(n, int(np.argmin(np.abs(eur_pool - np.median(eur_pool))))) if "analog" in freeze
                   else rs.integers(0, len(pool), n))
            npv, eur, _ = eb.npv_batch(C[idx] * (scale[idx] * g)[:, None], deck, over)
            npvs.append(npv * (1.0 + r_m) ** (-stagger_months * k))
            eurs.append(eur)
            names.append(f"{row['Group']} #{j + 1}")
            groups.append(row["Group"])
            k += 1
    empty = np.empty((n, 0))
    return {"names": names, "groups": groups, "npv": np.column_stack(npvs) if npvs else empty,
            "eur": np.column_stack(eurs) if eurs else empty, "problems": problems, "geo_factor": g}


def summarise(res, seed=0):
    """Portfolio views: this model's shared-driver total, the sum of the wells'
    own percentiles (fully correlated), and the total if wells were independent."""
    X = res["npv"]
    total = X.sum(axis=1)
    wells = agg.well_table({nm: X[:, j] for j, nm in enumerate(res["names"])})
    indep = agg.correlated_samples(X, 0.0, seed).sum(axis=1)
    return {"total": total, "model": agg.percentiles(total), "sum_of_wells": agg.arithmetic_sum(wells),
            "independent": agg.percentiles(indep), "wells": wells, "p_positive": float((total > 0).mean())}


def groups_table(res):
    rows = []
    for g in dict.fromkeys(res["groups"]):
        cols = [j for j, gg in enumerate(res["groups"]) if gg == g]
        p = agg.percentiles(res["npv"][:, cols].sum(axis=1))
        rows.append({"Group": g, "Wells": len(cols), **p, "P_positive": float((res["npv"][:, cols].sum(axis=1) > 0).mean())})
    return pd.DataFrame(rows)


def decompose(plan, fits, meta, deck, spec, **kw):
    """P90-to-P10 width of the portfolio NPV when only one driver varies at a time
    (the others held at base), against all drivers varying. Widths do not add up."""
    cases = [("All drivers", ()), ("Price only", ("costs", "geology", "analog")),
             ("Costs only", ("price", "geology", "analog")), ("Shared geology only", ("price", "costs", "analog")),
             ("Well-specific analog scatter only", ("price", "costs", "geology"))]
    rows = []
    for label, freeze in cases:
        t = run(plan, fits, meta, deck, spec, freeze=freeze, **kw)["npv"].sum(axis=1)
        p = agg.percentiles(t)
        rows.append({"Case": label, "P90": p["P90"], "P50": p["P50"], "P10": p["P10"], "Width_P10_minus_P90": p["P10"] - p["P90"],
                     "Std": float(np.std(t))})
    return pd.DataFrame(rows)


# END OF FILE: geoflux_pnpv.py