"""GeoFlux frac versus mine: separation between hydraulic-fracture seismicity and
underground workings, with explicit coordinate handling and location error.

IMPORTANT LIMITS: a microseismic cloud marks where rock broke and was detected, not
how far fluid or fractures travelled. Fluid can move farther aseismically, and events
can be triggered on faults well beyond the stimulated volume. Clearances here are
screening numbers for the mine's rock engineers, not a compliance statement.
"""
import numpy as np
import pandas as pd

import geoflux_frac as frac
import geoflux_mine as mine


def to_elevation(df, convention, surface_elev=0.0):
    """Return a copy with Z as elevation (positive up). convention 'depth' means Z
    is depth below surface (positive down): elevation = surface_elev - Z."""
    out = df.copy()
    if convention == "depth":
        out["Z"] = surface_elev - out["Z"]
    return out


def shift(df, dx=0.0, dy=0.0, dz=0.0):
    out = df.copy()
    out["X"], out["Y"], out["Z"] = out["X"] + dx, out["Y"] + dy, out["Z"] + dz
    return out


def bbox_gap(a, b):
    """Smallest separation (m) between the bounding boxes of two point sets; 0 when
    they overlap. A large value usually means different coordinate systems."""
    lo1, hi1 = a[["X", "Y", "Z"]].min().to_numpy(), a[["X", "Y", "Z"]].max().to_numpy()
    lo2, hi2 = b[["X", "Y", "Z"]].min().to_numpy(), b[["X", "Y", "Z"]].max().to_numpy()
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo1 - hi2, lo2 - hi1))))


def events_with_clearance(cat, workings, k_sigma=2.0):
    """Adds Dist_to_working_m, Nearest_working and Clearance_m (distance minus
    k_sigma times the event's location error, when known)."""
    dist, name = mine.distance_to_workings(cat, workings)
    d = cat.assign(Dist_to_working_m=dist, Nearest_working=name)
    err = d["Loc_Error_m"].fillna(0.0) if "Loc_Error_m" in d else 0.0
    d["Clearance_m"] = d["Dist_to_working_m"] - k_sigma * err
    return d


def stage_clearance(d, alert_m=100.0, caution_m=200.0, amber_mag=1.0):
    """Per-stage separation summary from events_with_clearance output.
    Red: an event's clearance is zero or negative (its location error reaches a working).
    Amber: an event within the alert distance, or an event at or above amber_mag within the caution distance."""
    col = "Stage" if "Stage" in d else None
    rows = []
    for stg, g in (d.groupby(col, sort=False) if col else [("All", d)]):
        g = g.copy()
        closest = g.loc[g["Clearance_m"].idxmin()]
        big = g[(g["Magnitude"] >= amber_mag) & (g["Dist_to_working_m"] <= caution_m)]
        n_alert = int((g["Dist_to_working_m"] <= alert_m).sum())
        if closest["Clearance_m"] <= 0:
            status, why = "Red", "an event's location error reaches a working"
        elif closest["Dist_to_working_m"] <= alert_m or len(big):
            status = "Amber"
            why = (f"{n_alert} event(s) within {alert_m:g} m" if n_alert else "") + \
                  ("; " if n_alert and len(big) else "") + (f"{len(big)} event(s) at M{amber_mag:g}+ within {caution_m:g} m" if len(big) else "")
        else:
            status, why = "Green", ""
        rows.append({"Stage": stg if stg != "" else "unassigned", "Events": len(g),
                     "Closest_m": float(g["Dist_to_working_m"].min()), "P5_m": float(g["Dist_to_working_m"].quantile(0.05)),
                     "Median_m": float(g["Dist_to_working_m"].median()), "Min_clearance_m": float(closest["Clearance_m"]),
                     f"Within_{alert_m:g}m": n_alert, "Largest_M_near": float(big["Magnitude"].max()) if len(big) else np.nan,
                     "Nearest_working": closest["Nearest_working"], "Status": status, "Why": why})
    return pd.DataFrame(rows)


def envelope_from_events(d, q=95.0):
    """Observed stimulated-cloud half-extents per stage (X, Y, Z): the q-th
    percentile of the offsets from the stage's median event position."""
    rows = []
    for stg, g in (d.groupby("Stage", sort=False) if "Stage" in d else [("All", d)]):
        if stg == "" or len(g) < 10:
            continue
        rows.append({"Stage": stg, "Events": len(g), **{f"Half_{a}": float(np.percentile(np.abs(g[a] - g[a].median()), q))
                                                        for a in ["X", "Y", "Z"]}})
    return pd.DataFrame(rows)


def points_along(poly, n):
    """n points evenly spaced by arc length along a polyline (first Name only)."""
    V = poly[poly["Name"] == poly["Name"].iloc[0]][["X", "Y", "Z"]].to_numpy(dtype=float)
    seg = np.linalg.norm(np.diff(V, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = (np.arange(n) + 0.5) / n * s[-1]
    return np.column_stack([np.interp(t, s, V[:, i]) for i in range(3)])


def planned_screen(well, workings, n_stages, envelope, safety=1.5, step=5.0):
    """Screen planned stage positions against workings. envelope = (a, b, c): the
    expected half-extents in X, Y, Z (m). The clearance ratio is the normalised
    distance from the stage to the nearest working point: below 1 the expected
    cloud itself reaches the working. Red if the ratio is below `safety`,
    Amber below 1.5 x safety, else Green."""
    a, b, c = envelope
    pts = points_along(well, n_stages)
    pieces = []
    for nm, g in workings.groupby("Name", sort=False):
        w = frac.densify(g.assign(Name=nm), step).to_numpy()
        pieces.append((nm, w))
    rows = []
    for i, p in enumerate(pts):
        best = (np.inf, None, np.inf)
        for nm, w in pieces:
            v = w - p
            s = np.sqrt((v[:, 0] / a) ** 2 + (v[:, 1] / b) ** 2 + (v[:, 2] / c) ** 2)
            j = int(np.argmin(s))
            if s[j] < best[0]:
                best = (float(s[j]), nm, float(np.linalg.norm(v[j])))
        ratio, nm, dist = best
        rows.append({"Stage": i + 1, "X": p[0], "Y": p[1], "Z": p[2], "Nearest_working": nm, "Distance_m": dist,
                     "Clearance_ratio": ratio, "Status": "Red" if ratio < safety else "Amber" if ratio < 1.5 * safety else "Green"})
    return pd.DataFrame(rows)


# END OF FILE: geoflux_fm.py