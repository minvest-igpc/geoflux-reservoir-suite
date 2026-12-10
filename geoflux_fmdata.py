"""GeoFlux frac-versus-mine demo: the synthetic frac pad with an invented mine nearby.

The frac data uses depth below surface (positive down); the mine plan uses elevation
(positive up) with a surface elevation of 1,500 m, to exercise the conversion.
"""
import pandas as pd

import geoflux_demo as demo

SURFACE_ELEV = 1500.0


def make_demo_mine():
    z = lambda depth: SURFACE_ELEV - depth  # noqa: E731
    return pd.DataFrame([("Stope B", 1050.0, 190.0, z(2520.0)), ("Stope B", 1250.0, 170.0, z(2520.0)),
                         ("Haulage drive", 800.0, 400.0, z(2450.0)), ("Haulage drive", 1500.0, 400.0, z(2450.0))],
                        columns=["Name", "X", "Y", "Z"])


def make_demo():
    """Returns (events, stages, wellbore, fault, mine workings)."""
    cat, stages, well, fault, _truth = demo.make_synthetic_frac()
    return cat, stages, well, fault, make_demo_mine()


# END OF FILE: geoflux_fmdata.py