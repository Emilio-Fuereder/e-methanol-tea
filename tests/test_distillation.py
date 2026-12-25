"""NRTL methanol-water VLE vs measured data at 1 atm (Gmehling & Onken 1977, DECHEMA, 25 points)."""
import numpy as np

from emethanol import checks
from emethanol.distillation import bubble, design_column


def test_nrtl_reproduces_measured_vle():
    r = checks.vle_vs_data()
    assert r["n"] == 25
    assert r["mean_abs_dy"] < 0.01
    assert r["max_abs_dy"] < 0.02
    assert r["mean_abs_dT_K"] < 0.5


def test_no_azeotrope_and_pure_boiling_points():
    for x in np.linspace(0.02, 0.98, 25):
        assert bubble(x, 1.01325)[1] > x
    assert abs(bubble(1e-9, 1.01325)[0] - 373.12) < 0.3    # water
    assert abs(bubble(1 - 1e-9, 1.01325)[0] - 337.7) < 0.5  # methanol 64.5-64.7 C


def test_column_mass_balance():
    c = design_column(100.0, 0.5, 0.997, 0.0002)
    assert abs(c["D"] + c["B"] - 100.0) < 1e-9
    assert abs(c["D"] * 0.997 + c["B"] * 0.0002 - 50.0) < 1e-9
    assert c["R"] > c["R_min"]
