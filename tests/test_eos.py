"""Peng-Robinson: our code vs the thermo library (same model) and vs CoolProp reference equations."""
import CoolProp.CoolProp as CP
import numpy as np
import pytest

from emethanol import checks
from emethanol.components import IDX
from emethanol.eos import PengRobinson


def test_mixture_fugacities_match_thermo_library():
    assert checks.eos_vs_thermo()["max_abs_lnphi_diff"] < 1e-5


@pytest.mark.parametrize("fluid,name,T,P_bar,tol", [
    ("CO2", "CO2", 523.15, 78.0, 0.01),
    ("CO2", "CO2", 313.15, 50.0, 0.03),      # near-critical: PR is ~2% off the Span-Wagner reference
    ("Hydrogen", "H2", 523.15, 78.0, 0.02),
])
def test_pure_fugacity_coefficients_close_to_reference_eos(fluid, name, T, P_bar, tol):
    y = np.zeros(5)
    y[IDX[name]] = 1.0
    phi_pr = np.exp(PengRobinson().lnphi(T, P_bar * 1e5, y, "V")[IDX[name]])
    st = CP.AbstractState("HEOS", fluid)
    st.update(CP.PT_INPUTS, P_bar * 1e5, T)
    assert abs(phi_pr / st.fugacity_coefficient(0) - 1) < tol


def test_ideal_gas_limit():
    y = np.array([0.25, 0.75, 0, 0, 0])
    z, _, _ = PengRobinson().Z(523.15, 1e3, y)       # 0.01 bar
    assert abs(z - 1) < 1e-4
