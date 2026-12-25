"""Chemical equilibrium: element balances, agreement with Cantera's Gibbs minimisation, physical trends."""
import numpy as np

from emethanol import checks
from emethanol import equilibrium as eq

ATOMS = np.array([[1, 0, 1, 0, 1],      # C   (CO2, H2, CH3OH, H2O, CO)
                  [0, 2, 4, 2, 0],      # H
                  [2, 0, 1, 1, 1]])     # O
FEED = np.array([1.0, 3.0, 0.0, 0.0, 0.0])


def test_matches_cantera_gibbs_minimisation():
    assert checks.equilibrium_vs_cantera()["max_abs_dy"] < 1e-8


def test_elements_conserved():
    r = eq.solve(523.15, 78.0, FEED, real_gas=True)
    assert np.allclose(ATOMS @ r["moles"], ATOMS @ FEED, rtol=0, atol=1e-10)
    assert np.all(r["moles"] > 0)


def test_real_gas_raises_yield_at_78_bar():
    ideal = eq.solve(523.15, 78.0, FEED, real_gas=False)["methanol_yield"]
    real = eq.solve(523.15, 78.0, FEED, real_gas=True)["methanol_yield"]
    assert real > ideal + 0.02


def test_le_chatelier_trends():
    y = lambda T, P: eq.solve(T, P, FEED, real_gas=False)["methanol_yield"]
    assert y(523.15, 100.0) > y(523.15, 50.0)        # fewer moles of gas on the product side
    assert y(493.15, 78.0) > y(553.15, 78.0)         # methanol synthesis is exothermic


def test_three_k_sources_agree_on_direction():
    for src in ("graaf", "formation", "cantera"):
        r = eq.solve(523.15, 78.0, FEED, K_source=src, real_gas=False)
        assert 0.15 < r["methanol_yield"] < 0.35
