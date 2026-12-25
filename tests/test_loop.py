"""Converged recycle loop: tear-stream residual and element balances (about 15 s)."""
import numpy as np
import pytest

from emethanol.process import Design, solve_loop

ATOMS = np.array([[1, 0, 1, 0, 1], [0, 2, 4, 2, 0], [2, 0, 1, 1, 1]])


@pytest.fixture(scope="module")
def loop():
    return solve_loop(Design())


def test_tear_stream_converged(loop):
    assert loop["err"] < 1e-8


def test_reactor_conserves_elements(loop):
    r = loop["reactor"]
    assert np.allclose(ATOMS @ r["F_out"], ATOMS @ loop["inlet"], rtol=1e-8)


def test_loop_element_balance(loop):
    """Steady state: atoms in the fresh feed leave in the purge and the separator liquid."""
    out = loop["purge"] + loop["liq"]
    assert np.allclose(ATOMS @ out, ATOMS @ loop["fresh"], rtol=1e-6)


def test_reactor_stays_in_catalyst_window(loop):
    T_max = float(np.max(loop["reactor"]["T"])) - 273.15
    assert T_max < 270.0


def test_feedstock_use_matches_van_dal_bouallou(loop):
    """Van-Dal & Bouallou (2012), 78 bar loop, 1% purge: 1.48 t CO2 and 204 kg H2 per t methanol."""
    from emethanol.process import plant
    p = plant(Design(), loop)
    assert abs(p["co2_t_per_t"] / 1.48 - 1) < 0.01
    assert abs(p["h2_kg_per_t"] / 204.0 - 1) < 0.01
