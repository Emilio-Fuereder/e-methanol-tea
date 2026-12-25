"""Cost correlations, exchanger sizing and the equipment list."""
import numpy as np
import pytest

from emethanol.costing import fp_exchanger, fp_vessel, towler_cost, turton_c0
from emethanol.equipment import lmtd, shell_mass, size_plant, zone_area
from emethanol.process import Design, plant


def test_turton_floating_head_exchanger():
    """Turton et al.: a 100 m2 floating-head exchanger costs about $25,000 at CEPCI 397."""
    c, ok = turton_c0("hx_float", 100.0)
    assert ok and abs(c / 25000 - 1) < 0.03


def test_out_of_range_uses_six_tenths_rule():
    edge, _ = turton_c0("compressor", 450.0)
    c, ok = turton_c0("compressor", 225.0)
    assert not ok and abs(c / edge - 0.5 ** 0.6) < 1e-12


def test_pressure_factors():
    assert fp_exchanger(3.0) == 1.0
    assert 1.2 < fp_exchanger(77.0) < 1.4
    assert fp_vessel(1.0, 1.0) == 1.0 and fp_vessel(75.0, 1.15) > 7


def test_towler_exchanger():
    assert abs(towler_cost("hx", 100.0) - (28000 + 54 * 100 ** 1.2)) < 1e-9


def test_lmtd_and_zone_area_agree_for_linear_profiles():
    A, dT = zone_area((np.array([0, 5.0]), np.array([80.0, 180.0])), (np.array([0, 5.0]), np.array([30.0, 110.0])), 400.0)
    assert abs(A / (5e6 / 400.0 / lmtd(180, 80, 30, 110)) - 1) < 1e-4 and abs(dT - 50.0) < 1e-9


def test_temperature_cross_is_refused():
    with pytest.raises(ValueError):
        lmtd(100, 60, 70, 90)


def test_shell_mass_grows_with_pressure():
    assert shell_mass(1.2, 4.0, 75.0) > 3 * shell_mass(1.2, 4.0, 3.0)


@pytest.fixture(scope="module")
def sized():
    d = Design()
    p = plant(d)
    return d, p, *size_plant(d, p)


def test_heat_exchanger_network_is_feasible(sized):
    _, _, _, info = sized
    assert info["fehe_min_approach_K"] > 10.0
    sb = info["steam_balance_MW"]
    assert sb["surplus"] > 0 and abs(sb["reactor_steam"] + sb["fuel_gas_boiler"] - sb["reboiler"] - sb["surplus"]) < 1e-9


def test_effluent_heat_is_conserved(sized):
    """Feed preheat + column feed preheat + cooler duty = heat released by the reactor effluent."""
    from emethanol.heat import heat_streams
    d, p, items, info = sized
    hot, cold = heat_streams(d, p)
    total = sum(s[2] for s in hot["Reactor effluent (to 40 C)"])
    used = sum(s[2] for s in cold["Reactor feed (40 to 225 C)"])
    assert total > used and abs((total - used) / (p["t_per_h"] / 3.6) - p["heat_GJ_per_t"]["trim_cooler"]) < 0.03
