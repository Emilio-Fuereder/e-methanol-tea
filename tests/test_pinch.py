"""Pinch problem table vs the textbook four-stream example (Linnhoff et al. 1982; Kemp 2007)."""
from emethanol import checks
from emethanol.pinch import problem_table


def test_kemp_four_stream_example():
    r = checks.pinch_kemp()
    assert abs(r["Q_hot_min_kW"] - 20.0) < 1e-9
    assert abs(r["Q_cold_min_kW"] - 60.0) < 1e-9
    assert abs(r["T_pinch_shifted_C"] - 85.0) < 1e-9


def test_first_law_closes():
    hot = {"h": [(200.0, 50.0, 300.0)]}
    cold = {"c": [(30.0, 150.0, 240.0)]}
    r = problem_table(hot, cold, 10.0)
    assert abs((r["Q_cold_min"] - r["Q_hot_min"]) - (300.0 - 240.0)) < 1e-9


def test_no_heat_recovery_possible():
    hot = {"h": [(60.0, 40.0, 100.0)]}
    cold = {"c": [(100.0, 150.0, 80.0)]}
    r = problem_table(hot, cold, 10.0)
    assert abs(r["Q_hot_min"] - 80.0) < 1e-9 and abs(r["Q_cold_min"] - 100.0) < 1e-9
