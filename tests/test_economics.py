"""Levelised cost, cash flow, power model, RFNBO rules."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from emethanol.economics import PlantData, Supply, base_inputs, cash_flow, crf, irr, lcom, load_inputs, npv, power_tariff, price_for_zero_npv
from emethanol.power import Plant, capture_price, load_hourly, optimise, year_slice
from emethanol.rfnbo import LIMIT, fueleu_value, ghg_balance, max_grid_intensity, zone_statistics

ROOT = Path(__file__).resolve().parents[1]
S = Supply("test", 70.0, 6300.0, 8.0, 5.8, 0.84)
PD = PlantData(202.88, 1.4764, 0.2869, 38.76e6, 9.84, 5.19, 1.61)


def test_crf():
    assert abs(crf(0.08, 25) - 0.0936788) < 1e-6


def test_cash_flow_reproduces_the_levelised_cost():
    """Selling at the closed-form LCOM gives zero net present value in the year-by-year cash flow."""
    x = base_inputs()
    L = float(lcom(x, S, PD))
    assert abs(npv(x, S, PD, L)) < 1.0
    assert abs(price_for_zero_npv(x, S, PD) - L) < 1e-3
    assert abs(irr(x, S, PD, L) - x["wacc"]) < 1e-6


def test_tax_raises_the_required_price():
    x = base_inputs()
    assert price_for_zero_npv(x, S, PD, tax=0.22) > float(lcom(x, S, PD))


def test_cost_parts_add_up_and_respond_to_power():
    x = base_inputs()
    d = lcom(x, S, PD, detail=True)
    assert abs(sum(float(v) for v in d["parts"].values()) - float(d["lcom"])) < 1e-9
    up = float(lcom({**x, "power": x["power"] + 1}, S, PD)) - float(d["lcom"])
    assert abs(up / (float(d["mwh_per_t"]) * S.energy_ratio) - 1) < 0.02          # working capital adds about 1%


def test_vectorised_equals_scalar():
    x = base_inputs()
    v = lcom({**x, "power": np.array([60.0, 75.0, 90.0]), "wacc": np.array([0.06, 0.08, 0.10])}, S, PD)
    one = float(lcom({**x, "power": 90.0, "wacc": 0.10}, S, PD))
    assert v.shape == (3,) and abs(v[2] - one) < 1e-9


def test_inputs_table_is_ordered():
    t = load_inputs()
    assert ((t.low <= t.base) & (t.base <= t.high)).all() and t.source.str.len().min() > 5


def test_tariff():
    total, parts = power_tariff()
    assert abs(total - sum(parts.values())) < 1e-12 and abs(total - load_inputs().loc["tariff", "base"]) < 0.3


# ------------------------------------------------------------- power model on a small synthetic month
def _month():
    t = pd.date_range("2025-01-01", periods=336, freq="h")
    h = np.arange(336)
    return pd.DataFrame({"price_eur_mwh": 60 + 30 * np.sin(2 * np.pi * h / 24), "cf_solar": np.maximum(0, np.sin(2 * np.pi * (h - 6) / 24)), "cf_wind": 0.3 + 0.2 * np.sin(2 * np.pi * h / 90)}, index=t)


@pytest.fixture(scope="module")
def solved():
    m = _month()
    kw = dict(ppa_solar=capture_price(m.price_eur_mwh, m.cf_solar), ppa_wind=capture_price(m.price_eur_mwh, m.cf_wind))
    pl = Plant(c_ely=260e3 * 336 / 8760, c_syn=600e3 * 336 / 8760, c_store=240 * 336 / 8760)
    return pl, {r: optimise(m, pl, r, **kw) for r in ("spot", "monthly", "hourly")}


def test_stricter_rules_cost_more(solved):
    _, r = solved
    assert r["spot"]["cost_eur_per_t"] <= r["monthly"]["cost_eur_per_t"] + 1e-6 <= r["hourly"]["cost_eur_per_t"] + 2e-6


def test_hourly_rule_never_buys_and_hydrogen_balances(solved):
    pl, r = solved
    h = r["hourly"]["hourly"]
    assert h.buy.max() < 1e-6
    assert np.allclose(h.ely + h.sell, h.solar + h.wind, atol=1e-5)
    kg = h.ely * pl.kg_h2 / pl.mwh_h2 - h.syn * pl.kg_h2
    assert abs(kg.sum()) < 1e-3 and np.allclose(np.diff(h.level), kg.iloc[1:], atol=1e-3)


def test_monthly_rule_covers_the_month(solved):
    _, r = solved
    h = r["monthly"]["hourly"]
    assert h.buy.sum() <= h.sell.sum() + 1e-4


def test_curtailed_power_does_not_count_as_matched():
    """With half the hours worth nothing, power bought must be covered by surplus that is really sold."""
    m = _month()
    m.loc[m.index.hour < 12, "price_eur_mwh"] = 2.0
    kw = dict(ppa_solar=capture_price(m.price_eur_mwh, m.cf_solar), ppa_wind=capture_price(m.price_eur_mwh, m.cf_wind))
    h = optimise(m, Plant(c_ely=1e4, c_syn=2e4, c_store=9.0), "monthly", **kw)["hourly"]
    assert h.buy.sum() <= h.sell[h.price > 5.0].sum() + 1e-3


def test_hourly_data_are_complete():
    h = load_hourly()
    for y in (2021, 2022, 2023, 2024, 2025, 2026):
        assert len(year_slice(h, y)) == 8760


# ------------------------------------------------------------- RFNBO and FuelEU
def test_ghg_limit_and_breakeven_grid():
    assert abs(LIMIT - 28.2) < 1e-9
    other = ghg_balance(0, 0, 0.0, 1.476)["total_g_per_mj"]
    g = max_grid_intensity(11.07 + 0.123 * 1.476, other)
    assert abs(ghg_balance(0.334, 10.736, g, 1.476)["total_g_per_mj"] - LIMIT) < 1e-6


def test_zone_share_rises_but_stays_below_90():
    z = zone_statistics().set_index("year").renewable_share
    assert z.loc[2026] > z.loc[2021] and z.max() < 0.90


def test_rfnbo_multiplier_ends_in_2033():
    assert fueleu_value(4.0, 2033)["avoided_penalty"] > 1.9 * fueleu_value(4.0, 2034)["avoided_penalty"]


@pytest.mark.skipif(not (ROOT / "output/4_economics/results.json").exists(), reason="step 5 has not been run")
def test_saved_base_case_can_be_reproduced():
    r = json.loads((ROOT / "output/4_economics/results.json").read_text())
    s3 = json.loads((ROOT / "output/3_capital_cost/capex_summary.json").read_text())["for_economics"]
    u = r["base"]["supply"]
    s = Supply("base", u["ely_mw"], u["ely_full_load_h"], u["store_t"], u["syn_t_h"], u["energy_eur_per_mwh"] / 75.0)
    p = PlantData(s3["h2_kg"], s3["co2_t"], s3["loop_mwh"], s3["synth_eur"], s3["catalyst_t"], s3["water_t"], s3["o2_t"])
    assert abs(float(lcom(base_inputs(), s, p)) / r["base"]["lcom_eur_t"] - 1) < 1e-4
