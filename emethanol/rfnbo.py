"""Greenhouse-gas balance under Delegated Regulation (EU) 2023/1185, renewable share of the bidding zone
under Delegated Regulation (EU) 2023/1184, and the value of the fuel under FuelEU Maritime."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
COMPARATOR = 94.0                      # g CO2e/MJ
LIMIT = 0.3 * COMPARATOR               # 28.2: at least 70% saving
LHV = 19900.0                          # MJ per t methanol
RENEWABLE = {"BioGas": 1.0, "Straw": 1.0, "Wood": 1.0, "Hydro": 1.0, "Solar": 1.0, "WindOffshore": 1.0, "WindOnshore": 1.0,
             "Waste": 0.55}            # 55% biogenic share of municipal waste: ASSUMPTION
UPSTREAM = 1.15                        # fuel supply emissions on top of combustion: ASSUMPTION


def zone_statistics():
    """Per year: renewable generation / (generation + imports - exports), as in Art. 4(1) of 2023/1184, and the
    emission intensity of generation in the zone. Gross consumption stands for generation + imports - exports."""
    mix = pd.read_csv(DATA / "dk1_generation_mix.csv")
    h = pd.read_csv(DATA / "dk1_hourly.csv.gz", parse_dates=["time_utc"]).set_index("time_utc")
    h = h[h.index < "2026-12-11"]
    cons = h.consumption_mwh.groupby(h.index.year).sum()
    rows = []
    for y, g in mix.groupby("year"):
        g = g.set_index("ProductionType")
        res = sum(g.mwh.get(k, 0.0) * v for k, v in RENEWABLE.items())
        ghg = (g.co2_t + g.ch4_co2e_t + g.n2o_co2e_t).sum()
        gkwh = 1000 * ghg / g.mwh.sum() * UPSTREAM
        rows.append({"year": y, "renewable_twh": res / 1e6, "consumption_twh": cons[y] / 1e6, "renewable_share": res / cons[y],
                     "share_of_generation": res / g.mwh.sum(), "g_per_kwh": gkwh, "g_per_mj": gkwh / 3.6})
    return pd.DataFrame(rows)


def ghg_balance(mwh_aux, mwh_unmatched, grid_g_kwh, co2_t, co2_km=50.0, product_km=300.0):
    """g CO2e per MJ of methanol. Matched renewable electricity counts as zero. The biogenic CO2 bound in the fuel
    is credited (e_ex-use) and released again when the fuel burns (e_u), so the two cancel."""
    truck = 0.10                       # kg CO2e per t km, 40 t lorry incl. empty return: ASSUMPTION
    parts = {"Compressors, pumps, fans (grid power)": mwh_aux * grid_g_kwh * 1000,
             "Unmatched electrolyser power": mwh_unmatched * grid_g_kwh * 1000,
             "CO2 purification (0.123 MWh/t CO2, grid power)": 0.123 * co2_t * grid_g_kwh * 1000,
             "CO2 delivery by road": co2_t * co2_km * truck * 1000,
             "Water, chemicals, catalyst": 0.5 * LHV,
             "Methanol delivery by road": product_km * truck * 1000}
    parts = {k: v / LHV for k, v in parts.items()}
    total = sum(parts.values())
    return {"parts_g_per_mj": parts, "total_g_per_mj": total, "saving": 1 - total / COMPARATOR, "is_below_limit": total <= LIMIT}


def max_grid_intensity(mwh_total, other_g_per_mj):
    """Highest grid intensity (g/kWh) at which a plant run wholly on grid power still saves 70%."""
    return (LIMIT - other_g_per_mj) * LHV / (mwh_total * 1000)


def fueleu_value(e_fuel, year=2030, eua=84.0, vlsfo_eur_t=500.0):
    """Most a shipowner could pay for one tonne of methanol instead of burning fossil fuel and paying the FuelEU
    penalty in full (EUR/t). Penalty: compliance balance / (91.4 x 41,000 MJ) x EUR 2,400 (Regulation 2023/1805,
    Annex IV). RFNBOs count twice until the end of 2033."""
    fossil = 91.4                      # g CO2e/MJ well to wake, low-sulphur fuel oil
    credit_g_mj = (2 * fossil - e_fuel) if year <= 2033 else (fossil - e_fuel)
    penalty = credit_g_mj * LHV / (fossil * 41000.0) * 2400.0
    t_vlsfo = LHV / 41000.0
    ets = t_vlsfo * 3.151 * eua
    fuel = t_vlsfo * vlsfo_eur_t
    return {"avoided_penalty": penalty, "avoided_ets": ets, "fuel_replaced": fuel, "ceiling": penalty + ets + fuel}
