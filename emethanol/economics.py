"""Operating cost, levelised cost of methanol (LCOM) and discounted cash flow.

Everything is in real 2026 euros. Capital is spent in two equal parts, at the start of year 0 and of year 1;
output, costs and revenue fall at the end of years 1..n. Stacks are replaced at the end of the year in which
they reach their life. The same conventions are used in lcom() (closed form, vectorised, used by the tornado
chart and the Monte Carlo) and cash_flow() (year by year), so the two must agree; a test checks it.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H2_LHV = 33.33                  # kWh/kg
MEOH_LHV = 19.9                 # GJ/t
WC_DAYS = 45                    # working capital, days of operating cost
CONSTRUCTION = (0.5, 0.5)
PUMPS_FANS = 0.047              # MWh/t, from the equipment list


def load_inputs():
    return pd.read_csv(ROOT / "data" / "manual" / "inputs.csv").set_index("key")


def base_inputs():
    return load_inputs()["base"].astype(float).to_dict()


def crf(i, n):
    return i * (1 + i) ** n / ((1 + i) ** n - 1)


def power_tariff(gwh=465.0, mw=66.0, dkk_per_eur=7.4746):
    """Energinet tariffs for a consumer on the 132/150 kV grid in 2027 (DatahubPricelist, energidataservice.dk).
    DKK/MWh: grid 51.0; grid losses 14.3 (2026 average); system 49.0 on the first 100 GWh and 4.9 above;
    capacity charge 59,187 DKK per MW and year. Returns EUR/MWh and the parts."""
    grid, loss = 51.0, 14.28
    system = (49.0 * min(gwh, 100) + 4.9 * max(gwh - 100, 0)) / gwh
    capacity = 59187.0 * mw / (gwh * 1000)
    parts = {"grid": grid / dkk_per_eur, "losses": loss / dkk_per_eur, "system": system / dkk_per_eur, "capacity": capacity / dkk_per_eur}
    return sum(parts.values()), parts


@dataclass
class Supply:
    """Plant sizes and power cost that come out of the power optimisation (emethanol/power.py)."""
    name: str
    ely_mw: float               # at the base electrolyser efficiency
    full_load_h: float
    store_t: float
    syn_t_h: float
    energy_ratio: float         # cost of energy before tariffs / average spot price
    t_per_yr: float = 42000.0


@dataclass
class PlantData:
    """Flowsheet and equipment results used here."""
    h2_kg: float
    co2_t: float
    loop_mwh: float
    synth_eur: float            # installed synthesis plant at 5.25 t/h, base estimate, EUR
    catalyst_t: float
    water_t: float              # demineralised plus cooling make-up, t per t methanol
    o2_t: float
    syn_ref_t_h: float = 5.25
    scale_exp: float = 0.65


def lcom(x, s: Supply, pd_: PlantData, yields=None, detail=False):
    """Levelised cost in EUR/t. x: dict of inputs (scalars or equal-length arrays). yields: optional dict with
    h2_kg_per_t, co2_t_per_t, loop_mwh_per_t from the surrogate."""
    y = yields if yields is not None else {"h2_kg_per_t": pd_.h2_kg, "co2_t_per_t": pd_.co2_t, "loop_mwh_per_t": pd_.loop_mwh}
    g = lambda k: np.asarray(x[k], float)
    Q, w, n = s.t_per_yr, g("wacc"), np.round(g("life"))
    base_eff = 0.63
    e_h2 = np.asarray(y["h2_kg_per_t"], float) * H2_LHV / g("eff") / 1000
    e_tot = e_h2 + np.asarray(y["loop_mwh_per_t"], float) + PUMPS_FANS
    mw = s.ely_mw * (base_eff / g("eff")) * np.asarray(y["h2_kg_per_t"], float) / pd_.h2_kg
    # capital
    ely = mw * 1e3 * g("ely_capex_usd") / g("fx")
    syn = pd_.synth_eur * g("synth_factor") * (g("location") / 1.15) * (g("cepci") / 887.0) * (1.106 / g("fx")) * (s.syn_t_h / pd_.syn_ref_t_h) ** pd_.scale_exp
    sto = s.store_t * 1e3 * g("store_eur_kg")
    cat = pd_.catalyst_t * 1e3 * g("cat_eur_kg")
    plant = ely + syn + sto + cat
    own = plant * g("owners")
    capex = plant + own
    pv_capex = capex * (CONSTRUCTION[0] * (1 + w) + CONSTRUCTION[1])
    a = crf(w, n)
    # stacks
    stack = mw * 1e3 * g("stack_eur")
    interval = g("stack_life") / s.full_load_h
    pv_stack = np.zeros(np.broadcast(w, n, interval, stack).shape)
    for k in range(1, 12):
        t = np.ceil(k * interval - 1e-9)
        pv_stack = pv_stack + np.where(t < n, stack / (1 + w) ** t, 0.0)
    # yearly costs
    energy = Q * e_tot * g("power") * s.energy_ratio
    tariffs = Q * e_tot * g("tariff")
    co2 = Q * np.asarray(y["co2_t_per_t"], float) * g("co2_eur")
    fixed = ely * g("ely_om") + (syn + sto) * g("syn_om") + (ely + syn + sto) * g("insurance") + g("staff") * g("wage")
    other = Q * pd_.water_t * g("water_eur") + cat / g("cat_life")
    credit = -Q * pd_.o2_t * g("o2_eur")
    opex = energy + tariffs + co2 + fixed + other + credit
    wc = opex * WC_DAYS / 365 * w
    parts = {"Electricity": energy / Q, "Grid tariffs": tariffs / Q, "CO2": co2 / Q, "Electrolyser capital": pv_capex * a / Q * ely / plant,
             "Stack replacement": pv_stack * a / Q, "Synthesis plant capital": pv_capex * a / Q * (syn + cat) / plant, "H2 storage capital": pv_capex * a / Q * sto / plant,
             "Fixed operating cost": fixed / Q, "Water, catalyst, working capital": (other + wc) / Q, "Oxygen credit": credit / Q}
    total = sum(parts.values())
    if not detail:
        return total
    return {"lcom": total, "parts": parts, "capex": {"Electrolyser": ely, "Synthesis plant": syn, "H2 storage": sto, "First catalyst charge": cat, "Owner's costs": own, "Total": capex},
            "opex_per_yr": opex, "stack_cost": stack, "stack_years": [float(np.ceil(k * interval - 1e-9)) for k in range(1, 12) if np.ceil(k * interval - 1e-9) < n],
            "ely_mw": mw, "mwh_per_t": e_tot, "wc": opex * WC_DAYS / 365}


def cash_flow(x, s: Supply, pd_: PlantData, price, tax=0.0, depreciation=0.25):
    """Yearly cash flow table at a given methanol price. Tax with declining-balance depreciation (25% a year,
    the Danish rate for operating equipment); losses are carried forward."""
    d = lcom(x, s, pd_, detail=True)
    n = int(round(x["life"]))
    Q = s.t_per_yr
    cap = float(d["capex"]["Total"])
    rows, book, loss = [], 0.0, 0.0
    for t in range(-1, n + 1):
        capex = cap * CONSTRUCTION[t + 1] if t <= 0 else (float(d["stack_cost"]) if t in d["stack_years"] else 0.0)
        book += capex
        rev = price * Q if t >= 1 else 0.0
        op = float(d["opex_per_yr"]) if t >= 1 else 0.0
        wc = -float(d["wc"]) if t == 0 else (float(d["wc"]) if t == n else 0.0)
        dep = depreciation * book if t >= 1 else 0.0
        if t == n:
            dep = book
        book -= dep
        profit = rev - op - dep
        used = min(max(profit, 0.0), loss)
        loss = loss - used + max(-profit, 0.0)
        tx = tax * (max(profit, 0.0) - used)
        rows.append({"year": t, "capex": -capex, "revenue": rev, "opex": -op, "working_capital": wc, "tax": -tx, "net": -capex + rev - op + wc - tx})
    f = pd.DataFrame(rows)
    f["discount_factor"] = (1 + x["wacc"]) ** -f["year"].astype(float)
    f["pv"] = f["net"] * f["discount_factor"]
    return f


def npv(x, s, pd_, price, tax=0.0):
    return float(cash_flow(x, s, pd_, price, tax)["pv"].sum())


def price_for_zero_npv(x, s, pd_, tax=0.0):
    from scipy.optimize import brentq
    return brentq(lambda p: npv(x, s, pd_, p, tax), 100, 10000)


def irr(x, s, pd_, price, tax=0.0):
    from scipy.optimize import brentq
    net = cash_flow(x, s, pd_, price, tax)["net"].to_numpy()
    f = lambda r: float((net * (1 + r) ** -np.arange(len(net), dtype=float)).sum())
    try:
        return brentq(f, -0.15, 1.0)          # below -15% a year the plant never earns its cost back: None
    except ValueError:
        return None
