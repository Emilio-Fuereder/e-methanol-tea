"""Step 5: what does a tonne cost, how sure is that, is the fuel renewable, and who could pay for it?

  1. Levelised cost under each electricity rule       5. One-at-a-time sensitivities (tornado)
  2. The base case and its parts                      6. Monte Carlo over all inputs
  3. Cash flow, return and tax                        7. Steps to a cheaper plant
  4. Design choices inside the plant                  8. EU emissions test and footprint     9. Market comparison

About 20 s. If surrogate_runs.csv, part_load.csv or design_economics.csv is missing it is computed again (about 8 min).
"""
import json

import numpy as np
import pandas as pd

from common import CAPITAL, ECONOMICS as OUT
from emethanol.economics import (H2_LHV, PUMPS_FANS, PlantData, Supply, base_inputs, cash_flow, crf, irr, lcom, load_inputs, npv, power_tariff,
                                 price_for_zero_npv)
from emethanol.rfnbo import LHV, LIMIT, fueleu_value, ghg_balance, max_grid_intensity, zone_statistics
from emethanol.surrogate import FACTORS, Surrogate, sample

N_MC, SEED = 20000, 7
SPOT, HOURLY = "Spot power, no renewable claim", "Hourly matching"
CAVERN = 111.0                                          # EUR/kg H2 stored, as in step 4
MARKET = {"fossil_posted_eur_t": 875.0,                 # Methanex European posted contract price, Q4 2026
          "fossil_realised_eur_t": 510.0 / 1.106,       # Methanex average realised price, Q3 2026, USD 510/t
          "iea_europe_2030_low": 940.0 / 1.106, "iea_europe_2030_high": 2900.0 / 1.106,   # IEA GHR 2026, p. 115
          "literature_germany": 2169.0}                 # Energy Conversion and Management (2026), S0196890426003651


def plant_data():
    s = json.loads((CAPITAL / "capex_summary.json").read_text())["for_economics"]
    return PlantData(s["h2_kg"], s["co2_t"], s["loop_mwh"], s["synth_eur"], s["catalyst_t"], s["water_t"], s["o2_t"])


def supply(row):
    """Plant sizes and energy cost of one solved power case."""
    return Supply(f"{row.case} {row.year}", row.ely_mw, row.ely_full_load_h, row.store_t, row.syn_t_h, row.energy_eur_per_mwh / row.mean_price)


def cached(name, make):
    """Read a table of slow plant-model runs, or compute and save it."""
    f = OUT / name
    if not f.exists():
        make().to_csv(f, index=False)
    return pd.read_csv(f)


# ---------------------------------------------------------------- slow plant-model runs
def part_load():
    """Can the synthesis loop turn down as the power model assumes? Same tubes and pressure, less fresh gas."""
    from emethanol.process import Design, solve_loop
    d0, rows, rec = Design(), [], None
    for frac in (1.0, 0.8, 0.6, 0.4, 0.3, 0.2):
        lp = solve_loop(Design(load=d0.load * frac), rec0=rec)
        rec = lp["recycle"] * 0.8
        co2_in, co2_out = lp["inlet"][0], lp["outlet"][0]
        rows.append({"load": frac, "recycle_ratio": lp["recycle"].sum() / lp["fresh"].sum(), "co2_conversion_per_pass": 1 - co2_out / co2_in,
                     "T_max_C": lp["reactor"]["T_max"] - 273.15, "carbon_to_crude_methanol": (lp["liq"][2] + lp["purge"][2]) / lp["fresh"][0]})
    return pd.DataFrame(rows).round(4)


def design_economics(x0, S, pd_):
    """Each design is solved again, its equipment resized and repriced, and the change carried through to the cost of a
    tonne. The power supply stays as in the base case."""
    from emethanol.equipment import size_plant
    from emethanol.process import Design, plant
    from step3_capital_cost import capital

    def one(label, **changes):
        d = Design()
        for k, v in changes.items():
            setattr(d.tube if hasattr(d.tube, k) else d, k, v)
        p = plant(d)
        items, info = size_plant(d, p)
        _, turton, towler = capital(items, x0)
        surplus = info["steam_balance_MW"]["surplus"]
        boiler = max(0.0, -surplus) / p["t_per_h"] / 0.95             # MWh/t of heat made up by an electric boiler
        e = p["electricity_MWh_per_t"]
        y = {"h2_kg_per_t": p["h2_kg_per_t"], "co2_t_per_t": p["co2_t_per_t"], "loop_mwh_per_t": e["total"] - e["electrolysis"] + boiler}
        q = PlantData(pd_.h2_kg, pd_.co2_t, pd_.loop_mwh, 0.5e6 * (turton["total"] + towler["total"]), p["catalyst_t"], pd_.water_t, pd_.o2_t)
        return {"design": label, "h2_kg_per_t": y["h2_kg_per_t"], "co2_t_per_t": y["co2_t_per_t"], "recycle_ratio": p["recycle_ratio"],
                "T_max_C": p["reactor_T_max_C"], "carbon_efficiency": p["carbon_efficiency"], "steam_surplus_MW": surplus,
                "synthesis_plant_MEUR": q.synth_eur / 1e6, "lcom_eur_t": float(lcom(x0, S, q, yields=y))}

    t = pd.DataFrame([one("Base case")] + [one(f"Purge {100 * v:g}%", purge=v) for v in (0.0025, 0.005, 0.02)]
                     + [one(f"Coolant {v} C", T_cool=v + 273.15) for v in (235, 255)]
                     + [one(f"Catalyst activity {v}", eta=v) for v in (0.45, 0.95)]
                     + [one("Reaction heat +5.8% (Peng-Robinson)", heat_scale=1.058)])
    t["change_eur_t"] = t.lcom_eur_t - t.lcom_eur_t.iloc[0]
    return t.round(4)


def yield_model(pd_, x0):
    """Feedstock use as a function of the uncertain plant inputs: the surrogate, applied as a correction to the exact
    flowsheet result so that the base case is reproduced exactly."""
    sur = Surrogate(cached("surrogate_runs.csv", lambda: sample().round(6)))
    exact = {"h2_kg_per_t": pd_.h2_kg, "co2_t_per_t": pd_.co2_t, "loop_mwh_per_t": pd_.loop_mwh}
    ref = sur([[x0[k] for k in FACTORS]]).iloc[0]

    def yields(x):
        shape = np.broadcast(*[np.asarray(x[k], float) for k in FACTORS]).shape
        y = sur(np.column_stack([np.broadcast_to(np.asarray(x[k], float), shape or (1,)) for k in FACTORS]))
        out = {k: exact[k] * y[k].to_numpy() / ref[k] for k in exact}
        return out if shape else {k: float(v[0]) for k, v in out.items()}
    return yields, sur.max_error_pct


# ---------------------------------------------------------------- 1. electricity rules
def cost_by_rule(cases, x0, pd_):
    rows = []
    for r in cases.itertuples():
        x = {**x0, "store_eur_kg": CAVERN} if "cavern" in r.case else x0
        d = lcom(x, supply(r), pd_, detail=True)
        rows.append({"case": r.case, "year_shape": r.year, "lcom_eur_t": float(d["lcom"]), "electrolyser_MW": r.ely_mw, "full_load_h": r.ely_full_load_h,
                     "h2_store_t": r.store_t, "synthesis_t_h": r.syn_t_h, "solar_gwh": r.solar_gwh, "wind_gwh": r.wind_gwh, "bought_gwh": r.bought_gwh,
                     "sold_gwh": r.sold_gwh, "curtailed_gwh": r.curtailed_gwh, "energy_eur_mwh": r.energy_eur_per_mwh,
                     "delivered_eur_mwh": r.delivered_eur_per_mwh, "capex_MEUR": float(d["capex"]["Total"]) / 1e6})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(OUT / "lcom_by_case.csv", index=False)
    L = t.set_index(["case", "year_shape"]).lcom_eur_t
    names = {"spot": SPOT, "monthly": "Monthly matching", "hourly": HOURLY, "hourly_95": "Hourly matching, 95% RFNBO", "hourly_90": "Hourly matching, 90% RFNBO",
             "zone90": "Grid above 90% renewable", "hourly_cavern": "Hourly matching, salt cavern", "hourly_ppa_10pct_higher": "Hourly matching, PPA prices 10% higher"}
    rules = {k: L[(v, 2025)] for k, v in names.items()}
    years = sorted(t[t.case == HOURLY].year_shape)
    # The draft of 22 December 2026 would keep monthly matching to the end of 2034. For a plant that starts in 2030 the
    # saving lasts 5 of its 25 years. Upper bound: it assumes that the plant can be built for one rule and rebuilt for the other.
    share = crf(x0["wacc"], x0["life"]) / crf(x0["wacc"], 5)
    return {"rules": rules, "weather_years": {"hourly": {y: L[(HOURLY, y)] for y in years}, "premium_over_spot": {y: L[(HOURLY, y)] - L[(SPOT, y)] for y in years}},
            "draft_delay_to_2035": {"share_of_lifetime_value": share, "saving_eur_t_at_most": share * (rules["hourly"] - rules["monthly"])}}


# ---------------------------------------------------------------- 2. base case
def base_case(row, x0, S, pd_):
    B = lcom(x0, S, pd_, detail=True)
    L, part = float(B["lcom"]), {k: float(v) for k, v in B["parts"].items()}
    e_h2 = pd_.h2_kg * H2_LHV / x0["eff"] / 1000
    power = part["Electricity"] + part["Grid tariffs"]
    hydrogen = (e_h2 / float(B["mwh_per_t"]) * power + part["Electrolyser capital"] + part["Stack replacement"]
                + float(B["capex"]["Electrolyser"]) * (x0["ely_om"] + x0["insurance"]) / S.t_per_yr)
    keep = ("ely_mw", "ely_full_load_h", "store_t", "syn_t_h", "solar_gwh", "wind_gwh", "bought_gwh", "sold_gwh", "curtailed_gwh", "consumption_gwh",
            "delivered_eur_per_mwh", "energy_eur_per_mwh", "exempt_hours")
    return L, {"lcom_eur_t": L, "lcom_eur_GJ": L / 19.9, "parts_eur_t": part, "capex_MEUR": {k: float(v) / 1e6 for k, v in B["capex"].items()},
               "opex_MEUR_per_yr": float(B["opex_per_yr"]) / 1e6, "electrolyser_MW": float(B["ely_mw"]), "mwh_per_t": float(B["mwh_per_t"]),
               "stack_replacement_years": B["stack_years"], "stack_cost_MEUR": float(B["stack_cost"]) / 1e6, "electricity_share": power / L,
               "hydrogen_eur_kg": hydrogen / pd_.h2_kg, "hydrogen_share": hydrogen / L, "supply": {k: float(getattr(row, k)) for k in keep},
               # stacks lose efficiency as they age; the base case does not model it
               "if_stacks_average_3pct_more_power_eur_t": float(lcom({**x0, "eff": x0["eff"] / 1.03}, S, pd_)) - L}


# ---------------------------------------------------------------- 5. and 6. uncertainty
def tornado(raw, x0, S, pd_, yields):
    rows = []
    for k, r in raw.iterrows():
        lo, hi = (float(lcom({**x0, k: float(v)}, S, pd_, yields=yields({**x0, k: float(v)}))) for v in (r.low, r.high))
        rows.append({"key": k, "label": r.label, "unit": r.unit, "low": r.low, "base": r.base, "high": r.high, "lcom_low": lo, "lcom_high": hi, "swing": abs(hi - lo)})
    t = pd.DataFrame(rows).sort_values("swing", ascending=False)
    t.round(3).to_csv(OUT / "tornado.csv", index=False)
    return t


def monte_carlo(raw, cases, pd_, yields):
    """Every input drawn from a triangle between its low, base and high value, with one of six weather years."""
    rng = np.random.default_rng(SEED)
    X = {k: np.full(N_MC, r.base) if r.low == r.high else rng.triangular(r.low, min(max(r.base, r.low), r.high), r.high, N_MC) for k, r in raw.iterrows()}
    Y = yields(X)
    years = [supply(r) for r in cases[cases.case == HOURLY].itertuples()]
    pick, cost = rng.integers(0, len(years), N_MC), np.empty(N_MC)
    for i, s in enumerate(years):
        m = pick == i
        cost[m] = lcom({k: v[m] for k, v in X.items()}, s, pd_, yields={k: v[m] for k, v in Y.items()})
    # share of the variance that each input explains, from a linear fit
    keys = [k for k in raw.index if np.ptp(X[k]) > 0]
    Z = np.column_stack([np.ones(N_MC)] + [(X[k] - X[k].mean()) / X[k].std() for k in keys] + [(pick == i).astype(float) for i in range(1, len(years))])
    beta, *_ = np.linalg.lstsq(Z, cost, rcond=None)
    n = len(keys) + 1
    share = pd.Series(beta[1:n] ** 2 / cost.var(), index=keys)
    share["year_shape"] = np.var(Z[:, n:] @ beta[n:]) / cost.var()
    share = share.sort_values(ascending=False)
    label = {**raw.label.to_dict(), "year_shape": "Weather and price-shape year"}
    pd.DataFrame({"key": share.index, "label": [label[k] for k in share.index], "share_of_variance": share.values}).round(4).to_csv(OUT / "mc_variance_shares.csv", index=False)
    count, edges = np.histogram(cost, bins=60)
    pd.DataFrame({"lcom_from": edges[:-1], "lcom_to": edges[1:], "count": count}).round(2).to_csv(OUT / "mc_histogram.csv", index=False)
    return cost, {"draws": N_MC, **{f"P{p}": np.percentile(cost, p) for p in (5, 10, 25, 50, 75, 90, 95)}, "mean": cost.mean(), "sd": cost.std(),
                  "linear_fit_r2": 1 - (cost - Z @ beta).var() / cost.var(), "variance_shares_top": share.head(6).to_dict()}


# ---------------------------------------------------------------- 7. cheaper plant
def cost_down(x0, S, pd_):
    x, path = dict(x0), []
    for name, change in (("Base case", {}), ("Electrolyser at the 2030 cost, $1,700/kW", {"ely_capex_usd": 1700.0}), ("Efficiency 63% to 68%", {"eff": 0.68}),
                         ("Power at €55/MWh", {"power": 55.0}), ("Required return 6%", {"wacc": 0.06}), ("Oxygen sold at €40/t", {"o2_eur": 40.0})):
        x.update(change)
        v = float(lcom(x, S, pd_))
        path.append({"step": name, "lcom": v, "change": v - path[-1]["lcom"] if path else 0.0})
    pd.DataFrame(path).round(1).to_csv(OUT / "cost_down_path.csv", index=False)
    return path


# ---------------------------------------------------------------- 8. emissions
def emissions(row, x0, pd_):
    """The EU test (Delegated Regulation 2023/1185), and a wider footprint that also counts building wind and solar farms."""
    zone = zone_statistics()
    zone.round(4).to_csv(OUT / "zone_renewable_share.csv", index=False)
    grid = zone.set_index("year").g_per_kwh
    e_h2, aux = pd_.h2_kg * H2_LHV / x0["eff"] / 1000, pd_.loop_mwh + PUMPS_FANS
    test = {"Matched power": ghg_balance(aux, 0.0, grid[2025], pd_.co2_t), "Hourly matching, 90%": ghg_balance(aux, 0.1 * e_h2, grid[2025], pd_.co2_t),
            "All grid power, DK1 2025": ghg_balance(aux, e_h2, grid[2025], pd_.co2_t), "All grid power, DK1 2021": ghg_balance(aux, e_h2, grid[2021], pd_.co2_t)}
    m = test["Matched power"]
    other = sum(v for k, v in m["parts_g_per_mj"].items() if "grid power" not in k)
    solar = row.solar_gwh / (row.solar_gwh + row.wind_gwh)
    farms = e_h2 * (solar * 48 + (1 - solar) * 11)                 # kg CO2e/t; IPCC AR5 medians: solar 48, onshore wind 11 g/kWh
    grave = farms + m["total_g_per_mj"] * LHV / 1000
    fossil = 94.0 * LHV / 1000
    return m, fossil - grave, {
        "limit_g_per_mj": LIMIT, "cases": test, "verdict_matched": m["is_below_limit"], "dk1_2025_g_per_kwh": grid[2025],
        "max_grid_g_per_kwh": max_grid_intensity(e_h2 + aux + 0.123 * pd_.co2_t, other),
        "renewable_share": zone.set_index("year").renewable_share.to_dict(), "zone_g_per_mj": zone.set_index("year").g_per_mj.to_dict(),
        "footprint_kg_per_t": {"wind_and_solar_farms": farms, "supply_chain": grave - farms, "cradle_to_grave": grave,
                               "cradle_to_gate": grave - 44.0095 / 32.0419 * 1000, "fossil_comparator": fossil, "avoided": fossil - grave}}


def main():
    raw, x0, pd_ = load_inputs(), base_inputs(), plant_data()
    cases = pd.read_csv(OUT / "power_cases.csv")
    row = cases[(cases.case == HOURLY) & (cases.year == 2025)].iloc[0]
    S = supply(row)
    yields, fit_error = yield_model(pd_, x0)

    R = cost_by_rule(cases, x0, pd_)
    base, R["base"] = base_case(row, x0, S, pd_)

    flow = cash_flow(x0, S, pd_, base)
    flow.round(1).to_csv(OUT / "cash_flow_at_lcom.csv", index=False)
    prices = (875, 1200, 1500, 1800, 2200)
    R["cash_flow"] = {"npv_at_lcom_EUR": float(flow.pv.sum()), "price_for_zero_npv": price_for_zero_npv(x0, S, pd_), "price_with_22pct_tax": price_for_zero_npv(x0, S, pd_, tax=0.22),
                      "return_at_price": {str(p): irr(x0, S, pd_, p) for p in prices}, "npv_MEUR_at_price": {str(p): npv(x0, S, pd_, p) / 1e6 for p in prices}}
    total, parts = power_tariff(float(row.consumption_gwh), float(row.ely_mw) + 2)
    R["tariff_check"] = {"eur_per_mwh": total, **parts}

    R["part_load"] = cached("part_load.csv", part_load).to_dict("records")
    R["design_economics"] = cached("design_economics.csv", lambda: design_economics(x0, S, pd_)).to_dict("records")
    steam = json.loads((CAPITAL / "capex_summary.json").read_text())["sizing"]["steam_balance_MW"]["surplus"] * 3.6 / 5.25
    R["steam_credit"] = {"surplus_GJ_per_t": steam, "eur_per_t_at_10_eur_GJ": 10.0 * steam}

    t = tornado(raw, x0, S, pd_, yields)
    R["tornado_top5"] = t.head(5)[["key", "label", "lcom_low", "lcom_high", "swing"]].to_dict("records")
    R["catalyst_activity_swing"] = float(t.set_index("key").swing["eta"])
    cost, R["monte_carlo"] = monte_carlo(raw, cases, pd_, yields)
    R["surrogate_max_error_pct"] = fit_error
    R["cost_down_path"] = cost_down(x0, S, pd_)

    matched, avoided, R["rfnbo"] = emissions(row, x0, pd_)
    v30, v35 = (fueleu_value(matched["total_g_per_mj"], y) for y in (2030, 2035))
    slope = float(lcom({**x0, "power": x0["power"] + 1}, S, pd_)) - base
    posted, realised = MARKET["fossil_posted_eur_t"], MARKET["fossil_realised_eur_t"]
    R["monte_carlo"].update(prob_below_posted_fossil_price=float((cost < posted).mean()), prob_below_fueleu_ceiling_2030=float((cost < v30["ceiling"]).mean()))
    R["market"] = {**MARKET, "fueleu_2030": v30, "fueleu_2035": v35, "gap_to_posted": base - posted, "gap_to_realised": base - realised,
                   "abatement_cost_eur_tco2e_vs_posted": (base - posted) / avoided * 1000, "abatement_cost_eur_tco2e_vs_realised": (base - realised) / avoided * 1000,
                   "lcom_change_per_1_eur_mwh": slope, "power_price_for_posted_parity": x0["power"] - (base - posted) / slope}
    (OUT / "results.json").write_text(json.dumps(R, indent=2, default=float))
    m = R["monte_carlo"]
    print(f"step 5: EUR {base:,.0f} per tonne (P10-P90 {m['P10']:,.0f} to {m['P90']:,.0f}); hourly over monthly matching +{R['rules']['hourly'] - R['rules']['monthly']:.0f}")


if __name__ == "__main__":
    main()
