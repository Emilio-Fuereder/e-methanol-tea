"""Step 2: simulate the plant. Flowsheet, stream table, design studies, heat integration and validation (about 90 s)."""
import copy
import json

import numpy as np
import pandas as pd

from common import FLOWSHEET as OUT
from emethanol import checks
from emethanol.components import IDX, MW, NAMES
from emethanol.heat import heat_streams
from emethanol.pinch import composite, problem_table
from emethanol.process import Design, plant, solve_loop

C, H, M, W, CO = (IDX[s] for s in ["CO2", "H2", "CH3OH", "H2O", "CO"])


def run(d, rec0=None):
    lp = solve_loop(d, rec0=rec0)
    return plant(d, lp), lp


def kpis(p, label=""):
    e = p["electricity_MWh_per_t"]
    return {"case": label, "tubes": round(p["n_tubes"]), "catalyst_t": p["catalyst_t"], "GHSV_per_h": p["GHSV_per_h"],
            "recycle_ratio": p["recycle_ratio"], "per_pass_co2_conversion": p["per_pass_co2_conversion"],
            "T_max_C": p["reactor_T_max_C"], "dP_bar": p["reactor_dP_bar"], "carbon_efficiency": p["carbon_efficiency"],
            "co2_t_per_t": p["co2_t_per_t"], "h2_kg_per_t": p["h2_kg_per_t"], "electricity_MWh_per_t": e["total"],
            "compression_MWh_per_t": e["total"] - e["electrolysis"], "reboiler_GJ_per_t": p["heat_GJ_per_t"]["reboiler"],
            "reactor_steam_GJ_per_t": p["heat_GJ_per_t"]["reactor_steam"]}


def stream_table(d, p):
    """Plant-scale stream table, kmol/h and t/h, with temperature and pressure."""
    S, lp, r = p["scale"], p["lp"], p["lp"]["reactor"]
    raw = p["_raw"]
    to_h = lambda v: np.asarray(v) * S * 3.6   # mol/s per tube -> kmol/h plant
    D = raw["D"]
    prod = np.array([0, 0, D * raw["xD"], D * (1 - raw["xD"]), 0])
    Bm = raw["F_bin"] - D
    bott = np.array([0, 0, Bm * raw["xB"], Bm * (1 - raw["xB"]), 0])
    streams = [
        ("1 Fresh CO2", lp["fresh"] * np.array([1, 0, 0, 0, 0]), 25, d.P_co2),
        ("2 Fresh H2 (electrolyser)", lp["fresh"] * np.array([0, 1, 0, 0, 0]), 40, d.P_h2),
        ("3 Reactor inlet", lp["inlet"], d.T_in - 273.15, d.P_loop),
        ("4 Reactor outlet", r["F_out"], r["T_out"] - 273.15, r["P_out_bar"]),
        ("5 Recycle gas", lp["recycle"], d.T_sep - 273.15, lp["P_sep"]),
        ("6 Purge", lp["purge"], d.T_sep - 273.15, lp["P_sep"]),
        ("7 Separator liquid", lp["liq"], d.T_sep - 273.15, lp["P_sep"]),
        ("8 Let-down flash gas", p["lp_gas"], d.T_sep - 273.15, d.P_lp),
        ("9 Crude methanol", p["crude"], d.T_sep - 273.15, d.P_lp),
        ("10 Methanol product", prod, raw["T_top"] - 273.15, d.column_P),
        ("11 Column bottoms (water)", bott, raw["T_bottom"] - 273.15, d.column_P),
    ]
    rows = []
    for name, mol, T, P in streams:
        n = to_h(mol)
        tot = n.sum()
        row = {"stream": name, "T_C": round(float(T), 1), "P_bar": round(float(P), 2), "kmol_h": round(float(tot), 2),
               "t_h": round(float(n @ MW / 1000), 3)}
        for i, nm in enumerate(NAMES):
            row[f"{nm}_mol_pct"] = round(float(100 * n[i] / tot), 3) if tot > 0 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    d = Design()
    p, lp = run(d)
    base = kpis(p, "Base case")
    summary = {"base": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in base.items()}}
    summary["electricity_MWh_per_t"] = {k: float(v) for k, v in p["electricity_MWh_per_t"].items()}
    summary["heat_GJ_per_t"] = {k: float(v) for k, v in p["heat_GJ_per_t"].items()}
    summary["carbon_losses_pct"] = {"purge": p["carbon_lost_purge_pct"], "let_down_gas": p["carbon_lost_lp_gas_pct"], "column_vent": p["carbon_lost_vent_pct"]}
    summary["column"] = {k: v for k, v in p["column"].items() if v is not None}
    summary["reactor"] = {"T_in_C": p["reactor_T_in_C"], "T_out_C": p["reactor_T_out_C"], "T_max_C": p["reactor_T_max_C"],
                          "dP_bar": p["reactor_dP_bar"], "tubes": p["n_tubes"], "catalyst_t": p["catalyst_t"],
                          "GHSV_per_h": p["GHSV_per_h"], "STY": p["STY_kg_per_kgcat_h"], "energy_closure_pct": p["reactor_energy_closure_pct"]}
    summary["water"] = {"to_electrolysis_t_per_t": p["water_electrolysis_t_per_t"], "made_in_reactor_t_per_t": p["water_produced_t_per_t"], "o2_t_per_t": p["o2_t_per_t"]}
    summary["recycle_mol_pct"] = dict(zip(NAMES, (100 * lp["recycle"] / lp["recycle"].sum()).round(3).tolist()))

    st = stream_table(d, p)
    st.to_csv(OUT / "stream_table.csv", index=False)

    # reactor profile (one tube)
    r = lp["reactor"]
    F = r["F"]
    prof = pd.DataFrame({"z_m": r["z"], "T_C": r["T"] - 273.15, "P_bar": r["P_bar"],
                         "y_CH3OH": F[:, M] / F.sum(1), "y_H2O": F[:, W] / F.sum(1), "y_CO": F[:, CO] / F.sum(1),
                         "co2_conversion": (F[0, C] - F[:, C]) / F[0, C]})
    prof.round(6).to_csv(OUT / "reactor_profile.csv", index=False)

    # ---------------- heat integration ----------------
    hot, cold = heat_streams(d, p)
    pt = problem_table(hot, cold, dTmin=10.0)
    t_h = p["t_per_h"]
    to_GJt = lambda MWv: MWv * 3600 / 1000 / t_h
    fuel_MW = p["heat_GJ_per_t"]["fuel_gas_lhv"] * t_h * 1000 / 3600
    summary["pinch"] = {"dTmin_K": 10, "Q_hot_min_GJ_per_t": to_GJt(pt["Q_hot_min"]), "Q_cold_min_GJ_per_t": to_GJt(pt["Q_cold_min"]),
                        "pinch_T_shifted_C": pt["T_pinch_shifted"], "fuel_gas_lhv_GJ_per_t": p["heat_GJ_per_t"]["fuel_gas_lhv"],
                        "fuel_gas_covers_hot_utility": bool(0.9 * fuel_MW >= pt["Q_hot_min"])}
    pt20 = problem_table(hot, cold, dTmin=20.0)
    summary["pinch"]["Q_hot_min_GJ_per_t_dT20"] = to_GJt(pt20["Q_hot_min"])
    summary["pinch"]["pinch_T_shifted_C_dT20"] = pt20["T_pinch_shifted"]
    # below this approach temperature no outside heat is needed at all (a "threshold" problem)
    from scipy.optimize import brentq
    summary["pinch"]["threshold_problem_at_10K"] = bool(pt["Q_hot_min"] <= 1e-9)
    summary["pinch"]["threshold_dTmin_K"] = float(brentq(lambda dT: problem_table(hot, cold, dT)["Q_hot_min"] - 1e-9, 1.0, 40.0, xtol=1e-6))
    hs = pd.DataFrame([{"stream": k, "type": "hot", "T_start_C": s[0], "T_end_C": s[1], "MW": s[2]} for k, v in hot.items() for s in v] +
                      [{"stream": k, "type": "cold", "T_start_C": s[0], "T_end_C": s[1], "MW": s[2]} for k, v in cold.items() for s in v])
    hs.round(4).to_csv(OUT / "heat_streams.csv", index=False)
    hs.groupby(["type", "stream"])["MW"].sum().apply(to_GJt).round(3).rename("GJ_per_t").to_csv(OUT / "heat_streams_summary.csv")
    Th, Hh = composite(hot)
    Tc, Hc = composite(cold)
    pd.DataFrame({"T_C": Th, "H_MW": Hh}).to_csv(OUT / "composite_hot.csv", index=False)
    pd.DataFrame({"T_C": Tc, "H_MW": Hc + pt["Q_cold_min"]}).to_csv(OUT / "composite_cold.csv", index=False)

    # ---------------- design studies ----------------
    studies = []
    rec_base = lp["recycle"]
    for load in [0.030, 0.035, 0.040, 0.050, 0.055, 0.065]:
        dd = copy.deepcopy(d); dd.load = load
        pp, _ = run(dd, rec0=rec_base * load / d.load)
        studies.append({"study": "tube loading", "value": load, **kpis(pp)})
    for Tc_ in [235.0, 240.0, 250.0, 255.0]:
        dd = copy.deepcopy(d); dd.tube.T_cool = Tc_ + 273.15
        pp, _ = run(dd, rec0=rec_base)
        studies.append({"study": "coolant temperature C", "value": Tc_, **kpis(pp)})
    for pg in [0.0025, 0.005, 0.02]:
        dd = copy.deepcopy(d); dd.purge = pg
        pp, _ = run(dd, rec0=rec_base)
        studies.append({"study": "purge fraction", "value": pg, **kpis(pp)})
    for eta in [0.5, 1.0]:
        dd = copy.deepcopy(d); dd.tube.eta = eta
        pp, _ = run(dd, rec0=rec_base)
        studies.append({"study": "effectiveness factor", "value": eta, **kpis(pp)})
    dd = copy.deepcopy(d); dd.tube.h_boil = 1000.0
    pp, _ = run(dd, rec0=rec_base)
    studies.append({"study": "shell-side coefficient W/m2K", "value": 1000.0, **kpis(pp)})
    dd = copy.deepcopy(d); dd.P_h2 = 1.013
    pp, _ = run(dd, rec0=rec_base)
    studies.append({"study": "H2 delivery pressure bar", "value": 1.013, **kpis(pp)})
    for sec in [33.33 / 0.58, 33.33 / 0.68]:
        dd = copy.deepcopy(d); dd.sec_kwh_per_kg_h2 = sec
        pp, _ = run(dd, rec0=rec_base)
        studies.append({"study": "electrolyser kWh/kg H2", "value": round(sec, 1), **kpis(pp)})
    S_df = pd.DataFrame([{"study": "base", "value": None, **base}] + studies)
    S_df.round(5).to_csv(OUT / "design_studies.csv", index=False)

    # ---------------- validation against published data ----------------
    method = checks.all_checks()
    vle, kemp = method["vle_vs_data"], method["pinch_kemp"]
    (OUT / "method_checks.json").write_text(json.dumps(method, indent=1, default=float))
    val = pd.DataFrame([
        {"quantity": "CO2 fed per t methanol (t)", "model": p["co2_t_per_t"], "published": 1.48,
         "source": "Van-Dal & Bouallou (2012): 88.0 t/h CO2 for 59.3 t/h methanol"},
        {"quantity": "H2 fed per t methanol (kg)", "model": p["h2_kg_per_t"], "published": 204.0,
         "source": "Van-Dal & Bouallou (2012): 12.1 t/h H2 for 59.3 t/h methanol"},
        {"quantity": "Electrolyser capacity for 42 kt/yr (MW)", "model": p["electricity_MWh_per_t"]["electrolysis"] * d.plant_t_per_yr / d.hours, "published": 52.5,
         "source": "European Energy (2025), Kasso: 52.5 MW for 42,000 t"},
        {"quantity": "Methanol-water VLE at 1 atm, mean |y error| (25 points)", "model": round(vle["mean_abs_dy"], 4), "published": 0.0,
         "source": "Gmehling & Onken (1977), DECHEMA Chemistry Data Series I/1 p. 60 (emethanol/checks.py)"},
        {"quantity": "Pinch algorithm, textbook 4-stream case: QHmin, QCmin (kW)",
         "model": f"{kemp['Q_hot_min_kW']:.0f}, {kemp['Q_cold_min_kW']:.0f}", "published": "20, 60",
         "source": "Linnhoff et al. (1982); Kemp (2007), Pinch Analysis and Process Integration, 2nd ed."},
    ])
    val.to_csv(OUT / "validation.csv", index=False)

    pd.DataFrame(p["column_steps"], columns=["x_liquid", "y_vapour"]).to_csv(OUT / "column_stages.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"step 2: {base['co2_t_per_t']:.3f} t CO2 and {base['h2_kg_per_t']:.1f} kg H2 per tonne; carbon efficiency {base['carbon_efficiency']:.1%}")

if __name__ == "__main__":
    main()
