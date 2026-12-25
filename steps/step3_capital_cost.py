"""Step 3: size and price every piece of equipment (about 15 s)."""
import json

import numpy as np
import pandas as pd

from common import CAPITAL as OUT
from emethanol.economics import PUMPS_FANS, base_inputs, load_inputs
from emethanol.equipment import size_plant
from emethanol.process import Design, plant

MEOH_MWH_T = 19.9 / 3.6
DEA_EUR_KW = 1692.3      # Danish Energy Agency, methanol from CO2 and H2, 2025 euros, via PyPSA technology-data (costs_2025.csv)


def capital(items, x):
    """Turton grass-roots cost and Towler fixed capital, million EUR in Denmark, 2026."""
    c = [i.cost(x["cepci"]) for i in items]
    bm, bm0, tw = (sum(k[n] for k in c) for n in ("bare_module_usd", "bare_module_base_usd", "towler_isbl_usd"))
    conv = x["location"] / x["fx"] / 1e6
    turton = {"bare_module": bm * conv, "contingency_and_fee_18pct": 0.18 * bm * conv, "site_and_offsites_50pct_of_base": 0.5 * bm0 * conv}
    turton["total"] = sum(turton.values())
    towler = {"isbl": tw * conv, "osbl_30pct": 0.3 * tw * conv, "engineering_30pct": 0.3 * 1.3 * tw * conv, "contingency_10pct": 0.1 * 1.3 * tw * conv}
    towler["total"] = sum(towler.values())
    return c, turton, towler


def main():
    x = base_inputs()
    d = Design()
    p = plant(d)
    items, info = size_plant(d, p)
    costs, turton, towler = capital(items, x)
    to_eur = x["location"] / x["fx"]
    tab = pd.DataFrame([{"tag": i.tag, "unit": i.name, "section": i.area, "number": i.n, "size_each": round(float(i.size), 1), "size_unit": i.unit,
                         "sizing_basis": i.basis, "pressure_factor": round(float(i.fp), 2), "in_correlation_range": c["in_range"],
                         "purchased_kEUR": c["purchased_usd"] * to_eur / 1e3, "turton_bare_module_kEUR": c["bare_module_usd"] * to_eur / 1e3,
                         "towler_installed_kEUR": c["towler_isbl_usd"] * to_eur / 1e3} for i, c in zip(items, costs)])
    tab.round(2).to_csv(OUT / "equipment_list.csv", index=False)
    sec = tab.groupby("section")[["turton_bare_module_kEUR", "towler_installed_kEUR"]].sum().round(0)
    sec.to_csv(OUT / "cost_by_section.csv")

    dea = DEA_EUR_KW * p["t_per_h"] * MEOH_MWH_T * 1e3 / 1e6
    synth = 0.5 * (turton["total"] + towler["total"])
    ely_mw = p["electricity_MWh_per_t"]["electrolysis"] * d.plant_t_per_yr / d.hours
    ely = ely_mw * x["ely_capex_usd"] / x["fx"] / 1e3
    cat = p["catalyst_t"] * x["cat_eur_kg"] / 1e3
    own = x["owners"] * (synth + ely + cat)
    total = synth + ely + cat + own
    inp = load_inputs()
    lo = turton["total"] + ely_mw * inp.low.ely_capex_usd / x["fx"] / 1e3 + cat
    hi = max(towler["total"], dea) + ely_mw * inp.high.ely_capex_usd / x["fx"] / 1e3 + cat
    S = {"reference_plant": {"t_per_yr": d.plant_t_per_yr, "full_load_h": d.hours, "electrolyser_MW": ely_mw},
         "synthesis_plant_MEUR": {"turton": turton, "towler": towler, "danish_energy_agency": dea, "base_mean_of_turton_and_towler": synth},
         "ratio_to_base": {"turton": turton["total"] / synth, "towler": towler["total"] / synth, "danish_energy_agency": dea / synth},
         "total_capital_MEUR": {"electrolyser": ely, "synthesis_plant": synth, "first_catalyst": cat, "owners_costs": own, "total": total,
                                "low": lo * (1 + inp.low.owners), "high": hi * (1 + inp.high.owners)},
         "electrolyser_share": ely / total,
         "kasso_reported_MEUR": 150.0, "difference_to_kasso_pct": 100 * (total / 150.0 - 1),
         "sizing": {k: ({a: float(b) for a, b in v.items()} if isinstance(v, dict) else float(v)) for k, v in info.items()},
         "largest_units_turton_kEUR": tab.sort_values("turton_bare_module_kEUR", ascending=False).head(6)[["unit", "turton_bare_module_kEUR"]].round(0).values.tolist(),
         "for_economics": {"h2_kg": p["h2_kg_per_t"], "co2_t": p["co2_t_per_t"], "loop_mwh": p["electricity_MWh_per_t"]["total"] - p["electricity_MWh_per_t"]["electrolysis"],
                        "synth_eur": synth * 1e6, "catalyst_t": p["catalyst_t"], "water_t": p["water_electrolysis_t_per_t"] * 1.3 + info["cooling_water"]["makeup_t_per_t"], "o2_t": p["o2_t_per_t"],
                        "pumps_fans_mwh": info["pump_electricity_MWh_per_t"] + info["fan_electricity_MWh_per_t"]}}
    assert abs(S["for_economics"]["pumps_fans_mwh"] - PUMPS_FANS) < 0.001
    (OUT / "capex_summary.json").write_text(json.dumps(S, indent=2, default=float))
    print(f"step 3: reference plant EUR {total:.0f} million, {ely / total:.0%} of it the electrolyser")

if __name__ == "__main__":
    main()
