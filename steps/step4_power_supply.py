"""Step 4: the cheapest power supply and plant size under each EU electricity rule.

Each case is a linear programme over 8,760 real hours of the DK1 price zone. All 18 take about 20 minutes on two
cores, so the results are saved in output/4_economics/power_cases.csv and run_all.py skips this step by default.
"""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from common import CAPITAL, ECONOMICS as OUT
from emethanol.economics import CONSTRUCTION, H2_LHV, PUMPS_FANS, base_inputs, crf
from emethanol.power import Plant, capture_price, load_hourly, optimise, year_slice

EUA = 84.0                       # EUR/t, mid-December 2026
EXEMPT = max(20.0, 0.36 * EUA)   # Art. 6: hours at or below this price always count as matched
CAVERN = 111.0                   # EUR/kg H2, salt cavern: Danish Energy Agency, 3.34 EUR/kWh


def plant_costs(x, store_eur_kg=None):
    """Yearly cost per unit of capacity from the inputs table."""
    s3 = json.loads((CAPITAL / "capex_summary.json").read_text())["for_economics"]
    cap = crf(x["wacc"], x["life"]) * (1 + x["owners"]) * (CONSTRUCTION[0] * (1 + x["wacc"]) + CONSTRUCTION[1])
    ely = 1e3 * x["ely_capex_usd"] / x["fx"]
    sto = store_eur_kg if store_eur_kg is not None else x["store_eur_kg"]
    return Plant(mwh_h2=s3["h2_kg"] * H2_LHV / x["eff"] / 1000, mwh_aux=s3["loop_mwh"] + PUMPS_FANS, kg_h2=s3["h2_kg"],
                 c_ely=ely * (cap + x["ely_om"] + x["insurance"]), c_stack=1e3 * x["stack_eur"] / x["stack_life"],
                 c_syn=0.65 * s3["synth_eur"] / 5.25 * (cap + x["syn_om"] + x["insurance"]),
                 c_store=sto * (cap + x["syn_om"] + x["insurance"]), tariff=x["tariff"])


CASES = [  # label, year, rule, options
    ("Spot power, no renewable claim", 2025, "spot", {}),
    ("Monthly matching", 2025, "monthly", {}),
    ("Hourly matching", 2025, "hourly", {}),
    ("Hourly matching, 95% RFNBO", 2025, "hourly", {"rfnbo_share": 0.95}),
    ("Hourly matching, 90% RFNBO", 2025, "hourly", {"rfnbo_share": 0.90}),
    ("Grid above 90% renewable", 2025, "zone90", {"zone_share": 0.90}),
    ("Hourly matching, salt cavern", 2025, "hourly", {"store": CAVERN}),
    ("Hourly matching, PPA prices 10% higher", 2025, "hourly", {"ppa_premium": 1.10}),
] + [("Hourly matching", y, "hourly", {}) for y in (2021, 2022, 2023, 2024, 2026)] + [("Spot power, no renewable claim", y, "spot", {}) for y in (2021, 2022, 2023, 2024, 2026)]


def solve(case):
    label, year, rule, opt = case
    x = base_inputs()
    opt = dict(opt)
    pl = plant_costs(x, opt.pop("store", None))
    data = year_slice(load_hourly(), year)
    actual = float(data.price_eur_mwh.mean())
    scale = x["power"] / actual                      # keep the year's shape, set its average to the long-run price
    p = data.price_eur_mwh * scale
    ppa = {"ppa_solar": capture_price(p, data.cf_solar), "ppa_wind": capture_price(p, data.cf_wind)}
    premium = opt.pop("ppa_premium", 1.0)
    ppa = {k: v * premium for k, v in ppa.items()}
    r = optimise(data, pl, rule, price_scale=scale, exempt_price=EXEMPT, **ppa, **opt)
    hourly = r.pop("hourly")
    if label == "Hourly matching" and year == 2025:
        hourly.round(3).to_csv(OUT / "dispatch_hourly_matching_2025.csv.gz", compression={"method": "gzip", "mtime": 0}, index_label="time_utc")
    return {"case": label, "year": year, "actual_mean_price": actual, **ppa, **{k: (float(v) if k != "rule" else v) for k, v in r.items()}}


def main():
    rows = []
    with ProcessPoolExecutor(2) as ex:
        for f in as_completed([ex.submit(solve, c) for c in CASES]):
            rows.append(f.result())
            print(rows[-1]["case"], rows[-1]["year"], round(rows[-1]["cost_eur_per_t"]), flush=True)
    order = {(c[0], c[1]): i for i, c in enumerate(CASES)}
    rows.sort(key=lambda r: order[(r["case"], r["year"])])
    pd.DataFrame(rows).round(4).to_csv(OUT / "power_cases.csv", index=False)


if __name__ == "__main__":
    main()
