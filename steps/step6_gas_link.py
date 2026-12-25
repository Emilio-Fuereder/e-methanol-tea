"""Step 6: how the price of gas reaches the cost of e-methanol.

  1. Pass-through of the Dutch gas price (TTF) to the DK1 power price, monthly, January 2021 - October 2026.
  2. Gas scenarios: 12-month average TTF prices, resampled from November 2017 - October 2026.
  3. Two plants: one buys power at spot, one has fixed its power price for life. Compare each with fossil methanol,
     whose cost also follows gas.
"""
import json

import numpy as np
import pandas as pd

from common import ECONOMICS, GAS_LINK as OUT, ROOT
from emethanol.economics import base_inputs, lcom
from emethanol.power import load_hourly
from step5_economics import plant_data, supply

GAS_LHV = 35.0 / 3.6 * 1.108       # MWh of gas (gross basis, as TTF is quoted) per t methanol: IEA annex 2025, 35 GJ/t net
FOSSIL_OTHER = 60.0                # EUR/t capital and fixed cost: IEA annex 2025, USD 310 per t/yr and 2.5% O&M, 10% a year
FOSSIL_CO2 = 0.6                   # t CO2 per t methanol emitted in production: ASSUMPTION
EUA = 84.0


def hac_ols(y, X, lags=3):
    """OLS with Newey-West standard errors."""
    X = np.column_stack([np.ones(len(X)), X])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    S = (X * u[:, None]).T @ (X * u[:, None])
    for l in range(1, lags + 1):
        G = (X[l:] * u[l:, None]).T @ (X[:-l] * u[:-l, None])
        S += (1 - l / (lags + 1)) * (G + G.T)
    V = XtX @ S @ XtX * len(y) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(V)), 1 - u.var() / y.var(), u


def main():
    ttf = pd.read_csv(ROOT / "data" / "raw" / "ttf_monthly_average.csv", index_col="month", parse_dates=True)["ttf_eur_mwh"]
    dk1 = load_hourly().price_eur_mwh.resample("MS").mean()
    d = pd.concat([ttf.rename("ttf"), dk1.rename("dk1")], axis=1).dropna()
    d.round(2).to_csv(OUT / "monthly_ttf_dk1.csv", index_label="month")
    b, se, r2, u = hac_ols(d.dk1.to_numpy(), d.ttf.to_numpy()[:, None])
    dd = d.diff().dropna()
    bd, sed, r2d, _ = hac_ols(dd.dk1.to_numpy(), dd.ttf.to_numpy()[:, None])
    ex = d[(d.index < "2021-07-01") | (d.index >= "2023-01-01")]
    bx, sex, r2x, _ = hac_ols(ex.dk1.to_numpy(), ex.ttf.to_numpy()[:, None])

    # gas scenarios: averages of 12 consecutive months; what the plant sees over its life is one such level
    rng = np.random.default_rng(7)
    levels = ttf.rolling(12).mean().dropna().to_numpy()
    gas = rng.choice(levels, 20000)
    noise = rng.choice(pd.Series(u).rolling(12).mean().dropna().to_numpy(), 20000)
    power = b[0] + b[1] * gas + noise

    x0, pd_ = base_inputs(), plant_data()
    cases = pd.read_csv(ECONOMICS / "power_cases.csv")
    row = lambda c: supply(cases[(cases.case == c) & (cases.year == 2025)].iloc[0])
    s_spot, s_ppa = row("Spot power, no renewable claim"), row("Hourly matching")
    e_spot = lcom({**x0, "power": power}, s_spot, pd_)
    e_mix = lcom({**x0, "power": rng.permutation(power)}, s_spot, pd_)          # same prices, link to gas broken
    e_ppa = float(lcom(x0, s_ppa, pd_))
    fossil = GAS_LHV * gas + FOSSIL_OTHER + FOSSIL_CO2 * EUA
    stats = lambda v: {"P10": np.percentile(v, 10), "P50": np.percentile(v, 50), "P90": np.percentile(v, 90), "range": np.percentile(v, 90) - np.percentile(v, 10)}
    slope_e = (float(lcom({**x0, "power": 76.0}, s_spot, pd_)) - float(lcom({**x0, "power": 75.0}, s_spot, pd_))) * b[1]
    breakeven = (e_ppa - FOSSIL_OTHER - FOSSIL_CO2 * EUA) / GAS_LHV
    a0 = float(lcom({**x0, "power": b[0]}, s_spot, pd_))
    be_spot = (a0 - FOSSIL_OTHER - FOSSIL_CO2 * EUA) / (GAS_LHV - slope_e) if GAS_LHV > slope_e else None
    R = {"pass_through": {"months": len(d), "slope_eur_mwh_per_eur_mwh": b[1], "se": se[1], "t": b[1] / se[1], "intercept": b[0], "r2": r2,
                          "first_differences": {"slope": bd[1], "t": bd[1] / sed[1], "r2": r2d}, "excluding_2021_22_crisis": {"slope": bx[1], "t": bx[1] / sex[1], "r2": r2x, "months": len(ex)}},
         "gas_scenarios_eur_mwh": stats(gas), "power_scenarios_eur_mwh": stats(power),
         "per_1_eur_mwh_gas": {"e_methanol_spot_eur_t": slope_e, "fossil_methanol_eur_t": GAS_LHV},
         "e_methanol_spot": stats(e_spot), "e_methanol_fixed_price": e_ppa, "fossil_methanol": stats(fossil),
         "gap_spot_linked": stats(e_spot - fossil), "gap_spot_if_drawn_independently": stats(e_mix - fossil), "gap_fixed_price": stats(e_ppa - fossil),
         "breakeven_ttf_fixed_price": breakeven, "breakeven_ttf_spot": be_spot, "ttf_2022_average": float(ttf["2022"].mean()), "ttf_oct_2026": float(ttf.iloc[-1]), "ttf_max_12m": float(levels.max())}
    grid = np.linspace(5, 160, 32)
    pd.DataFrame({"ttf": grid, "e_methanol_spot": lcom({**x0, "power": b[0] + b[1] * grid}, s_spot, pd_), "e_methanol_fixed": e_ppa,
                  "fossil": GAS_LHV * grid + FOSSIL_OTHER + FOSSIL_CO2 * EUA}).round(1).to_csv(OUT / "cost_vs_gas_price.csv", index=False)
    (OUT / "gas_link_results.json").write_text(json.dumps(R, indent=2, default=float))
    print(f"step 6: EUR 1 on gas goes with EUR {b[1]:.2f} on DK1 power (R2 {r2:.2f})")


if __name__ == "__main__":
    main()
