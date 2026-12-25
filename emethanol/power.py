"""Power supply for a plant in the Danish DK1 bidding zone (where Kasso stands).

Least-cost design and hourly operation over one year, as a linear programme (HiGHS):
    choose   contracted solar and wind (pay-as-produced PPAs), electrolyser, hydrogen store, synthesis capacity
    and      hourly electrolyser load, synthesis load, store level, grid purchases and sales
    so that  the plant delivers its yearly methanol output at the lowest yearly cost
    under    one of four electricity rules (see RULES).
Hourly prices and capacity factors: Energinet, energidataservice.dk (data/raw/dk1_hourly.csv.gz).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

DATA = Path(__file__).resolve().parents[1] / "data" / "raw"
RULES = {
    "spot": "Grid power at spot, no renewable claim",
    "monthly": "PPA output covers consumption month by month (RFNBO rule until 31 Dec 2029)",
    "hourly": "PPA output covers consumption hour by hour (RFNBO rule from 1 Jan 2030)",
    "zone90": "Bidding zone above 90% renewable: grid power counts as renewable, hours capped (Art. 4(1))",
}


def load_hourly():
    h = pd.read_csv(DATA / "dk1_hourly.csv.gz", parse_dates=["time_utc"]).set_index("time_utc")
    return h


def year_slice(h, year):
    """8,760 consecutive hours. '2026' is the twelve months to 10 Dec 2026, the last settled day."""
    if str(year) == "2026":
        end = pd.Timestamp("2026-12-11")
        s = h.loc[end - pd.Timedelta(hours=8760): end - pd.Timedelta(hours=1)]
    else:
        s = h.loc[f"{year}-01-01":f"{year}-12-31 23:00"].iloc[:8760]
    s = s[["price_eur_mwh", "cf_solar", "cf_wind"]]
    if len(s) != 8760 or s.isna().any().any():
        raise ValueError(f"incomplete year {year}: {len(s)} h, {int(s.isna().any(axis=1).sum())} gaps")
    return s


@dataclass
class Plant:
    """What the LP needs to know about the plant (per tonne of methanol and per unit of capacity)."""
    t_per_yr: float = 42000.0
    mwh_h2: float = 10.733          # electrolysis electricity, MWh per t methanol
    mwh_aux: float = 0.334          # compressors, pumps, fans
    kg_h2: float = 202.9
    c_ely: float = 260e3            # EUR per MW and year (annuity + fixed O&M)
    c_stack: float = 6.5            # EUR per MWh into the stack (wear)
    c_syn: float = 600e3            # EUR per t/h of extra synthesis capacity and year
    c_store: float = 240.0          # EUR per kg H2 stored and year
    store_kwh: float = 1.0          # kWh per kg H2 put into the store (compression)
    tariff: float = 12.0            # EUR per MWh consumed
    min_load: float = 0.20          # synthesis turndown
    ramp: float = 0.20              # synthesis ramp, fraction of capacity per hour


def capture_price(price, cf):
    return float((price * cf).sum() / cf.sum())


def optimise(year_data, pl: Plant, rule="hourly", ppa_solar=43.0, ppa_wind=62.3, sell_fee=5.0, price_scale=1.0,
             exempt_price=None, zone_share=0.90, rfnbo_share=1.0):
    """Choose the plant sizes and its hourly operation so that a tonne costs as little as possible.

    Prices are in EUR/MWh. Compressors, pumps and fans always run on grid power at spot: they do not add to the
    heating value of the fuel, so Delegated Regulation 2023/1185 does not require them to be renewable (their
    emissions still count).
    exempt_price  hours at or below this price count as matched whatever the plant does (Art. 6).
    rfnbo_share   below 1, that part of the electrolyser power may go unmatched, and the same part of the methanol
                  is then not a renewable fuel."""
    price = year_data["price_eur_mwh"].to_numpy() * price_scale
    sun, wind = (year_data[c].to_numpy() / year_data[c].mean() for c in ("cf_solar", "cf_wind"))   # MWh per average MW
    T, contracts = len(price), rule in ("monthly", "hourly")
    exempt = np.zeros(T, bool) if exempt_price is None or not contracts else price <= exempt_price
    resale = np.maximum(price - sell_fee, 0.0)          # surplus is curtailed when selling it would lose money
    curtailed = resale == 0.0
    kg_per_mwh = pl.kg_h2 / pl.mwh_h2

    # ---- unknowns: five sizes, then six hourly series
    sizes = ["SOLAR", "WIND", "ELY", "STORE", "SYN"]    # average MW, average MW, MW, kg H2, t/h
    series = ["ely", "syn", "level", "inject", "buy", "sell"]        # MWh, t, kg, kg, MWh, MWh
    at = {k: slice(i, i + 1) for i, k in enumerate(sizes)}
    at.update({k: slice(5 + i * T, 5 + (i + 1) * T) for i, k in enumerate(series)})
    n = 5 + 6 * T
    I = sp.identity(T, format="csr")
    previous = sp.csr_matrix((np.ones(T), (np.arange(T), (np.arange(T) - 1) % T)), shape=(T, T))
    change = I - previous                               # x[t] - x[t-1]; the last hour of the year leads into the first

    def hourly(**terms):
        """One equation per hour. Sizes take a number or a column of T numbers; series take a number or a T x T matrix."""
        blocks = []
        for k in sizes + series:
            v = terms.get(k, 0.0)
            if k in sizes:
                blocks.append(sp.csr_matrix((v * np.ones(T)).reshape(-1, 1)))
            else:
                blocks.append(v if sp.issparse(v) else v * I)
        return sp.hstack(blocks, format="csr")

    def total(**terms):
        """One equation for the whole year: the sum of weight x variable."""
        row = np.zeros(n)
        for k, v in terms.items():
            row[at[k]] = v
        return sp.csr_matrix(row)

    # ---- cost of a year
    c = np.zeros(n)
    c[at["SOLAR"]], c[at["WIND"]] = ppa_solar * T, ppa_wind * T
    c[at["ELY"]], c[at["STORE"]], c[at["SYN"]] = pl.c_ely, pl.c_store, pl.c_syn
    c[at["ely"]] = pl.c_stack + pl.tariff
    c[at["syn"]] = pl.mwh_aux * (pl.tariff + price)
    c[at["inject"]] = 1e-3 * pl.store_kwh * (pl.tariff + price.mean())
    c[at["buy"]], c[at["sell"]] = price, -resale

    # ---- equalities
    tonnes = pl.t_per_yr * T / 8760.0
    eq = [(hourly(SOLAR=sun, WIND=wind, buy=1, sell=-1, ely=-1), np.zeros(T)),                       # power balance
          (hourly(ely=-kg_per_mwh, syn=pl.kg_h2, level=change), np.zeros(T)),                        # hydrogen balance
          (total(syn=1.0), [tonnes])]                                                                # yearly output
    # ---- inequalities, all "left side <= right side"
    le = [(hourly(ely=1, ELY=-1), np.zeros(T)), (hourly(syn=1, SYN=-1), np.zeros(T)), (hourly(level=1, STORE=-1), np.zeros(T)),
          (hourly(SYN=pl.min_load, syn=-1), np.zeros(T)),                                            # turndown
          (hourly(syn=change, SYN=-pl.ramp), np.zeros(T)), (hourly(syn=-1 * change, SYN=-pl.ramp), np.zeros(T)),   # ramp
          (hourly(ely=kg_per_mwh, syn=-pl.kg_h2, inject=-1), np.zeros(T)),                           # what goes into the store
          (hourly(buy=1, ely=-1), np.zeros(T))]                                                      # no buying for resale
    if contracts:                                       # contracts cover yearly use; power that is curtailed covers nothing
        le.append((total(buy=1.0, sell=-1.0 * ~curtailed), [0.0]))
    if rule == "hourly":                                # grid power only in exempt hours, or within the unmatched share
        le.append((total(buy=1.0 * ~exempt, ely=-(1 - rfnbo_share)), [0.0]))
    if rule == "monthly":                               # grid power bought is matched by surplus sold in the same month
        month = year_data.index.strftime("%Y-%m").to_numpy()
        le += [(total(buy=1.0 * ((month == k) & ~exempt), sell=-1.0 * ((month == k) & ~curtailed)), [0.0]) for k in np.unique(month)]
    if rule == "zone90":                                # full-load hours capped at the zone's renewable share
        le.append((total(ely=1.0, ELY=-zone_share * T), [0.0]))

    lo, hi = np.zeros(n), np.full(n, np.inf)
    if not contracts:
        hi[at["SOLAR"]] = hi[at["WIND"]] = 0.0
        hi[at["sell"]] = 0.0
    if rule == "hourly" and rfnbo_share == 1:
        hi[at["buy"]] = np.where(exempt, np.inf, 0.0)
    res = linprog(c, A_ub=sp.vstack([a for a, _ in le], format="csr"), b_ub=np.concatenate([b for _, b in le]),
                  A_eq=sp.vstack([a for a, _ in eq], format="csr"), b_eq=np.concatenate([b for _, b in eq]),
                  bounds=np.column_stack([lo, hi]), method="highs-ipm")
    if res.status != 0:
        raise RuntimeError(res.message)

    x = res.x
    solar, wind_, ely_mw, store_kg, syn_t_h = x[:5]
    g = pd.DataFrame({k: x[at[k]] for k in series}, index=year_data.index)
    g["price"], g["solar"], g["wind"] = price, solar * sun, wind_ * wind
    used = g.ely.sum() + pl.mwh_aux * g.syn.sum()
    energy = (c[at["SOLAR"]][0] * solar + c[at["WIND"]][0] * wind_ + (price * g.buy).sum() - (resale * g.sell).sum()
              + (pl.mwh_aux * price * g.syn).sum())
    return {"rule": rule, "cost_eur_per_t": res.fun / tonnes, "solar_gwh": solar * T / 1e3, "wind_gwh": wind_ * T / 1e3, "ely_mw": ely_mw,
            "store_t": store_kg / 1e3, "syn_t_h": syn_t_h, "ely_full_load_h": g.ely.sum() / ely_mw, "consumption_gwh": used / 1e3,
            "bought_gwh": g.buy.sum() / 1e3, "bought_exempt_gwh": g.buy[exempt].sum() / 1e3, "sold_gwh": g.sell[~curtailed].sum() / 1e3,
            "curtailed_gwh": g.sell[curtailed].sum() / 1e3, "exempt_hours": int(exempt.sum()), "energy_eur_per_mwh": energy / used,
            "delivered_eur_per_mwh": energy / used + pl.tariff, "mwh_per_t": used / tonnes, "min_syn_load": float(g.syn.min() / syn_t_h),
            "mean_price": float(price.mean()), "hourly": g}
