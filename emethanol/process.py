"""Steady-state flowsheet of the e-methanol plant.

    CO2 (1 bar) -> 4-stage compressor --+
    H2 (30 bar, electrolyser) -> compr. -+-> mixer -> feed/effluent exchanger -> tubular reactor
         ^                                                                        |
         +-- circulator <- recycle <- HP separator (40 C) <- cooler <- exchanger <-+
                                         |         \\-> purge (to fuel)
                                         liquid -> let-down flash (3 bar) -> crude -> distillation column
Recycle converged by damped successive substitution on the recycle gas (tear stream), one tube basis;
the plant is the tube result times the number of tubes.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from .components import IDX, MW, NAMES
from .compression import mixture_compression, pure_compression
from .distillation import design_column, wt_to_mol
from .flash import molar_enthalpy, stream_enthalpy, tp_flash
from .reactor import TubeDesign, simulate_tube

C, H, M, W, CO = (IDX[s] for s in ["CO2", "H2", "CH3OH", "H2O", "CO"])


@dataclass
class Design:
    plant_t_per_yr: float = 42000.0     # Kasso-scale plant
    hours: float = 8000.0
    P_loop: float = 78.0                # reactor inlet, bar
    dP_exchangers: float = 1.0          # feed/effluent exchanger + cooler, bar
    T_in: float = 498.15                # reactor inlet, K (225 C)
    T_sep: float = 313.15               # HP separator, K (40 C, cooling water)
    purge: float = 0.01                 # fraction of separator vapour purged
    P_lp: float = 3.0                   # let-down flash, bar
    h2_co2: float = 3.0                 # fresh feed H2/CO2
    P_h2: float = 30.0                  # electrolyser delivery pressure, bar
    P_co2: float = 1.013                # CO2 delivery pressure, bar
    load: float = 0.045                 # fresh CO2 per tube, mol/s (design variable)
    sec_kwh_per_kg_h2: float = 33.33 / 0.63   # electrolyser system, IEA GHR 2025 annex (63% LHV)
    column_P: float = 1.2
    R_factor: float = 1.2
    product_wt: float = 0.9995          # 0.05 wt% water: half the IMPCA limit of 0.100 wt% water
                                        # (IMPCA purity >= 99.85 wt% is on a dry basis, so water binds)
    bottoms_wt_meoh: float = 0.0001     # 100 ppm methanol in the waste water
    tube: TubeDesign = field(default_factory=TubeDesign)


def _recycle_map(d: Design, fresh, rec):
    """One pass round the loop: recycle guess -> recycle that comes back."""
    r = simulate_tube(fresh + rec, d.T_in, d.P_loop, d.tube)
    out = r["F_out"]
    vf, y, x = tp_flash(d.T_sep, r["P_out_bar"] - d.dP_exchangers, out)
    return (1 - d.purge) * vf * out.sum() * y


def solve_loop(d: Design, tol=1e-10, warmup=25, damp=0.6, verbose=False, rec0=None):
    """Tear-stream convergence: damped substitution to get close, then Newton (MINPACK hybrid method)
    on log recycle flows. The slow mode is CO build-up, which only leaves through the 1% purge."""
    from scipy.optimize import root
    fresh = d.load * np.array([1.0, d.h2_co2, 0, 0, 0])
    rec = fresh.sum() * 5.0 * np.array([0.22, 0.70, 0.004, 0.001, 0.075]) if rec0 is None else np.asarray(rec0, float)
    for it in range(warmup):
        rec = damp * _recycle_map(d, fresh, rec) + (1 - damp) * rec
    sol = root(lambda lx: np.log(_recycle_map(d, fresh, np.exp(lx))) - lx, np.log(rec), method="hybr",
               options={"xtol": tol})
    rec = np.exp(sol.x)
    err = float(np.max(np.abs(_recycle_map(d, fresh, rec) / rec - 1)))
    it = warmup + sol.nfev
    if verbose:
        print("newton:", sol.message, "evaluations", sol.nfev, "max relative residual", err)
    inlet = fresh + rec
    r = simulate_tube(inlet, d.T_in, d.P_loop, d.tube)
    P_sep = r["P_out_bar"] - d.dP_exchangers
    out = r["F_out"]
    vf, y, x = tp_flash(d.T_sep, P_sep, out)
    Vt = vf * out.sum()
    Lt = (1 - vf) * out.sum()
    return {"iterations": it, "err": err, "fresh": fresh, "recycle": rec, "inlet": inlet, "reactor": r,
            "outlet": out, "P_sep": P_sep, "vap": Vt * y, "liq": Lt * x, "purge": d.purge * Vt * y}


def plant(d: Design, loop=None):
    """Scale the converged single-tube loop to the plant and close mass and energy balances."""
    lp = loop or solve_loop(d)
    # ---- downstream of the HP separator (per tube) ----
    vf2, y2, x2 = tp_flash(d.T_sep, d.P_lp, lp["liq"])
    nliq = lp["liq"].sum()
    lp_gas = vf2 * nliq * y2
    crude = (1 - vf2) * nliq * x2
    # dissolved gases leave through the column's vent condenser at 40 C, 1.2 bar, saturated with methanol
    gases = crude[[C, H, CO]].sum()
    T_vent = 313.15
    from .components import PROPERTIES
    p_sat = PROPERTIES.VaporPressures[2].T_dependent_property(T_vent) / 1e5
    y_meoh_vent = min(0.95, p_sat / d.column_P)
    vent_meoh = gases * y_meoh_vent / (1 - y_meoh_vent)
    meoh_to_col = crude[M] - vent_meoh
    xD, xB = wt_to_mol(d.product_wt), wt_to_mol(d.bottoms_wt_meoh)
    F_bin = meoh_to_col + crude[W]
    zF = meoh_to_col / F_bin
    D_kmol_s = F_bin * (zF - xB) / (xD - xB)   # per tube, mol/s (same algebra)
    product_meoh = D_kmol_s * xD
    # ---- scale to the plant ----
    target = d.plant_t_per_yr * 1e6 / MW[M] / (d.hours * 3600)   # mol/s methanol in product
    n_tubes = target / product_meoh
    S = n_tubes
    per_t = 1.0 / (target * 3600 / 1e6 * MW[M])                  # (1 / t methanol per hour) multiplier on mol/s * 3600 ...
    t_per_h = target * MW[M] * 3600 / 1e6                         # t methanol per hour

    def per_tonne(mol_s):        # mol/s (per tube) -> kmol per t methanol
        return mol_s * S * 3600 / 1000 / t_per_h

    fresh = lp["fresh"]
    co2_t = per_tonne(fresh[C]) * MW[C] / 1000
    h2_kg = per_tonne(fresh[H]) * MW[H]
    # ---- electricity ----
    e_elec = h2_kg * d.sec_kwh_per_kg_h2 / 1000                   # MWh/t
    cco2 = pure_compression("CO2", d.P_co2, d.P_loop, 298.15, n_mol_s=fresh[C] * S)
    ch2 = pure_compression("Hydrogen", d.P_h2, d.P_loop, 313.15, n_mol_s=fresh[H] * S)
    cir = mixture_compression(lp["recycle"] * S, lp["P_sep"], d.P_loop, d.T_sep)
    to_mwh_t = lambda W: W / 1e6 / t_per_h                        # W -> MWh per t
    elec = {"electrolysis": e_elec, "co2_compression": to_mwh_t(cco2["W_elec"]),
            "h2_compression": to_mwh_t(ch2["W_elec"]), "recycle_circulator": to_mwh_t(cir["W_elec"])}
    elec["total"] = sum(elec.values())
    # ---- heat balance (per tube, W) ----
    r = lp["reactor"]
    q_reactor = r["Q_removed_W"]
    T_mix = 313.15  # fresh gas is cooled to 40 C after compression; the recycle leaves the circulator near 45 C
    H_in_cold, _ = stream_enthalpy(T_mix, d.P_loop, lp["inlet"])
    H_in_hot, _ = stream_enthalpy(d.T_in, d.P_loop, lp["inlet"])
    q_fehe = H_in_hot - H_in_cold
    H_out_hot, _ = stream_enthalpy(r["T_out"], r["P_out_bar"], r["F_out"])
    H_after = H_out_hot - q_fehe
    T_x = brentq(lambda T: stream_enthalpy(T, lp["P_sep"], r["F_out"])[0] - H_after, d.T_sep + 1, r["T_out"])
    H_sep, _ = stream_enthalpy(d.T_sep, lp["P_sep"], r["F_out"])
    q_trim = H_after - H_sep
    # reactor energy closure: H_in(T_in) - H_out(T_out) should equal heat removed. The ODE uses ideal-gas
    # enthalpies; the real-gas (Peng-Robinson) balance is used for the heat integration.
    closure = (H_in_hot - H_out_hot - q_reactor) / q_reactor
    q_reactor_pr = H_in_hot - H_out_hot
    # ---- distillation (per tube, then per tonne) ----
    col = design_column(F_bin * 3.6, zF, xD, xB, P_bar=d.column_P, R_factor=d.R_factor)  # kmol/h per tube
    q_reb = col["Q_reb_kJ"] / 3.6   # W per tube
    q_cond = col["Q_cond_kJ"] / 3.6
    # ---- fuel value of purge, flash gas and vent (lower heating values) ----
    lhv = np.array([0.0, 241.83e3, 676.5e3, 0.0, 282.98e3])   # J/mol: H2, CH3OH (gas), CO
    fuel_W = (lp["purge"] + lp_gas) @ lhv + vent_meoh * lhv[M]
    GJ_t = lambda W: W * S * 3600 / 1e9 / t_per_h
    # ---- carbon and hydrogen bookkeeping ----
    carbon_in = fresh[C]
    carbon_eff = product_meoh / carbon_in
    out = {
        "n_tubes": n_tubes, "t_per_h": t_per_h, "loop_iterations": lp["iterations"], "loop_err": lp["err"],
        "catalyst_t": n_tubes * d.tube.rho_bed * d.tube.area * d.tube.L / 1000,
        "per_pass_co2_conversion": (lp["inlet"][C] - r["F_out"][C]) / lp["inlet"][C],
        "per_pass_carbon_to_methanol": (r["F_out"][M] - lp["inlet"][M]) / lp["inlet"][[C, M, CO]].sum(),
        "recycle_ratio": lp["recycle"].sum() / fresh.sum(),
        "reactor_T_in_C": d.T_in - 273.15, "reactor_T_out_C": r["T_out"] - 273.15, "reactor_T_max_C": r["T_max"] - 273.15,
        "reactor_dP_bar": d.P_loop - r["P_out_bar"], "P_sep_bar": lp["P_sep"],
        "GHSV_per_h": lp["inlet"].sum() * 22.414e-3 * 3600 / (d.tube.area * d.tube.L),
        "STY_kg_per_kgcat_h": t_per_h * 1000 / (n_tubes * d.tube.rho_bed * d.tube.area * d.tube.L),
        "carbon_efficiency": carbon_eff,
        "co2_t_per_t": co2_t, "h2_kg_per_t": h2_kg,
        "water_electrolysis_t_per_t": per_tonne(fresh[H]) * MW[W] / 1000,
        "water_produced_t_per_t": per_tonne(crude[W]) * MW[W] / 1000,
        "o2_t_per_t": per_tonne(fresh[H]) * 0.5 * 31.9988 / 1000,
        "purge_kmol_per_t": per_tonne(lp["purge"].sum()), "lp_gas_kmol_per_t": per_tonne(lp_gas.sum()),
        "carbon_lost_purge_pct": 100 * (lp["purge"][C] + lp["purge"][CO] + lp["purge"][M]) / carbon_in,
        "carbon_lost_lp_gas_pct": 100 * (lp_gas[C] + lp_gas[CO] + lp_gas[M]) / carbon_in,
        "carbon_lost_vent_pct": 100 * (crude[C] + crude[CO] + vent_meoh) / carbon_in,
        "electricity_MWh_per_t": elec,
        "heat_GJ_per_t": {"reactor_steam": GJ_t(q_reactor_pr), "reactor_steam_ideal_gas_ode": GJ_t(q_reactor),
                          "feed_effluent_exchanger": GJ_t(q_fehe),
                          "trim_cooler": GJ_t(q_trim), "reboiler": GJ_t(q_reb), "condenser": GJ_t(q_cond),
                          "co2_intercoolers": cco2["Q_intercool"] / 1e9 * 3600 / t_per_h,
                          "h2_aftercooler": ch2["Q_intercool"] / 1e9 * 3600 / t_per_h,
                          "fuel_gas_lhv": GJ_t(fuel_W)},
        "T_effluent_after_fehe_C": T_x - 273.15, "reactor_energy_closure_pct": 100 * closure,
        "column": {k: (float(v) if not isinstance(v, list) else None) for k, v in col.items() if k != "steps"},
        "column_steps": col["steps"], "crude_meoh_mol_frac": zF,
        "compressors": {"co2_stages": cco2["stages"], "co2_stage_T_out_C": [t - 273.15 for t in cco2["T_stage_out"]],
                        "h2_stages": ch2["stages"], "h2_T_out_C": [t - 273.15 for t in ch2["T_stage_out"]],
                        "circulator_T_out_C": cir["T_out"] - 273.15},
        "lp": lp, "lp_gas": lp_gas, "crude": crude, "vent_meoh": vent_meoh, "scale": S,
        "_raw": {"q_reactor_pr_W": q_reactor_pr, "q_reb_W": q_reb, "q_cond_W": q_cond, "cco2": cco2, "ch2": ch2, "cir": cir,
                 "F_bin": F_bin, "zF": zF, "xD": xD, "xB": xB, "D": D_kmol_s, "product_meoh": product_meoh,
                 "T_top": col["T_top_C"] + 273.15, "T_bottom": col["T_bottom_C"] + 273.15, "T_feed_bubble": col["T_feed_bubble_C"] + 273.15},
    }
    return out
