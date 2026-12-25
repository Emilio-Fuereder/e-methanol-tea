"""Step 1: how much methanol does chemistry allow in one pass? Equilibrium for ideal and real gas."""
import json

import CoolProp.CoolProp as CP
import numpy as np
import pandas as pd
from thermo import PRMIX

from common import EQUILIBRIUM as OUT
from emethanol import equilibrium as eq
from emethanol.components import KIJ, NAMES, NU, OMEGA, PC, TC
from emethanol.eos import PengRobinson
from emethanol.flash import tp_flash
from emethanol.thermochem import K_cantera, K_formation, K_graaf, dH_rxn, dG_rxn


def main():
    pr = PengRobinson()
    summary = {}

    # 1. Reaction enthalpies and equilibrium constants from three sources
    rows = []
    for T in np.arange(473.15, 603.15, 25.0):
        g, f, c = K_graaf(T), K_formation(T), K_cantera(T)
        rows.append({"T_C": round(T - 273.15), "dH_R1_kJ": dH_rxn(T, NU[0]) / 1e3, "dH_R2_kJ": dH_rxn(T, NU[1]) / 1e3,
                     "dG_R1_kJ": dG_rxn(T, NU[0]) / 1e3, "dG_R2_kJ": dG_rxn(T, NU[1]) / 1e3,
                     "K1_graaf": g[0], "K1_formation": f[0], "K1_cantera": c[0],
                     "K2_graaf": g[1], "K2_formation": f[1], "K2_cantera": c[1]})
    K = pd.DataFrame(rows)
    K["K1_graaf_vs_formation_pct"] = 100 * (K.K1_graaf / K.K1_formation - 1)
    K["K2_graaf_vs_formation_pct"] = 100 * (K.K2_graaf / K.K2_formation - 1)
    K.round(6).to_csv(OUT / "K_comparison.csv", index=False)
    summary["dH298_kJ_per_mol"] = {"R1": round(dH_rxn(298.15, NU[0]) / 1e3, 2), "R2": round(dH_rxn(298.15, NU[1]) / 1e3, 2)}
    summary["K1_graaf_vs_formation_pct_range"] = [round(K.K1_graaf_vs_formation_pct.min(), 1), round(K.K1_graaf_vs_formation_pct.max(), 1)]

    # 2. EOS validation: own PR vs thermo PRMIX (same model) vs CoolProp reference EOS (pure fluids)
    val = []
    y = np.array([0.20, 0.60, 0.05, 0.05, 0.10])
    for T, P in [(493.15, 78e5), (523.15, 78e5), (313.15, 75e5)]:
        mine = pr.lnphi(T, P, y, "V")
        ref = PRMIX(Tcs=list(TC), Pcs=list(PC), omegas=list(OMEGA), kijs=KIJ.tolist(), zs=list(y), T=T, P=P).lnphis_g
        val.append({"test": f"mixture lnphi, {T - 273.15:.0f} C, {P / 1e5:.0f} bar", "max_abs_diff": float(np.max(np.abs(mine - np.array(ref))))})
    for fluid, idx, T, P in [("CO2", 0, 523.15, 78e5), ("CO2", 0, 313.15, 50e5), ("Hydrogen", 1, 523.15, 78e5), ("Water", 3, 523.15, 20e5), ("Methanol", 2, 523.15, 20e5)]:
        z = np.zeros(5); z[idx] = 1
        st = CP.AbstractState("HEOS", fluid); st.update(CP.PT_INPUTS, P, T)
        val.append({"test": f"pure {fluid} phi, {T - 273.15:.0f} C, {P / 1e5:.0f} bar",
                    "pr": float(np.exp(pr.lnphi(T, P, z, "V")[idx])), "coolprop_reference": float(st.fugacity_coefficient(0))})
    pd.DataFrame(val).to_csv(OUT / "eos_validation.csv", index=False)

    # 3. Equilibrium maps: ideal gas vs Peng-Robinson (Graaf constants), plus phase-stability check
    feed = np.array([1.0, 3.0, 0, 0, 0])
    grid = []
    for P in [30, 50, 78, 100]:
        for Tc in range(180, 301, 10):
            T = Tc + 273.15
            ide = eq.solve(T, P, feed, "graaf", real_gas=False)
            rg = eq.solve(T, P, feed, "graaf", real_gas=True)
            fo = eq.solve(T, P, feed, "formation", real_gas=True)
            vf, _, _ = tp_flash(T, P, rg["moles"])
            grid.append({"T_C": Tc, "P_bar": P,
                         "conv_ideal": ide["co2_conversion"], "yield_ideal": ide["methanol_yield"], "sel_ideal": ide["methanol_selectivity"],
                         "conv_pr": rg["co2_conversion"], "yield_pr": rg["methanol_yield"], "sel_pr": rg["methanol_selectivity"],
                         "yield_pr_formationK": fo["methanol_yield"], "vapour_fraction_at_equilibrium": vf})
    G = pd.DataFrame(grid)
    G.round(5).to_csv(OUT / "equilibrium_map.csv", index=False)
    at = G[(G.P_bar == 78)].set_index("T_C")
    summary["yield_78bar"] = {str(t): {"ideal": round(at.loc[t, "yield_ideal"], 4), "pr": round(at.loc[t, "yield_pr"], 4)} for t in (220, 250, 280)}
    summary["two_phase_region"] = G[G.vapour_fraction_at_equilibrium < 0.999][["T_C", "P_bar", "vapour_fraction_at_equilibrium"]].round(3).to_dict("records")

    # 4. H2/CO2 ratio at 250 C, 78 bar (Peng-Robinson)
    ratio = []
    for rr in [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
        r = eq.solve(523.15, 78, np.array([1.0, rr, 0, 0, 0]), "graaf", real_gas=True)
        ratio.append({"H2_to_CO2": rr, "co2_conversion": r["co2_conversion"], "methanol_yield": r["methanol_yield"], "selectivity": r["methanol_selectivity"]})
    pd.DataFrame(ratio).round(4).to_csv(OUT / "h2_co2_ratio.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    y = summary["yield_78bar"]["250"]
    print(f"step 1: equilibrium yield at 250 C and 78 bar: {y['ideal']:.1%} ideal gas, {y['pr']:.1%} real gas")

if __name__ == "__main__":
    main()
