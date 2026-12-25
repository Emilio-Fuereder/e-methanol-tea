"""Method checks against independent references. Used by tests/ and written by step 2.

1. Peng-Robinson fugacity coefficients vs the `thermo` library's PRMIX (same model, independent code).
2. Equilibrium solver vs Cantera's Gibbs-energy minimisation (same thermodynamic data, different algorithm).
3. NRTL methanol-water VLE vs measured data at 1 atm (DECHEMA).
4. Pinch problem table vs the textbook four-stream example.
"""
import numpy as np

from .components import KIJ, NAMES, OMEGA, PC, TC
from .distillation import bubble
from .eos import PengRobinson
from .pinch import problem_table

# Methanol (x, y mole fractions) - water at 1.0 atm: T (C), x, y.
# Gmehling & Onken (1977), Vapor-Liquid Equilibrium Data Collection, DECHEMA Chemistry Data Series I/1, p. 60,
# as tabulated in Duncan & Reimer (2019), Chemical Engineering Design and Analysis, 2nd ed., Cambridge UP
# (https://duncan.cbe.cornell.edu/Graphs/Chp4graphs/4-19.pdf). Pure-component end points excluded.
VLE_1ATM = [
    (98.4, 0.012, 0.068), (96.9, 0.020, 0.121), (95.8, 0.026, 0.159), (95.1, 0.033, 0.188),
    (94.1, 0.036, 0.215), (92.2, 0.053, 0.275), (90.0, 0.074, 0.356), (88.6, 0.087, 0.395),
    (86.9, 0.108, 0.440), (85.4, 0.129, 0.488), (83.4, 0.164, 0.537), (82.0, 0.191, 0.572),
    (79.1, 0.268, 0.648), (78.1, 0.294, 0.666), (76.5, 0.352, 0.704), (75.3, 0.402, 0.734),
    (74.2, 0.454, 0.760), (73.2, 0.502, 0.785), (72.0, 0.563, 0.812), (70.9, 0.624, 0.835),
    (69.2, 0.717, 0.877), (68.1, 0.790, 0.910), (67.2, 0.843, 0.930), (66.9, 0.857, 0.939),
    (65.7, 0.938, 0.971),
]

# Four-stream example (Linnhoff et al. 1982; Kemp 2007, Pinch Analysis and Process Integration, 2nd ed.,
# ch. 2): supply T, target T (C), CP (kW/K). Known answer at dTmin = 10 K: 20 kW hot, 60 kW cold utility,
# pinch at 85 C shifted (90 C hot / 80 C cold).
KEMP_HOT = {"H1": (170.0, 60.0, 3.0), "H2": (150.0, 30.0, 1.5)}
KEMP_COLD = {"C1": (20.0, 135.0, 2.0), "C2": (80.0, 140.0, 4.0)}


def eos_vs_thermo():
    from thermo import PRMIX
    pr = PengRobinson()
    cases = [(493.15, 78e5, [0.18, 0.76, 0.02, 0.02, 0.02]),
             (523.15, 78e5, [0.15, 0.74, 0.04, 0.04, 0.03]),
             (313.15, 75e5, [0.16, 0.80, 0.004, 0.001, 0.035])]
    worst = 0.0
    for T, P, y in cases:
        y = np.array(y) / np.sum(y)
        ref = PRMIX(Tcs=list(TC), Pcs=list(PC), omegas=list(OMEGA), kijs=KIJ.tolist(), zs=list(y), T=T, P=P).lnphis_g
        worst = max(worst, float(np.max(np.abs(pr.lnphi(T, P, y, "V") - np.array(ref)))))
    return {"max_abs_lnphi_diff": worst, "cases": len(cases)}


def equilibrium_vs_cantera(states=((473.15, 50.0), (523.15, 78.0), (553.15, 100.0), (573.15, 30.0))):
    """Ideal-gas equilibrium from our extent solver (Cantera K values) vs Cantera's own
    element-potential Gibbs minimisation over the same five species."""
    import cantera as ct
    from . import equilibrium as eq
    from .thermochem import _cantera_gas
    gas = _cantera_gas()
    feed = np.array([1.0, 3.0, 0.0, 0.0, 0.0])
    worst, rows = 0.0, []
    for T, P in states:
        ours = eq.solve(T, P, feed, K_source="cantera", real_gas=False)["y"]
        gas.TPX = T, P * 1e5, dict(zip(NAMES, feed))
        gas.equilibrate("TP")
        theirs = np.array([gas.X[gas.species_index(n)] for n in NAMES])
        d = float(np.max(np.abs(ours - theirs)))
        worst = max(worst, d)
        rows.append({"T_C": T - 273.15, "P_bar": P, "y_methanol_ours": ours[2], "y_methanol_cantera": theirs[2], "max_abs_dy": d})
    return {"max_abs_dy": worst, "rows": rows}


def vle_vs_data(P_bar=1.01325):
    dy, dT = [], []
    for T_C, x, y in VLE_1ATM:
        Tb, yb = bubble(x, P_bar)
        dy.append(yb - y)
        dT.append(Tb - 273.15 - T_C)
    dy, dT = np.array(dy), np.array(dT)
    return {"n": len(dy), "mean_abs_dy": float(np.mean(np.abs(dy))), "max_abs_dy": float(np.max(np.abs(dy))),
            "mean_abs_dT_K": float(np.mean(np.abs(dT))), "max_abs_dT_K": float(np.max(np.abs(dT))),
            "bias_dy": float(np.mean(dy))}


def pinch_kemp(dTmin=10.0):
    hot = {k: [(a, b, cp * abs(a - b))] for k, (a, b, cp) in KEMP_HOT.items()}
    cold = {k: [(a, b, cp * abs(a - b))] for k, (a, b, cp) in KEMP_COLD.items()}
    r = problem_table(hot, cold, dTmin)
    return {"Q_hot_min_kW": r["Q_hot_min"], "Q_cold_min_kW": r["Q_cold_min"], "T_pinch_shifted_C": r["T_pinch_shifted"]}


def all_checks():
    return {"eos_vs_thermo": eos_vs_thermo(), "equilibrium_vs_cantera": equilibrium_vs_cantera(),
            "vle_vs_data": vle_vs_data(), "pinch_kemp": pinch_kemp()}
