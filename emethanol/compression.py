"""Multistage intercooled compression with real-gas properties.

Pure CO2 and pure H2: CoolProp reference equations of state (Span-Wagner for CO2, Leachman for normal
hydrogen). Mixed recycle gas: ideal-gas isentropic relation with the mixture heat-capacity ratio
(the circulator ratio is only ~1.05, so the error is negligible).
"""
import CoolProp.CoolProp as CP
import numpy as np

from .components import cp_ig

ETA_IS = 0.78      # isentropic efficiency per stage (assumption; 0.75-0.85 is typical)
ETA_DRIVE = 0.95   # motor and gearbox efficiency (assumption)
MAX_RATIO = 3.2    # pressure ratio per stage (assumption)


def pure_compression(fluid, P_in_bar, P_out_bar, T_in, T_cool=313.15, n_mol_s=1.0):
    """Returns electric power (W), number of stages, intercooler duty (W) and the stage outlet
    temperatures, for n_mol_s of the pure fluid. Gas is cooled to T_cool after every stage,
    including the last one (the loop feed is reheated in the feed-effluent exchanger)."""
    M = CP.PropsSI("M", fluid)                       # kg/mol
    mdot = n_mol_s * M
    n = max(1, int(np.ceil(np.log(P_out_bar / P_in_bar) / np.log(MAX_RATIO))))
    r = (P_out_bar / P_in_bar) ** (1.0 / n)
    P, T = P_in_bar * 1e5, T_in
    W, Qc, T_out, Q_stages = 0.0, 0.0, [], []
    for k in range(n):
        h1 = CP.PropsSI("H", "T", T, "P", P, fluid)
        s1 = CP.PropsSI("S", "T", T, "P", P, fluid)
        P2 = P * r
        h2s = CP.PropsSI("H", "P", P2, "S", s1, fluid)
        h2 = h1 + (h2s - h1) / ETA_IS
        T2 = CP.PropsSI("T", "P", P2, "H", h2, fluid)
        W += mdot * (h2 - h1)
        hc = CP.PropsSI("H", "T", T_cool, "P", P2, fluid)
        Qc += mdot * (h2 - hc)
        Q_stages.append(mdot * (h2 - hc))
        T_out.append(T2)
        P, T = P2, T_cool
    return {"W_elec": W / ETA_DRIVE, "W_shaft": W, "stages": n, "ratio": r, "Q_intercool": Qc, "T_stage_out": T_out,
            "Q_stages": Q_stages}


def mixture_compression(moles_s, P_in_bar, P_out_bar, T_in):
    """Single-stage compression of a gas mixture (ideal-gas isentropic relation)."""
    n = np.sum(moles_s)
    y = np.asarray(moles_s) / n
    cp = y @ cp_ig(T_in)
    k = cp / (cp - 8.314462618)
    T2s = T_in * (P_out_bar / P_in_bar) ** ((k - 1) / k)
    T2 = T_in + (T2s - T_in) / ETA_IS
    W = n * cp * (T2 - T_in)
    return {"W_elec": W / ETA_DRIVE, "W_shaft": W, "T_out": T2}
