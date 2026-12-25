"""Methanol-water distillation: NRTL vapour-liquid equilibrium and a McCabe-Thiele column design.

VLE: modified Raoult's law, y_i P = x_i gamma_i P_sat,i, with NRTL activity coefficients (ChemSep
parameters shipped with `thermo`: tau_ij = b_ij / T, alpha = 0.2999) and DIPPR vapour pressures.
Validated against the classic 1 atm data set (Perry's Chemical Engineers' Handbook) in tests.
Column duties come from an overall enthalpy balance, not from constant molar overflow.
"""
import numpy as np
from scipy.optimize import brentq

from .components import MW, PROPERTIES
from .flash import molar_enthalpy

B12, B21, ALPHA = -95.13209282738782, 398.95345259688855, 0.2999   # methanol (1) - water (2)
_VP = PROPERTIES.VaporPressures


def gammas(x1, T):
    x2 = 1.0 - x1
    t12, t21 = B12 / T, B21 / T
    G12, G21 = np.exp(-ALPHA * t12), np.exp(-ALPHA * t21)
    lng1 = x2 ** 2 * (t21 * (G21 / (x1 + x2 * G21)) ** 2 + t12 * G12 / (x2 + x1 * G12) ** 2)
    lng2 = x1 ** 2 * (t12 * (G12 / (x2 + x1 * G12)) ** 2 + t21 * G21 / (x1 + x2 * G21) ** 2)
    return np.exp(lng1), np.exp(lng2)


def bubble(x1, P_bar):
    """Bubble temperature (K) and vapour composition y1 at pressure P."""
    P = P_bar * 1e5

    def f(T):
        g1, g2 = gammas(x1, T)
        return x1 * g1 * _VP[2].T_dependent_property(T) + (1 - x1) * g2 * _VP[3].T_dependent_property(T) - P

    T = brentq(f, 250.0, 500.0, xtol=1e-9)
    g1, _ = gammas(x1, T)
    return T, x1 * g1 * _VP[2].T_dependent_property(T) / P


def x_from_y(y1, P_bar):
    return brentq(lambda x: bubble(x, P_bar)[1] - y1, 1e-12, 1 - 1e-12, xtol=1e-14)


def wt_to_mol(w_meoh):
    n1, n2 = w_meoh / MW[2], (1 - w_meoh) / MW[3]
    return n1 / (n1 + n2)


def design_column(F_kmol, zF, xD, xB, P_bar=1.2, R_factor=1.2, T_feed=None):
    """Saturated-liquid feed unless T_feed is given (then q from enthalpies). Total condenser,
    partial reboiler. Returns stages, reflux, duties (kW for kmol/h inputs -> per hour basis)."""
    D = F_kmol * (zF - xB) / (xD - xB)
    B = F_kmol - D
    TF, _ = bubble(zF, P_bar)
    q = 1.0
    # minimum reflux: rectifying line touching the equilibrium curve anywhere between feed and top
    xs = np.linspace(zF, xD - 1e-4, 400)
    slopes = [(xD - bubble(x, P_bar)[1]) / (xD - x) for x in xs]
    LV_min = max(slopes)
    R_min = LV_min / (1 - LV_min)
    R = R_factor * R_min
    # step off stages from the top
    L, V = R * D, (R + 1) * D
    Ls, Vs = L + q * F_kmol, V - (1 - q) * F_kmol
    x, y = xD, xD
    stages, feed_stage = 0, None
    xs_steps = []
    while x > xB and stages < 200:
        x = x_from_y(y, P_bar)
        stages += 1
        xs_steps.append((x, y))
        if feed_stage is None and x <= zF:
            feed_stage = stages
        if x <= xB:
            break
        if feed_stage is None:
            y = (L / V) * x + D * xD / V
        else:
            y = (Ls / Vs) * x - B * xB / Vs
    # enthalpy balance (kJ per kmol of the given flows -> kW if flows are kmol/h / 3600)
    TD, _ = bubble(xD, P_bar)
    TB, _ = bubble(xB, P_bar)
    comp = lambda x1: np.array([0, 0, x1, 1 - x1, 0])
    yD = comp(xD)
    hV_D = molar_enthalpy(TD, P_bar, yD, "V")
    hL_D = molar_enthalpy(TD, P_bar, yD, "L")
    hL_B = molar_enthalpy(TB, P_bar, comp(xB), "L")
    hF = molar_enthalpy(TF if T_feed is None else T_feed, P_bar, comp(zF), "L")
    Q_cond = (R + 1) * D * (hV_D - hL_D)                       # kJ/h if flows are kmol/h (J/mol = kJ/kmol)
    Q_reb = Q_cond + D * hL_D + B * hL_B - F_kmol * hF
    return {"D": D, "B": B, "R_min": R_min, "R": R, "stages_incl_reboiler": stages, "feed_stage": feed_stage,
            "T_top_C": TD - 273.15, "T_bottom_C": TB - 273.15, "T_feed_bubble_C": TF - 273.15,
            "Q_cond_kJ": Q_cond, "Q_reb_kJ": Q_reb, "steps": xs_steps}
