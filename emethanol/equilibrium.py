"""Chemical equilibrium of CO2 hydrogenation (R1 methanol synthesis, R2 reverse water-gas shift).

Unknowns are the two reaction extents. The RWGS extent is found by bracketing for a given methanol extent
(its reaction quotient is monotonic), and the methanol extent by bracketing the outer equation, so the
solver cannot wander outside the region where every mole number is positive. Fugacity coefficients
(Peng-Robinson) are updated by successive substitution until they stop changing.
"""
import numpy as np
from scipy.optimize import brentq

from .components import IDX, NU
from .eos import PengRobinson
from .thermochem import SOURCES

_PR = PengRobinson()
TINY = 1e-12


def _moles(n0, x1, x2):
    return n0 + NU[0] * x1 + NU[1] * x2


def _lnQ(n, P_bar, lnphi, k):
    y = n / n.sum()
    lnf = np.log(np.maximum(y, 1e-300)) + lnphi
    return float(NU[k] @ lnf + NU[k].sum() * np.log(P_bar))


def solve(T, P_bar, feed, K_source="graaf", real_gas=True, tol=1e-10, max_iter=100):
    """Equilibrium composition. feed: array of moles in NAMES order. Returns dict."""
    n0 = np.asarray(feed, float)
    K1, K2 = SOURCES[K_source](T)
    lnK1, lnK2 = np.log(K1), np.log(K2)
    lnphi = np.zeros(len(n0))
    C, H, M, W, CO = (IDX[s] for s in ["CO2", "H2", "CH3OH", "H2O", "CO"])

    def x2_given_x1(x1):
        lo = max(-n0[CO], -(n0[W] + x1)) + TINY          # CO and H2O must stay positive
        hi = min(n0[C] - x1, n0[H] - 3 * x1) - TINY      # CO2 and H2 must stay positive
        f = lambda x2: _lnQ(_moles(n0, x1, x2), P_bar, lnphi, 1) - lnK2
        a, b = lo + 1e-14, hi - 1e-14
        fa, fb = f(a), f(b)
        if fa > 0:   # shift equilibrium would need CO below zero: constrained at the bound
            return a
        if fb < 0:
            return b
        return brentq(f, a, b, xtol=1e-15, rtol=1e-13, maxiter=500)

    def outer(x1):
        x2 = x2_given_x1(x1)
        return _lnQ(_moles(n0, x1, x2), P_bar, lnphi, 0) - lnK1

    for it in range(max_iter):
        lo1 = -n0[M] + TINY
        hi1 = min(n0[C], n0[H] / 3.0) - 1e-9
        x1 = brentq(outer, lo1 + 1e-12, hi1 - 1e-12, xtol=1e-15, rtol=1e-13, maxiter=500)
        x2 = x2_given_x1(x1)
        n = _moles(n0, x1, x2)
        if not real_gas:
            break
        new = _PR.lnphi(T, P_bar * 1e5, n / n.sum(), "V")
        if np.max(np.abs(new - lnphi)) < tol:
            lnphi = new
            break
        lnphi = new
    y = n / n.sum()
    co2_conv = (n0[C] - n[C]) / n0[C]
    carbon_in = n0[C] + n0[M] + n0[CO]
    return {
        "T_K": T, "P_bar": P_bar, "x1": x1, "x2": x2, "moles": n, "y": y, "lnphi": lnphi,
        "co2_conversion": co2_conv,
        "methanol_selectivity": (n[M] - n0[M]) / max(n0[C] - n[C], 1e-30),
        "methanol_yield": (n[M] - n0[M]) / n0[C],
        "carbon_to_methanol": n[M] / carbon_in,
        "iterations": it + 1,
    }
