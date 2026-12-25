"""Vanden Bussche & Froment (1996) kinetics for Cu/ZnO/Al2O3, J. Catal. 161: 1-10.

    r_MeOH = k1 pCO2 pH2 [1 - pH2O pMeOH / (K1 pH2^3 pCO2)] / beta^3      mol/(kg_cat s)
    r_RWGS = k5 pCO2 [1 - K3* pH2O pCO / (pCO2 pH2)] / beta
    beta   = 1 + KA pH2O/pH2 + KB sqrt(pH2) + KC pH2O
Partial pressures in bar. k = A exp(B / RT). Equilibrium constants from Graaf et al. (1986), as in the
original model: K1 for CO2 + 3 H2 = CH3OH + H2O; K3* = 1/K_RWGS (the water-gas shift constant).
"""
import numpy as np

from .components import IDX, R
from .thermochem import K_graaf

PARAMS = {  # (A, B in J/mol)
    "k1": (1.07, 36696.0),          # k'5a K'2 K3 K4 KH2, mol/(kg s bar^2)
    "k5": (1.22e10, -94765.0),      # k'1, mol/(kg s bar)
    "KA": (3453.38, 0.0),           # KH2O / (K8 K9 KH2), dimensionless
    "KB": (0.499, 17197.0),         # sqrt(KH2), bar^-0.5
    "KC": (6.62e-11, 124119.0),     # KH2O, bar^-1
}
_C, _H, _M, _W, _CO = (IDX[s] for s in ["CO2", "H2", "CH3OH", "H2O", "CO"])


def _k(name, T):
    A, B = PARAMS[name]
    return A * np.exp(B / (R * T))


def rates(T, p):
    """p: partial pressures in bar (NAMES order). Returns (r_MeOH, r_RWGS) in mol/(kg_cat s)."""
    pC, pH, pM, pW, pCO = (max(p[i], 1e-12) for i in (_C, _H, _M, _W, _CO))
    K1, K2 = K_graaf(T)          # K2 = K_RWGS
    beta = 1.0 + _k("KA", T) * pW / pH + _k("KB", T) * np.sqrt(pH) + _k("KC", T) * pW
    r1 = _k("k1", T) * pC * pH * (1.0 - pW * pM / (K1 * pH ** 3 * pC)) / beta ** 3
    r2 = _k("k5", T) * pC * (1.0 - pW * pCO / (K2 * pC * pH)) / beta
    return r1, r2
