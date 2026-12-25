"""Reaction thermochemistry from three independent sources.

1. Graaf et al. (1986), Chem. Eng. Sci. 41(11): 2883-2890: empirical equilibrium constants for the
   Cu/ZnO/Al2O3 system, used by the Vanden Bussche & Froment (1996) kinetic model.
2. Ideal-gas formation data and TRC/DIPPR heat capacities (`chemicals` library), integrated with the
   Gibbs-Helmholtz equation.
3. Cantera 3 with GRI-Mech 3.0 NASA polynomials.
All constants are on a 1 bar standard state. K1 in bar^-2, K2 dimensionless.
"""
import numpy as np
from scipy.integrate import quad

from .components import GF_IG, HF_IG, NU, PROPERTIES, R


# ---------------------------------------------------------------- 1. Graaf (1986)
K1_SCALE = 1.0      # sensitivity factor on K1: formation data sit 13-17% above Graaf; varied in the uncertainty analysis


def K_graaf(T):
    """(K1 for CO2 + 3H2 = CH3OH + H2O [bar^-2], K2 for CO2 + H2 = CO + H2O [-])."""
    return K1_SCALE * 10 ** (3066.0 / T - 10.592), 10 ** (-2073.0 / T + 2.029)


# ---------------------------------------------------------------- 2. formation data + Cp
def _dcp(nu, T):
    return sum(nu[i] * PROPERTIES.HeatCapacityGases[i].T_dependent_property(T) for i in range(len(nu)))


def dH_rxn(T, nu):
    """Standard reaction enthalpy at T, J/mol."""
    return float(nu @ HF_IG + quad(lambda t: _dcp(nu, t), 298.15, T)[0])


def dG_rxn(T, nu):
    """Standard reaction Gibbs energy at T from Gibbs-Helmholtz: d(G/T)/dT = -H/T^2, J/mol."""
    g298 = float(nu @ GF_IG)
    integral = quad(lambda t: dH_rxn(t, nu) / t ** 2, 298.15, T)[0]
    return T * (g298 / 298.15 - integral)


def K_formation(T):
    return tuple(float(np.exp(-dG_rxn(T, NU[k]) / (R * T))) for k in range(2))


# ---------------------------------------------------------------- 3. Cantera (GRI-Mech 3.0)
_GAS = None


def _cantera_gas():
    global _GAS
    if _GAS is None:
        import cantera as ct
        lib = {s.name: s for s in ct.Species.list_from_file("gri30.yaml")}
        _GAS = ct.Solution(thermo="ideal-gas", species=[lib[n] for n in ["CO2", "H2", "CH3OH", "H2O", "CO"]])
    return _GAS


def K_cantera(T):
    import cantera as ct
    gas = _cantera_gas()
    gas.TP = T, ct.one_atm
    g = gas.standard_gibbs_RT  # dimensionless, at the 1 atm reference pressure of GRI-Mech
    out = []
    for k in range(2):
        lnK_atm = -float(NU[k] @ g)
        dnu = NU[k].sum()
        # g(1 bar) = g(1 atm) - RT ln(1.01325)  =>  K_bar = K_atm * 1.01325**dnu
        out.append(float(np.exp(lnK_atm) * (ct.one_atm / 1e5) ** dnu))
    return tuple(out)


SOURCES = {"graaf": K_graaf, "formation": K_formation, "cantera": K_cantera}
