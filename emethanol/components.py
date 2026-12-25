"""Component data for CO2 hydrogenation to methanol.

Critical constants, acentric factors, formation properties and ideal-gas heat capacities come from the
`chemicals`/`thermo` libraries (DIPPR / TRC / ATcT-based compilations). Binary interaction parameters
for Peng-Robinson come from the ChemSep database shipped with `thermo`.
"""
import numpy as np
from thermo import ChemicalConstantsPackage
from thermo.interaction_parameters import IPDB

NAMES = ["CO2", "H2", "CH3OH", "H2O", "CO"]
IDS = ["carbon dioxide", "hydrogen", "methanol", "water", "carbon monoxide"]
IDX = {n: i for i, n in enumerate(NAMES)}
N = len(NAMES)

CONSTANTS, PROPERTIES = ChemicalConstantsPackage.from_IDs(IDS)
TC = np.array(CONSTANTS.Tcs)               # K
PC = np.array(CONSTANTS.Pcs)               # Pa
OMEGA = np.array(CONSTANTS.omegas)
MW = np.array(CONSTANTS.MWs)               # g/mol
HF_IG = np.array(CONSTANTS.Hfgs)           # J/mol, ideal gas, 298.15 K
GF_IG = np.array(CONSTANTS.Gfgs)           # J/mol, ideal gas, 298.15 K, 1 bar
KIJ = np.array(IPDB.get_ip_asymmetric_matrix("ChemSep PR", CONSTANTS.CASs, "kij"), dtype=float)

# Reactions: R1 CO2 + 3 H2 <=> CH3OH + H2O ; R2 (reverse water-gas shift) CO2 + H2 <=> CO + H2O
NU = np.array([
    [-1, -3, 1, 1, 0],
    [-1, -1, 0, 1, 1],
], dtype=float)

R = 8.314462618  # J/(mol K)


def cp_ig(T: float) -> np.ndarray:
    """Ideal-gas molar heat capacities, J/(mol K)."""
    return np.array([hc.T_dependent_property(T) for hc in PROPERTIES.HeatCapacityGases])


def h_ig(T: float) -> np.ndarray:
    """Ideal-gas molar enthalpies relative to the elements at 298.15 K, J/mol."""
    return np.array([HF_IG[i] + PROPERTIES.HeatCapacityGases[i].T_dependent_property_integral(298.15, T)
                     for i in range(N)])


def s_ig_std(T: float) -> np.ndarray:
    """Ideal-gas standard molar entropy change from 298.15 K (no mixing, 1 bar), J/(mol K)."""
    return np.array([PROPERTIES.HeatCapacityGases[i].T_dependent_property_integral_over_T(298.15, T)
                     for i in range(N)])


def mass_fractions(moles: np.ndarray) -> np.ndarray:
    m = moles * MW
    return m / m.sum()
