"""Vapour-liquid flash with the Peng-Robinson EOS for both phases (thermo library, ChemSep k_ij).

Used for the high-pressure separator, the let-down flash and phase-stability checks. Enthalpies are
on the thermo library's ideal-gas reference plus EOS departures; the module also exposes an enthalpy
on the same basis as components.h_ig (elements at 298.15 K) for energy balances.
"""
import numpy as np
from thermo import CEOSGas, CEOSLiquid, FlashVL, PRMIX

from .components import CONSTANTS, HF_IG, KIJ, PROPERTIES, h_ig
from .eos import PengRobinson

_EOS_KW = {"Pcs": CONSTANTS.Pcs, "Tcs": CONSTANTS.Tcs, "omegas": CONSTANTS.omegas, "kijs": KIJ.tolist()}
_GAS = CEOSGas(PRMIX, eos_kwargs=_EOS_KW, HeatCapacityGases=PROPERTIES.HeatCapacityGases)
_LIQ = CEOSLiquid(PRMIX, eos_kwargs=_EOS_KW, HeatCapacityGases=PROPERTIES.HeatCapacityGases)
FLASHER = FlashVL(CONSTANTS, PROPERTIES, liquid=_LIQ, gas=_GAS)
_PR = PengRobinson()


def tp_flash(T, P_bar, z):
    """Isothermal flash. Returns vapour fraction, vapour and liquid mole fractions."""
    z = np.asarray(z, float)
    z = z / z.sum()
    res = FLASHER.flash(T=T, P=P_bar * 1e5, zs=z.tolist())
    liquids = getattr(res, "liquids", []) or []
    if res.gas is not None and len(liquids) > 0:
        return float(res.VF), np.array(res.gas.zs), np.array(liquids[0].zs)
    if res.gas is not None:
        return 1.0, z.copy(), np.full_like(z, np.nan)
    return 0.0, np.full_like(z, np.nan), z.copy()


def hvap(T):
    """DIPPR enthalpy of vaporisation, J/mol (zero above a component's critical temperature)."""
    return np.array([PROPERTIES.EnthalpyVaporizations[i].T_dependent_property(T) or 0.0 for i in range(len(HF_IG))])


CONDENSABLE = np.array([0, 0, 1, 1, 0], dtype=float)  # methanol and water


def molar_enthalpy(T, P_bar, x, phase):
    """J/mol on the elements-at-298 K basis.
    Vapour: ideal-gas enthalpy + Peng-Robinson departure.
    Liquid: ideal-gas enthalpy minus DIPPR heats of vaporisation of methanol and water (ideal solution;
    PR liquid enthalpies overstate the latent heat of these polar liquids by 3-7%). Dissolved gases carry
    their ideal-gas enthalpy (heat of solution neglected, <1% of the stream enthalpy change)."""
    x = np.asarray(x, float)
    x = x / x.sum()
    if phase == "V":
        return float(x @ h_ig(T) + _PR.h_residual(T, P_bar * 1e5, x, "V"))
    return float(x @ h_ig(T) - x @ (CONDENSABLE * hvap(T)))


def stream_enthalpy(T, P_bar, moles):
    """Total enthalpy (J) of a stream that may be two-phase; flash decides the split."""
    moles = np.asarray(moles, float)
    n = moles.sum()
    vf, y, x = tp_flash(T, P_bar, moles)
    H = 0.0
    if vf > 0:
        H += vf * n * molar_enthalpy(T, P_bar, y, "V")
    if vf < 1:
        H += (1 - vf) * n * molar_enthalpy(T, P_bar, x, "L")
    return H, vf
