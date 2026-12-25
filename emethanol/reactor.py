"""Multitubular boiling-water-cooled methanol reactor (Lurgi type).

One-dimensional pseudo-homogeneous plug-flow model of a single catalyst-filled tube:
    dF_i/dz = A rho_b eta sum_k nu_ki r_k
    dT/dz   = [A rho_b eta sum_k (-dH_k) r_k - U pi D (T - T_cool)] / sum_i F_i cp_i
    dP/dz   = -Ergun
    dQ/dz   = U pi D (T - T_cool)          (heat raised as steam on the shell side)
Kinetics: Vanden Bussche & Froment (1996). Wall heat transfer: Leva's correlation for packed tubes
being cooled, h_w D/k = 3.50 Re_p^0.7 exp(-4.6 d_p/D), in series with boiling water and the tube wall.
Gas viscosity and conductivity: Cantera mixture-averaged transport (GRI-Mech 3.0 data).
"""
from dataclasses import dataclass

import cantera as ct
import numpy as np
from scipy.integrate import solve_ivp

from .components import MW, NAMES, NU, R, cp_ig, h_ig
from .eos import PengRobinson
from .kinetics import rates

_PR = PengRobinson()
_LIB = {s.name: s for s in ct.Species.list_from_file("gri30.yaml")}
_TRANS = ct.Solution(thermo="ideal-gas", transport_model="mixture-averaged", species=[_LIB[n] for n in NAMES])


@dataclass
class TubeDesign:
    D: float = 0.038          # tube inner diameter, m (assumption: typical of tubular methanol converters)
    L: float = 7.0            # tube length, m (assumption)
    wall: float = 0.0025      # wall thickness, m; carbon steel k_w = 45 W/m/K
    d_p: float = 0.0054       # catalyst pellet equivalent diameter, m (5.4 mm tablets)
    eps: float = 0.39         # bed voidage
    rho_bed: float = 1140.0   # catalyst bulk density, kg/m3 (assumption)
    eta: float = 0.70         # pellet effectiveness factor applied to the intrinsic rates (assumption)
    h_boil: float = 5000.0    # boiling-water coefficient on the shell side, W/m2/K (assumption)
    heat_scale: float = 1.0   # factor on the heat of reaction; 1.058 reproduces the Peng-Robinson heat
    T_cool: float = 518.15    # shell-side boiling water temperature, K (245 C, about 36 bar steam)

    @property
    def area(self):
        return np.pi * self.D ** 2 / 4


def gas_transport(T, P_pa, y):
    _TRANS.TPX = T, P_pa, y
    return _TRANS.viscosity, _TRANS.thermal_conductivity


def wall_coefficient(T, P_pa, y, G, td: TubeDesign):
    mu, k = gas_transport(T, P_pa, y)
    re_p = G * td.d_p / mu
    h_w = 3.50 * (k / td.D) * re_p ** 0.7 * np.exp(-4.6 * td.d_p / td.D)
    D_o = td.D + 2 * td.wall
    U = 1.0 / (1.0 / h_w + td.D * np.log(D_o / td.D) / (2 * 45.0) + td.D / (D_o * td.h_boil))
    return U, h_w, re_p


def simulate_tube(F_in, T_in, P_in_bar, td: TubeDesign, n_points=141, adiabatic=False):
    """F_in: mol/s per tube (NAMES order). Returns a dict with axial profiles and outlet."""
    F_in = np.asarray(F_in, float)
    A = td.area

    def rhs(z, s):
        F = np.maximum(s[:5], 1e-14)
        T = min(max(s[5], 350.0), 800.0)   # guards against trial steps of the stiff solver
        P = max(s[6], 1e6)
        Ft = F.sum()
        y = F / Ft
        p = y * P / 1e5
        r1, r2 = rates(T, p)
        rr = td.eta * td.rho_bed * A * np.array([r1, r2])
        dF = NU.T @ rr
        h = h_ig(T)
        dH = NU @ h                                 # J/mol, reaction enthalpies at T
        cp_mix = F @ cp_ig(T)                       # W/K
        G = (F @ MW) / 1000.0 / A                   # kg/m2/s
        if adiabatic:
            q_wall = 0.0
        else:
            U, _, _ = wall_coefficient(T, P, y, G, td)
            q_wall = U * np.pi * td.D * (T - td.T_cool)
        dT = (-td.heat_scale * (dH @ rr) - q_wall) / cp_mix
        Z = _PR.Z(T, P, y, "V")[0]
        rho = P * (y @ MW) / 1000.0 / (Z * R * T)
        mu, _ = gas_transport(T, P, y)
        u = G / rho
        dP = -(150.0 * mu * (1 - td.eps) ** 2 / (td.eps ** 3 * td.d_p ** 2) * u
               + 1.75 * rho * (1 - td.eps) / (td.eps ** 3 * td.d_p) * u ** 2)
        return np.concatenate([dF, [dT, dP, q_wall]])

    s0 = np.concatenate([F_in, [T_in, P_in_bar * 1e5, 0.0]])
    zs = np.linspace(0, td.L, n_points)
    sol = solve_ivp(rhs, (0, td.L), s0, method="LSODA", t_eval=zs, rtol=1e-7, atol=1e-10, max_step=0.05)
    if not sol.success:
        raise RuntimeError(sol.message)
    F = sol.y[:5].T
    T = sol.y[5]
    P = sol.y[6] / 1e5
    Q = sol.y[7]
    return {"z": sol.t, "F": F, "T": T, "P_bar": P, "Q_removed_W": float(Q[-1]), "F_out": F[-1], "T_out": T[-1],
            "P_out_bar": P[-1], "T_max": T.max(), "z_Tmax": sol.t[np.argmax(T)], "Q_profile_W": Q}
