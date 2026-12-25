"""Peng-Robinson (1976) equation of state for mixtures, written out so every term can be checked.

van der Waals one-fluid mixing rules with binary interaction parameters k_ij.
Validated against `thermo`'s PRMIX and CoolProp in tests/test_eos.py.
"""
import numpy as np

from .components import KIJ, OMEGA, PC, R, TC

SQ2 = np.sqrt(2.0)


class PengRobinson:
    def __init__(self, Tc=TC, Pc=PC, omega=OMEGA, kij=KIJ):
        self.Tc, self.Pc, self.omega = np.asarray(Tc), np.asarray(Pc), np.asarray(omega)
        self.kij = np.asarray(kij)
        self.kappa = 0.37464 + 1.54226 * self.omega - 0.26992 * self.omega ** 2
        self.ac = 0.45724 * R ** 2 * self.Tc ** 2 / self.Pc
        self.b = 0.07780 * R * self.Tc / self.Pc

    def pure_a(self, T):
        sqrt_alpha = 1.0 + self.kappa * (1.0 - np.sqrt(T / self.Tc))
        a = self.ac * sqrt_alpha ** 2
        da = -self.ac * self.kappa * sqrt_alpha / np.sqrt(T * self.Tc)  # d a_i / dT
        return a, da

    def mix(self, T, y):
        y = np.asarray(y, float)
        a_i, da_i = self.pure_a(T)
        sq = np.sqrt(np.outer(a_i, a_i))
        aij = (1.0 - self.kij) * sq
        a = y @ aij @ y
        # d(a_ij)/dT
        with np.errstate(divide="ignore", invalid="ignore"):
            daij = (1.0 - self.kij) * 0.5 * (np.outer(da_i, a_i) + np.outer(a_i, da_i)) / sq
        da = y @ daij @ y
        b = y @ self.b
        return a, b, aij, da

    @staticmethod
    def _roots(A, B):
        coeffs = [1.0, -(1.0 - B), A - 3.0 * B ** 2 - 2.0 * B, -(A * B - B ** 2 - B ** 3)]
        r = np.roots(coeffs)
        real = np.sort(r[np.abs(r.imag) < 1e-9].real)
        return real[real > B]

    def Z(self, T, P, y, phase="V"):
        a, b, _, _ = self.mix(T, y)
        A = a * P / (R * T) ** 2
        B = b * P / (R * T)
        z = self._roots(A, B)
        return (z.max() if phase == "V" else z.min()), A, B

    def lnphi(self, T, P, y, phase="V"):
        """ln fugacity coefficients. T in K, P in Pa."""
        y = np.asarray(y, float) / np.sum(y)
        a, b, aij, _ = self.mix(T, y)
        Z, A, B = self.Z(T, P, y, phase)
        bi_b = self.b / b
        sum_a = (aij @ y) / a
        L = np.log((Z + (1 + SQ2) * B) / (Z + (1 - SQ2) * B))
        return bi_b * (Z - 1.0) - np.log(Z - B) - A / (2 * SQ2 * B) * (2.0 * sum_a - bi_b) * L

    def h_residual(self, T, P, y, phase="V"):
        """Residual (departure) molar enthalpy H - H_ig, J/mol."""
        y = np.asarray(y, float) / np.sum(y)
        a, b, _, da = self.mix(T, y)
        Z, A, B = self.Z(T, P, y, phase)
        L = np.log((Z + (1 + SQ2) * B) / (Z + (1 - SQ2) * B))
        return R * T * (Z - 1.0) + (T * da - a) / (2 * SQ2 * b) * L

    def molar_volume(self, T, P, y, phase="V"):
        Z, _, _ = self.Z(T, P, y, phase)
        return Z * R * T / P  # m3/mol
