"""Equipment cost correlations.

Main method: bare-module costing, Turton et al., Analysis, Synthesis and Design of Chemical Processes
(5th ed.), Appendix A. Purchased cost of the base case (carbon steel, ambient pressure), 2001 USD:
    log10 C0 = K1 + K2 log10 S + K3 (log10 S)^2          CEPCI 397
    C_BM = C0 (B1 + B2 F_M F_P)     or     C_BM = C0 F_BM F_P
Cross-check: Towler & Sinnott, Chemical Engineering Design (2nd ed.), Table 7.2:
    C = a + b S^n     January 2010 USD, US Gulf Coast,   CEPCI 532.9
with the detailed installation factors of their Table 7.5 (fluids processing).
"""
from dataclasses import dataclass

import numpy as np

CEPCI_TURTON = 397.0
CEPCI_TOWLER = 532.9

# K1, K2, K3, S_min, S_max, unit
TURTON = {
    "compressor": (2.2897, 1.3604, -0.1027, 450, 3000, "kW fluid"),
    "drive": (2.4604, 1.4191, -0.1798, 75, 2600, "kW shaft"),
    "hx_fixed": (4.3247, -0.3030, 0.1634, 10, 1000, "m2"),
    "hx_utube": (4.1884, -0.2503, 0.1974, 10, 1000, "m2"),
    "hx_kettle": (4.4646, -0.5277, 0.3955, 10, 100, "m2"),
    "hx_float": (4.8306, -0.8509, 0.3187, 10, 1000, "m2"),
    "vessel_v": (3.4974, 0.4485, 0.1074, 0.3, 520, "m3"),
    "vessel_h": (3.5565, 0.3776, 0.0905, 0.1, 628, "m3"),
    "tray": (2.9949, 0.4465, 0.3961, 0.07, 12.3, "m2"),
    "pump": (3.3892, 0.0536, 0.1538, 1, 300, "kW shaft"),
    "tank": (4.8509, -0.3973, 0.1445, 90, 30000, "m3"),
    "boiler": (6.9617, -1.4800, 0.3161, 1200, 9400, "kW"),
}
B12 = {"hx": (1.63, 1.66), "vessel_v": (2.25, 1.82), "vessel_h": (1.49, 1.52), "pump": (1.89, 1.35)}


def turton_c0(kind, S):
    """Base-condition purchased cost, 2001 USD. Outside the correlation range the cost is scaled from
    the nearest limit with the six-tenths rule. Returns (cost, inside_range)."""
    if kind == "cooling_tower":                 # Turton gives no tower correlation: Towler's, brought to CEPCI 397
        return towler_cost(kind, S) * CEPCI_TURTON / CEPCI_TOWLER, 100 <= S <= 10000
    K1, K2, K3, lo, hi, _ = TURTON[kind]
    s = min(max(S, lo), hi)
    c = 10 ** (K1 + K2 * np.log10(s) + K3 * np.log10(s) ** 2)
    return (c, True) if s == S else (c * (S / s) ** 0.6, False)


def fp_exchanger(P_barg, both_sides=True):
    if P_barg <= 5:
        return 1.0
    C = (0.03881, -0.11272, 0.08183) if both_sides else (-0.00164, -0.00627, 0.0123)
    x = np.log10(P_barg)
    return max(1.0, 10 ** (C[0] + C[1] * x + C[2] * x ** 2))


def fp_vessel(P_barg, D):
    """Turton eq. A.2 (ASME wall, 944 bar allowable stress, weld efficiency 0.9, 3.15 mm corrosion)."""
    if P_barg <= -0.5:
        return 1.25
    t = (P_barg + 1) * D / (2 * (850 - 0.6 * (P_barg + 1))) + 0.00315
    return max(1.0, t / 0.0063)


def fp_pump(P_barg):
    if P_barg <= 10:
        return 1.0
    x = np.log10(P_barg)
    return max(1.0, 10 ** (-0.3935 + 0.3957 * x - 0.00226 * x ** 2))


# ---------------------------------------------------------------- Towler & Sinnott
TOWLER = {
    "compressor_centrifugal": (580000, 20000, 0.6, "kW"),
    "compressor_reciprocating": (260000, 2700, 0.75, "kW"),
    "drive": (-1100, 2100, 0.6, "kW"),
    "hx": (28000, 54, 1.2, "m2"),
    "kettle": (29000, 400, 0.9, "m2"),
    "vessel_v": (11600, 34, 0.85, "kg shell"),
    "vessel_h": (10200, 31, 0.85, "kg shell"),
    "tray": (130, 440, 1.8, "m diameter"),
    "pump": (8000, 240, 0.9, "L/s"),
    "tank": (5800, 1600, 0.7, "m3"),
    "boiler": (124000, 10, 1.0, "kg/h steam"),
    "cooling_tower": (170000, 1500, 0.9, "L/s"),
}
_F = dict(er=0.3, p=0.8, i=0.3, el=0.2, c=0.3, s=0.2, l=0.1)


def towler_cost(kind, S):
    a, b, n, _ = TOWLER[kind]
    return a + b * S ** n


def towler_installed(C, fm=1.0):
    """Installed (ISBL) cost from the purchased carbon-steel cost C and a material factor fm."""
    f = _F
    return C * ((1 + f["p"]) * fm + (f["er"] + f["el"] + f["i"] + f["c"] + f["s"] + f["l"]))


@dataclass
class Item:
    """One line of the equipment list."""
    tag: str
    name: str
    area: str                 # plant section
    size: float
    unit: str
    basis: str                # how the size was calculated
    turton_kind: str
    fm: float = 1.0
    fp: float = 1.0
    fbm: float = None         # direct bare-module factor where Turton gives one
    fbm0: float = None        # same at base conditions
    n: int = 1                # number installed
    towler: tuple = None      # (kind, S)
    towler_fm: float = 1.0
    towler_mult: float = 1.0  # pressure allowance in the cross-check

    def cost(self, cepci):
        """Returns purchased base cost, bare-module cost and base bare-module cost, USD of the cepci date."""
        esc = cepci / CEPCI_TURTON
        c0, ok = turton_c0(self.turton_kind, self.size)
        if self.fbm is not None:
            bm, bm0 = c0 * self.fbm * self.fp, c0 * (self.fbm0 or self.fbm)
        else:
            key = "hx" if self.turton_kind.startswith("hx") else self.turton_kind
            B1, B2 = B12[key]
            bm, bm0 = c0 * (B1 + B2 * self.fm * self.fp), c0 * (B1 + B2)
        tw = 0.0
        if self.towler:
            tw = towler_installed(towler_cost(*self.towler) * self.towler_mult, self.towler_fm) * cepci / CEPCI_TOWLER * self.n
        return {"purchased_usd": c0 * esc * self.n, "bare_module_usd": bm * esc * self.n,
                "bare_module_base_usd": bm0 * esc * self.n, "in_range": ok, "towler_isbl_usd": tw}
