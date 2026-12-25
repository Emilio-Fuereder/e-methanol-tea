"""Quadratic surrogate of the plant model for the Monte Carlo.

One converged plant takes several seconds, too slow for 20,000 draws. 40 Latin-hypercube runs over the three
uncertain physical inputs fit a quadratic for each yield; the fit error is checked on 10 runs left out of the fit.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import qmc

FACTORS = {"eta": (0.45, 0.95), "k1_scale": (1.0, 1.17), "T_sep_C": (30.0, 48.0)}
OUTPUTS = ["h2_kg_per_t", "co2_t_per_t", "loop_mwh_per_t", "recycle_ratio"]


def _run(x):
    from . import thermochem
    from .process import Design, plant
    d = Design()
    d.tube.eta, thermochem.K1_SCALE, d.T_sep = float(x[0]), float(x[1]), float(x[2]) + 273.15
    try:
        p = plant(d)
    finally:
        thermochem.K1_SCALE = 1.0
    e = p["electricity_MWh_per_t"]
    return [p["h2_kg_per_t"], p["co2_t_per_t"], e["total"] - e["electrolysis"], p["recycle_ratio"]]


def sample(n=50, seed=11, workers=2):
    lo, hi = np.array(list(FACTORS.values())).T
    X = qmc.scale(qmc.LatinHypercube(d=3, seed=seed).random(n), lo, hi)
    with ProcessPoolExecutor(workers) as ex:
        Y = list(ex.map(_run, X))
    return pd.DataFrame(np.hstack([X, np.array(Y)]), columns=list(FACTORS) + OUTPUTS)


def _basis(X):
    lo, hi = np.array(list(FACTORS.values())).T
    Z = 2 * (np.asarray(X, float) - lo) / (hi - lo) - 1
    a, b, c = Z.T
    return np.column_stack([np.ones(len(Z)), a, b, c, a * a, b * b, c * c, a * b, a * c, b * c, a ** 3])


class Surrogate:
    def __init__(self, runs, n_fit=40):
        X, Y = runs[list(FACTORS)].to_numpy(), runs[OUTPUTS].to_numpy()
        self.coef, *_ = np.linalg.lstsq(_basis(X[:n_fit]), Y[:n_fit], rcond=None)
        if len(X) > n_fit:
            err = _basis(X[n_fit:]) @ self.coef / Y[n_fit:] - 1
            self.max_error_pct = dict(zip(OUTPUTS, 100 * np.abs(err).max(0)))

    def __call__(self, X):
        return pd.DataFrame(_basis(X) @ self.coef, columns=OUTPUTS)
