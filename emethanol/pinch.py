"""Pinch analysis: problem-table algorithm with streams described by piecewise-linear T-H segments.

Each stream is a list of (T_start, T_end, Q) segments with Q > 0 in kW. Hot streams cool from
T_start to T_end; cold streams heat from T_start to T_end. Isothermal duties (boiling, condensing)
use a 0.5 K span. Linnhoff & Hindmarsh (1983), Chem. Eng. Sci. 38(5): 745-763.
"""
import numpy as np


def _cp(seg):
    t1, t2, q = seg
    return q / abs(t1 - t2)


def problem_table(hot, cold, dTmin=10.0):
    """hot, cold: dict name -> list of segments. Returns minimum utilities and the pinch."""
    shifted = []  # (T_hi, T_lo, CP signed): hot shifted down, cold shifted up
    for segs in hot.values():
        for s in segs:
            hi, lo = max(s[0], s[1]) - dTmin / 2, min(s[0], s[1]) - dTmin / 2
            shifted.append((hi, lo, _cp(s)))
    for segs in cold.values():
        for s in segs:
            hi, lo = max(s[0], s[1]) + dTmin / 2, min(s[0], s[1]) + dTmin / 2
            shifted.append((hi, lo, -_cp(s)))
    bounds = sorted({b for seg in shifted for b in seg[:2]}, reverse=True)
    cascade, heat = [0.0], 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        net = sum(cp for hi, lo, cp in shifted if hi >= a - 1e-9 and lo <= b + 1e-9)
        heat += net * (a - b)
        cascade.append(heat)
    cascade = np.array(cascade)
    q_hot = max(0.0, -cascade.min())
    feasible = cascade + q_hot
    i_pinch = int(np.argmin(feasible))
    return {"Q_hot_min": q_hot, "Q_cold_min": feasible[-1], "T_pinch_shifted": bounds[i_pinch],
            "bounds": bounds, "cascade": feasible.tolist()}


def composite(streams):
    """Composite curve points (T, cumulative H) from a dict of segments."""
    segs = [(min(s[0], s[1]), max(s[0], s[1]), _cp(s)) for v in streams.values() for s in v]
    Ts = sorted({t for lo, hi, _ in segs for t in (lo, hi)})
    H = [0.0]
    for a, b in zip(Ts[:-1], Ts[1:]):
        H.append(H[-1] + sum(cp for lo, hi, cp in segs if lo <= a + 1e-9 and hi >= b - 1e-9) * (b - a))
    return np.array(Ts), np.array(H)
