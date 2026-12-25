"""Hot and cold process streams of the converged flowsheet, for pinch analysis and exchanger sizing."""
import numpy as np

from .flash import molar_enthalpy, stream_enthalpy


def heat_streams(d, p, n_pts=24):
    """Hot and cold stream segments (T_start C, T_end C, MW) for the plant."""
    S, lp, r, raw = p["scale"], p["lp"], p["lp"]["reactor"], p["_raw"]
    MWf = lambda W: W * S / 1e6

    def profile(moles, P, T_hi, T_lo):
        Ts = np.linspace(T_hi, T_lo, n_pts)
        Hs = [stream_enthalpy(T, P, moles)[0] for T in Ts]
        return [(Ts[i] - 273.15, Ts[i + 1] - 273.15, MWf(abs(Hs[i] - Hs[i + 1]))) for i in range(n_pts - 1)]

    hot = {
        "Reactor effluent (to 40 C)": profile(r["F_out"], lp["P_sep"], r["T_out"], d.T_sep),
        "Reactor (boiling water at 245 C)": [(d.tube.T_cool - 273.15 + 0.5, d.tube.T_cool - 273.15, MWf(raw["q_reactor_pr_W"]))],
        "Column condenser": [(raw["T_top"] - 273.15 + 0.5, raw["T_top"] - 273.15, MWf(raw["q_cond_W"]))],
        "H2 compressor aftercooler": [(raw["ch2"]["T_stage_out"][0] - 273.15, 40.0, raw["ch2"]["Q_stages"][0] / 1e6)],
    }
    for k, (T2, Q) in enumerate(zip(raw["cco2"]["T_stage_out"], raw["cco2"]["Q_stages"])):
        hot[f"CO2 compressor stage {k + 1} cooler"] = [(T2 - 273.15, 40.0, Q / 1e6)]
    # products cooled to 40 C
    comp = lambda x1: np.array([0, 0, x1, 1 - x1, 0])
    D, Bm = raw["D"], raw["F_bin"] - raw["D"]
    qD = D * (molar_enthalpy(raw["T_top"], d.column_P, comp(raw["xD"]), "L") - molar_enthalpy(313.15, d.column_P, comp(raw["xD"]), "L"))
    qB = Bm * (molar_enthalpy(raw["T_bottom"], d.column_P, comp(raw["xB"]), "L") - molar_enthalpy(313.15, d.column_P, comp(raw["xB"]), "L"))
    hot["Methanol product cooler"] = [(raw["T_top"] - 273.15, 40.0, MWf(qD))]
    hot["Waste-water cooler"] = [(raw["T_bottom"] - 273.15, 40.0, MWf(qB))]
    cold = {
        "Reactor feed (40 to 225 C)": [(b, a, q) for (a, b, q) in profile(lp["inlet"], d.P_loop, d.T_in, 313.15)],
        "Column reboiler": [(raw["T_bottom"] - 273.15, raw["T_bottom"] - 273.15 + 0.5, MWf(raw["q_reb_W"]))],
    }
    zF = raw["zF"]
    qF = raw["F_bin"] * (molar_enthalpy(raw["T_feed_bubble"], d.column_P, comp(zF), "L") - molar_enthalpy(313.15, d.column_P, comp(zF), "L"))
    cold["Column feed preheat"] = [(40.0, raw["T_feed_bubble"] - 273.15, MWf(qF))]
    return hot, cold
