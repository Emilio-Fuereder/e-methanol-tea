"""Size every unit of the synthesis and distillation plant from the converged balance.

The heat-exchanger network is a buildable one, not the pinch target:
  * reactor effluent preheats the reactor feed (feed-effluent exchanger), then the column feed;
  * steam raised in the reactor drives the column reboiler;
  * the rest of the reboiler duty comes from a small boiler that burns the purge and flash gas, which
    has to be burned anyway. No outside fuel is needed.
"""
import numpy as np

from .components import MW, R
from .costing import Item, fp_exchanger, fp_pump, fp_vessel
from .distillation import bubble, gammas
from .eos import PengRobinson
from .flash import stream_enthalpy
from .heat import heat_streams

_PR = PengRobinson()
CW_IN, CW_OUT = 25.0, 35.0
# overall heat-transfer coefficients, W/m2/K: mid-range values from Towler & Sinnott Table 19.1
U = {"feed_effluent": 300.0, "effluent_cooler": 500.0, "condenser": 800.0, "reboiler": 1000.0,
     "gas_cooler": 150.0, "liquid_cooler": 500.0, "feed_preheat": 500.0}


def lmtd(th1, th2, tc1, tc2):
    """Counter-current: hot th1 -> th2, cold tc1 -> tc2."""
    a, b = th1 - tc2, th2 - tc1
    if min(a, b) <= 0:
        raise ValueError("temperature cross")
    return a if abs(a - b) < 1e-9 else (a - b) / np.log(a / b)


def zone_area(hot, cold, U_):
    """Counter-current area from piecewise T-Q curves. hot: (T, Q) falling T, cold: (T, Q) rising T, with Q
    counted from the cold end of the exchanger. Returns area (m2) and the smallest approach (K)."""
    qh, th = hot
    qc, tc = cold
    q = np.linspace(0, min(qh[-1], qc[-1]), 400)
    Th, Tc = np.interp(q, qh, th), np.interp(q, qc, tc)
    dT = Th - Tc
    if dT.min() <= 0:
        raise ValueError("temperature cross")
    dq = np.diff(q)
    m = 0.5 * (1 / dT[1:] + 1 / dT[:-1])
    return float((dq * 1e6 * m).sum() / U_), float(dT.min())


def _curve(segments):
    """Segments (T_a, T_b, MW) -> cumulative (Q, T) from the cold end."""
    segs = sorted(((min(a, b), max(a, b), q) for a, b, q in segments))
    Q, T = [0.0], [segs[0][0]]
    for lo, hi, q in segs:
        Q.append(Q[-1] + q)
        T.append(hi)
    return np.array(Q), np.array(T)


def shell_mass(D, L, P_barg, S_allow=89e6, E=0.9, rho=7850.0, corr=0.003):
    """Steel mass of a cylindrical vessel with 2:1 ellipsoidal heads, kg."""
    P = max(P_barg, 1.0) * 1.1e5
    t = max(P * D / (2 * S_allow * E - 1.2 * P) + corr, 0.007)
    return np.pi * D * (L + 0.8 * D) * t * rho


def size_plant(d, p, cw_dt=CW_OUT - CW_IN, storage_days=14):
    """Returns the equipment list and a dict of sizing results."""
    S, lp, raw = p["scale"], p["lp"], p["_raw"]
    hot, cold = heat_streams(d, p)
    MWsum = lambda segs: sum(s[2] for s in segs)
    items, info = [], {}

    # ------------------------------------------------ compressors and drives
    sh_c, sh_h, sh_r = raw["cco2"]["W_shaft"] / 1e3, raw["ch2"]["W_shaft"] / 1e3, raw["cir"]["W_shaft"] / 1e3
    items += [
        Item("K-101", "CO2 compressor, 4 stages", "Compression", sh_c, "kW", "shaft power, CoolProp stage by stage; stainless (wet CO2 is acidic)",
             "compressor", fbm=5.8, fbm0=2.7, towler=("compressor_reciprocating", sh_c), towler_fm=1.3),
        Item("K-102", "H2 compressor, reciprocating", "Compression", sh_h, "kW", "shaft power, 30 to 78 bar", "compressor", fbm=3.4,
             towler=("compressor_reciprocating", sh_h)),
        Item("K-103", "Recycle circulator", "Compression", sh_r, "kW", "shaft power, 2.5 bar loop pressure drop", "compressor", fbm=2.7,
             towler=("compressor_reciprocating", sh_r)),
    ]
    for tag, nm, kw in (("M-101", "CO2 compressor motor", sh_c), ("M-102", "H2 compressor motor", sh_h), ("M-103", "Circulator motor", sh_r)):
        items.append(Item(tag, nm, "Compression", kw, "kW", "driven machine shaft power", "drive", fbm=1.5, towler=("drive", kw)))

    # ------------------------------------------------ reactor
    td = d.tube
    A_r = p["n_tubes"] * np.pi * (td.D + 2 * td.wall) * td.L
    P_steam = 36.0
    items.append(Item("R-101", "Methanol reactor, boiling-water cooled", "Synthesis", A_r, "m2",
                      f"{p['n_tubes']:.0f} tubes, outer area; alloy tubes (hydrogen attack limit of carbon steel is close at 248 C)",
                      "hx_fixed", fm=1.81, fp=fp_exchanger(d.P_loop - 1), towler=("hx", A_r), towler_fm=1.3, towler_mult=1.5))
    V_drum = 5.0
    items.append(Item("V-101", "Steam drum", "Synthesis", V_drum, "m3", f"about 10 min of water hold-up at {P_steam:.0f} bar", "vessel_h",
                      fp=fp_vessel(P_steam, 1.3), towler=("vessel_h", shell_mass(1.3, 3.8, P_steam))))

    # ------------------------------------------------ feed-effluent exchanger, then column feed preheat, then cooler
    qh, th = _curve(hot["Reactor effluent (to 40 C)"])
    qc, tc = _curve(cold["Reactor feed (40 to 225 C)"])
    q_fe = qc[-1]
    q0 = qh[-1] - q_fe                       # effluent heat left after the feed-effluent exchanger
    keep = qh > q0
    hq = np.concatenate([[0.0], qh[keep] - q0])
    ht = np.concatenate([[np.interp(q0, qh, th)], th[keep]])
    A_fe, dT_fe = zone_area((hq, ht), (qc, tc), U["feed_effluent"])
    T_x = float(ht[0])
    info.update(fehe_area_m2=A_fe, fehe_min_approach_K=dT_fe, T_effluent_after_fehe_C=T_x)
    fpx = fp_exchanger(d.P_loop - 1)
    n_fe = int(np.ceil(A_fe / 1000))
    items.append(Item("E-101", "Feed-effluent exchanger", "Synthesis", A_fe / n_fe, "m2", f"{q_fe:.1f} MW, U 300, smallest approach {dT_fe:.0f} K",
                      "hx_utube", fm=1.81, fp=fpx, n=n_fe, towler=("hx", A_fe / n_fe), towler_fm=1.3, towler_mult=1.5))
    q_pre = MWsum(cold["Column feed preheat"])
    T_fb = raw["T_feed_bubble"] - 273.15
    T_y = float(np.interp(q0 - q_pre, qh, th))
    A_pre = q_pre * 1e6 / U["feed_preheat"] / lmtd(T_x, T_y, 40.0, T_fb)
    items.append(Item("E-102", "Column feed preheater", "Distillation", A_pre, "m2", f"{q_pre:.2f} MW from the reactor effluent, U 500", "hx_utube", fm=1.81,
                      fp=fp_exchanger(d.P_loop - 1, both_sides=False), towler=("hx", A_pre), towler_fm=1.3, towler_mult=1.2))
    q_cool = q0 - q_pre
    keep = qh < q_cool
    hq2 = np.concatenate([qh[keep], [q_cool]])
    ht2 = np.concatenate([th[keep], [T_y]])
    A_c, dT_c = zone_area((hq2, ht2), (np.array([0, q_cool]), np.array([CW_IN, CW_OUT])), U["effluent_cooler"])
    items.append(Item("E-103", "Effluent cooler and condenser", "Synthesis", A_c, "m2", f"{q_cool:.1f} MW to cooling water, U 500", "hx_utube", fm=1.81,
                      fp=fp_exchanger(d.P_loop - 1, both_sides=False), towler=("hx", A_c), towler_fm=1.3, towler_mult=1.2))

    # ------------------------------------------------ separators
    def drum(tag, name, vap, liq, T, P, section, clad=True, hold_min=10.0):
        nV, nL = vap.sum() * S, liq.sum() * S                      # mol/s
        y = vap / vap.sum()
        Z = _PR.Z(T, P * 1e5, y, "V")[0]
        rhoV = P * 1e5 * (y @ MW) / 1000 / (Z * R * T)
        qV = nV * (y @ MW) / 1000 / rhoV
        rhoL = 880.0                                               # methanol-water 50:50 mol at 40 C
        qL = nL * (liq / liq.sum() @ MW) / 1000 / rhoL
        u = 0.07 * np.sqrt((rhoL - rhoV) / rhoV)                   # Souders-Brown, vertical drum with mesh pad, high-pressure derate
        D = max(np.sqrt(4 * qV / (np.pi * u)), 0.6)
        H = max(3 * D, 4 * qL * hold_min * 60 / (np.pi * D ** 2) + 1.5 * D + 0.6)
        while H > 5 * D:                                           # liquid hold-up decides: widen until L/D <= 5
            D *= 1.03
            H = max(3 * D, 4 * qL * hold_min * 60 / (np.pi * D ** 2) + 1.5 * D + 0.6)
        V = np.pi * D ** 2 / 4 * H
        info[tag] = {"D_m": D, "H_m": H, "rho_gas": rhoV}
        return Item(tag, name, section, V, "m3", f"D {D:.2f} m x {H:.1f} m, Souders-Brown check, {hold_min:.0f} min liquid hold-up; stainless clad", "vessel_v",
                    fm=1.74, fp=fp_vessel(P - 1, D), towler=("vessel_v", shell_mass(D, H, P)), towler_fm=1.3)

    items.append(drum("V-102", "High-pressure separator", lp["vap"], lp["liq"], d.T_sep, lp["P_sep"], "Synthesis"))
    items.append(drum("V-103", "Let-down flash drum", p["lp_gas"], p["crude"], d.T_sep, d.P_lp, "Distillation"))

    # ------------------------------------------------ distillation column
    col = p["column"]
    zF, xD, xB = raw["zF"], raw["xD"], raw["xB"]
    alphas, mus = [], []
    for x in (xD * 0.999, zF, 0.02):
        T, _ = bubble(x, d.column_P)
        g1, g2 = gammas(x, T)
        from .components import PROPERTIES
        alphas.append(g1 * PROPERTIES.VaporPressures[2].T_dependent_property(T) / (g2 * PROPERTIES.VaporPressures[3].T_dependent_property(T)))
        mus.append(1e3 * np.exp(x * np.log(PROPERTIES.ViscosityLiquids[2].T_dependent_property(T)) + (1 - x) * np.log(PROPERTIES.ViscosityLiquids[3].T_dependent_property(T))))
    a_mu = float(np.exp(np.mean(np.log(np.array(alphas) * np.array(mus)))))
    Eo = 0.492 * a_mu ** -0.245                                    # O'Connell
    trays = int(np.ceil((col["stages_incl_reboiler"] - 1) / Eo))
    spacing = 0.46
    D_top = raw["D"] * S * (col["R"] + 1)                          # mol/s vapour
    rhoV = d.column_P * 1e5 * MW[2] / 1000 / (R * raw["T_top"])
    rhoL = 755.0
    qV = D_top * MW[2] / 1000 / rhoV
    u_f = 0.08 * np.sqrt((rhoL - rhoV) / rhoV)                     # Fair, 0.46 m tray spacing, F_LV about 0.02
    A_n = qV / (0.8 * u_f)
    D_c = float(np.sqrt(4 * A_n / 0.88 / np.pi))
    H_c = trays * spacing + 4.0
    V_c = np.pi * D_c ** 2 / 4 * H_c
    info["column"] = {"tray_efficiency": Eo, "trays": trays, "D_m": D_c, "H_m": H_c}
    items.append(Item("T-101", "Methanol column shell", "Distillation", V_c, "m3", f"D {D_c:.2f} m x {H_c:.0f} m; 80% of flooding (Fair)", "vessel_v",
                      fp=fp_vessel(1.0, D_c), towler=("vessel_v", shell_mass(D_c, H_c, 1.0))))
    items.append(Item("T-101i", "Sieve trays, stainless", "Distillation", np.pi * D_c ** 2 / 4, "m2 each", f"{trays} trays: {int(col['stages_incl_reboiler']) - 1} theoretical stages, O'Connell efficiency {Eo:.0%}",
                      "tray", fbm=1.8, fbm0=1.0, n=trays, towler=("tray", D_c), towler_fm=1.3))
    q_cond, q_reb = MWsum(hot["Column condenser"]), MWsum(cold["Column reboiler"])
    T_top, T_bot = raw["T_top"] - 273.15, raw["T_bottom"] - 273.15
    A_cd = q_cond * 1e6 / U["condenser"] / lmtd(T_top, T_top, CW_IN, CW_OUT)
    items.append(Item("E-104", "Column condenser", "Distillation", A_cd, "m2", f"{q_cond:.1f} MW to cooling water, U 800", "hx_fixed", towler=("hx", A_cd)))
    A_rb = q_reb * 1e6 / U["reboiler"] / (150.0 - T_bot)
    items.append(Item("E-105", "Column reboiler, kettle", "Distillation", A_rb, "m2", f"{q_reb:.1f} MW, steam let down to 150 C, U 1000", "hx_kettle",
                      towler=("kettle", A_rb)))
    V_ref = (col["R"] + 1) * raw["D"] * S * MW[2] / 1000 / rhoL * 600
    D_rd = (4 * V_ref * 2 / (3 * np.pi)) ** (1 / 3)
    items.append(Item("V-104", "Reflux drum", "Distillation", 2 * V_ref, "m3", "10 min reflux and product, half full", "vessel_h", towler=("vessel_h", shell_mass(D_rd, 3 * D_rd, 1.0))))

    # ------------------------------------------------ gas and product coolers
    k = 106
    coolers = [n for n in hot if "compressor" in n]
    for nm in coolers:
        a, b, q = hot[nm][0]
        A = q * 1e6 / U["gas_cooler"] / lmtd(a, b, CW_IN, CW_OUT)
        hp = d.P_loop if ("stage 4" in nm or "H2" in nm) else 26.0
        items.append(Item(f"E-{k}", nm.replace("H2 compressor aftercooler", "H2 aftercooler").replace("compressor stage", "stage"), "Compression", max(A, 10.0), "m2",
                          f"{q:.2f} MW, U 150", "hx_utube", fm=1.81 if "CO2" in nm else 1.0, fp=fp_exchanger(hp - 1, both_sides=False),
                          towler=("hx", max(A, 10.0)), towler_fm=1.3 if "CO2" in nm else 1.0))
        k += 1
    for nm in ("Methanol product cooler", "Waste-water cooler"):
        a, b, q = hot[nm][0]
        A = max(q * 1e6 / U["liquid_cooler"] / lmtd(a, b, CW_IN, CW_OUT), 10.0)
        items.append(Item(f"E-{k}", nm, "Distillation", A, "m2", f"{q:.2f} MW, U 500", "hx_utube", towler=("hx", A)))
        k += 1

    # ------------------------------------------------ fuel-gas boiler and steam balance
    t_h = p["t_per_h"]
    fuel_MW = p["heat_GJ_per_t"]["fuel_gas_lhv"] * t_h / 3.6
    steam_rx = MWsum(hot["Reactor (boiling water at 245 C)"])
    q_boiler = 0.85 * fuel_MW
    info["steam_balance_MW"] = {"reactor_steam": steam_rx, "fuel_gas_boiler": q_boiler, "reboiler": q_reb, "surplus": steam_rx + q_boiler - q_reb}
    items.append(Item("B-101", "Fuel-gas boiler (purge, flash gas, vent)", "Utilities", q_boiler * 1e3, "kW", "85% efficiency on all fuel gas; also start-up steam", "boiler",
                      fbm=2.1, towler=("boiler", q_boiler * 1e3 * 3.6 / 2.1)))

    # ------------------------------------------------ cooling water
    q_cw = q_cool + q_cond + sum(MWsum(hot[n]) for n in coolers) + sum(MWsum(hot[n]) for n in ("Methanol product cooler", "Waste-water cooler"))
    cw_Ls = q_cw * 1e6 / (4180 * cw_dt)                            # kg/s = L/s
    info["cooling_water"] = {"MW": q_cw, "L_per_s": cw_Ls, "makeup_t_per_t": 0.02 * cw_Ls * 3.6 / t_h}
    items.append(Item("CT-101", "Cooling tower", "Utilities", cw_Ls, "L/s", f"{q_cw:.1f} MW rejected, 10 K range (electrolyser cooling is inside its own cost)", "cooling_tower",
                      fbm=2.5, towler=("cooling_tower", cw_Ls)))

    # ------------------------------------------------ pumps: running plus spare
    F_t = lambda mol, dens: mol * 1e-3 / dens                      # helper, m3/s
    crude_m3s = (p["crude"] * S @ MW) / 1000 / 880.0
    refl_m3s = (col["R"] + 1) * raw["D"] * S * MW[2] / 1000 / rhoL
    bott_m3s = (raw["F_bin"] - raw["D"]) * S * MW[3] / 1000 / 950.0
    bfw_m3s = (steam_rx + q_boiler) * 1e6 / 2.1e6 / 940.0
    pumps = [("P-101", "Column feed pumps", crude_m3s, 5, 6), ("P-102", "Reflux and product pumps", refl_m3s, 7, 8), ("P-103", "Waste-water pumps", bott_m3s, 3, 4),
             ("P-104", "Boiler feed-water pumps", bfw_m3s, 40, 38), ("P-105", "Cooling-water pumps", cw_Ls / 1000, 3.5, 4)]
    pump_kw = 0.0
    for tag, nm, q, dP, P in pumps:
        kw = q * dP * 1e5 / 0.65 / 1e3
        pump_kw += kw / 0.92
        items.append(Item(tag, nm, "Utilities" if tag in ("P-104", "P-105") else "Distillation", max(kw, 1.0), "kW", f"{q * 3600:.1f} m3/h against {dP} bar; one running, one spare", "pump",
                          fm=1.55, fp=fp_pump(P), n=2, towler=("pump", max(q * 1000, 0.2))))
    info["pump_electricity_MWh_per_t"] = pump_kw / 1000 / t_h
    fan_kw = 0.012 * q_cw * 1000                                    # cooling-tower fans, about 1.2% of heat rejected
    info["fan_electricity_MWh_per_t"] = fan_kw / 1000 / t_h

    # ------------------------------------------------ storage
    V_t = d.plant_t_per_yr / 365 * storage_days / 0.79 / 0.9
    items.append(Item("TK-101", "Methanol product tanks", "Storage", V_t / 2, "m3", f"{storage_days} days of output in two tanks", "tank", fbm=1.1, n=2, towler=("tank", V_t / 2)))
    V_o = d.plant_t_per_yr / 365 * 2 / 0.79 / 0.9
    items.append(Item("TK-102", "Crude and off-spec tank", "Storage", V_o, "m3", "2 days of output", "tank", fbm=1.1, towler=("tank", V_o)))
    return items, info
