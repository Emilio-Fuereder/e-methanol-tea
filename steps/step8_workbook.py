"""Build model/e-methanol_TEA.xlsx from the results of steps 1 to 6.

Simulation results (Python) are pasted as blue values with their source file; everything Excel can
recompute (per-year totals, electricity, electrolyser size, checks) is a live formula.
"""
import json

import pandas as pd
from common import EQUILIBRIUM, FLOWSHEET, ROOT
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

P1, P2 = EQUILIBRIUM, FLOWSHEET
OUT = ROOT / "model"
OUT.mkdir(exist_ok=True)

AR = "Arial"
F_IN = Font(name=AR, color="0000FF")
F_CALC = Font(name=AR, color="000000")
F_LINK = Font(name=AR, color="008000")
F_B = Font(name=AR, bold=True)
F_T = Font(name=AR, bold=True, size=14)
F_H = Font(name=AR, bold=True, color="FFFFFF")
F_N = Font(name=AR)
F_S = Font(name=AR, size=9)
FILL_H = PatternFill("solid", fgColor="1F3864")
FILL_K = PatternFill("solid", fgColor="FFFF00")
FILL_SEC = PatternFill("solid", fgColor="D9E1F2")
WRAP = Alignment(wrap_text=True, vertical="top")

SRC = {
    "kasso": "European Energy (12 Mar 2025): Kasso e-methanol plant, 42,000 t, 52.5 MW electrolysis. https://europeanenergy.com/2025/03/12/european-energy-produces-first-raw-e-methanol-at-kasso/",
    "iea": "IEA Global Hydrogen Review 2025, Assumptions Annex: electrolysis 63% LHV (2024 global average). https://iea.blob.core.windows.net/assets/15673ab3-a86a-4434-bff4-490bb42d3563/GlobalHydrogenReview2025AssumptionsAnnex.pdf",
    "vandal": "Van-Dal & Bouallou (2012), Chem. Eng. Trans. 29: 78 bar loop, 1% purge, Cu/ZnO/Al2O3. https://www.aidic.it/cet/12/29/078.pdf",
    "vbf": "Vanden Bussche & Froment (1996), J. Catal. 161: 1-10 (kinetics); Graaf et al. (1986), Chem. Eng. Sci. 41: 2883-2890 (equilibrium constants).",
    "impca": "IMPCA Methanol Reference Specifications v9 (10 Jun 2021): purity >= 99.85 % w/w dry basis, water <= 0.100 % w/w. https://www.methanol.org/wp-content/uploads/2021/11/IMPCA-Ref-Spec-01-July-2021.pdf",
    "chemsep": "Peng-Robinson with ChemSep binary parameters; NRTL methanol-water from ChemSep (via the thermo library); DIPPR vapour pressures and heats of vaporisation.",
    "coolprop": "CoolProp 8 reference equations of state (Span-Wagner CO2, Leachman H2) for compressor work.",
    "python": "Python model in this repository (step2_flowsheet.py); value pasted from output/2_flowsheet/summary.json.",
    "assume": "ASSUMPTION: typical design value; tested in the design studies sheet where it matters.",
}


def header(ws, row, labels, widths=None):
    for c, t in enumerate(labels, 1):
        cell = ws.cell(row=row, column=c, value=t)
        cell.font, cell.fill = F_H, FILL_H
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    if widths:
        for c, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(c)].width = w


def section(ws, row, text, ncol):
    for c in range(1, ncol + 1):
        ws.cell(row=row, column=c).fill = FILL_SEC
    ws.cell(row=row, column=1, value=text).font = F_B


def main():
    s2 = json.loads((P2 / "summary.json").read_text())
    s1 = json.loads((P1 / "summary.json").read_text())
    wb = Workbook()

    # ------------------------------------------------------------------ README
    ws = wb.active
    ws.title = "README"
    ws.column_dimensions["A"].width = 120
    lines = [
        ("e-Methanol from captured CO2: process and cost model", F_T),
        ("42 kt/yr plant: electrolytic H2 + captured CO2 -> methanol over Cu/ZnO/Al2O3 in a boiling-water reactor.", None),
        ("", None),
        ("Colour code", F_B),
        ("Blue = input or a value pasted from the Python simulation (source given) | Black = formula | Green = formula linking another sheet | Yellow = key lever", None),
        ("", None),
        ("Sheets", F_B),
        ("Design basis: every input with unit and source. Changing an orange-noted input needs a Python rerun; the others recalculate live.", None),
        ("Balance: per-tonne and per-year mass and energy balance, live formulas on top of the simulation results.", None),
        ("Streams: stream table from the flowsheet simulation (kmol/h, t/h, mol%).", None),
        ("Heat integration: process heat duties and the pinch result.", None),
        ("Design studies: one-at-a-time changes, each a full rerun of the recycle loop.", None),
        ("Validation: model vs published plant data. Equilibrium: yield maps. Sources: references.", None),
        ("", None),
        ("Cost sheets", F_B),
        ("Inputs: every cost input with its range and source. Edit the yellow column; LCOM, Cash flow and RFNBO recalculate.", None),
        ("Capital cost: equipment list with two cost methods. LCOM: levelised cost, live. Cash flow: year by year, live, with NPV and IRR at any price.", None),
        ("Power rules, Sensitivity, Design choices, Gas link: results of the Python optimisation, tornado, Monte Carlo and add-on (pasted values).", None),
        ("RFNBO: greenhouse-gas balance under EU rules, live, and the renewable share of the DK1 price zone.", None),
    ]
    for i, (t, f) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = f or F_N
        c.alignment = Alignment(wrap_text=True)

    # ------------------------------------------------------------------ Design basis
    wd = wb.create_sheet("Design basis")
    header(wd, 1, ["Parameter", "Value", "Unit", "Recalculates", "Source / note"], [44, 14, 16, 14, 100])
    rows = [
        ("Plant and product", None, None, None, None, None),
        ("Methanol production", 42000, "t/yr", "live", SRC["kasso"], "cap"),
        ("Full-load operating hours", 8000, "h/yr", "live", "ASSUMPTION: grid-backed with PPAs; sheet 'Power rules' replaces it with an optimised plant under each RFNBO rule.", "hours"),
        ("Methanol in product (design: 0.05 wt% water, half the IMPCA limit)", 0.9995, "mass fraction", "Python", SRC["impca"], "purity"),
        ("Methanol in waste water", 0.0001, "mass fraction", "Python", SRC["assume"], "bott"),
        ("Electrolysis", None, None, None, None, None),
        ("Electrolyser system efficiency (LHV)", 0.63, "fraction", "live", SRC["iea"], "eff"),
        ("Hydrogen lower heating value", 33.33, "kWh/kg", "live", "241.8 kJ/mol / 2.016 g/mol", "lhv"),
        ("H2 delivery pressure", 30, "bar", "Python", "ASSUMPTION: pressurised alkaline or PEM stack; 1 bar tested in Design studies.", "ph2"),
        ("CO2 supply", None, None, None, None, None),
        ("CO2 delivery pressure", 1.013, "bar", "Python", "ASSUMPTION: biogenic CO2 from biogas upgrading at about atmospheric pressure (as at Kasso).", "pco2"),
        ("Synthesis loop", None, None, None, None, None),
        ("Reactor inlet pressure", 78, "bar", "Python", SRC["vandal"], "p"),
        ("Reactor inlet temperature", 225, "C", "Python", SRC["assume"], "tin"),
        ("Boiling-water (coolant) temperature", 245, "C", "Python", "ASSUMPTION; 235-255 C tested. Cu catalysts are normally kept below about 270-280 C.", "tcool"),
        ("Purge fraction of separator vapour", 0.01, "fraction", "Python", SRC["vandal"], "purge"),
        ("Separator temperature", 40, "C", "Python", "Cooling water", "tsep"),
        ("Fresh-feed H2/CO2", 3.0, "mol/mol", "Python", "Stoichiometric for CO2 + 3 H2 -> CH3OH + H2O", "ratio"),
        ("Reactor tubes", None, None, None, None, None),
        ("Tube inner diameter", 0.038, "m", "Python", SRC["assume"], "d"),
        ("Tube length", 7.0, "m", "Python", SRC["assume"], "l"),
        ("Catalyst bulk density", 1140, "kg/m3", "Python", SRC["assume"], "rho"),
        ("Pellet effectiveness factor", 0.70, "fraction", "Python", "ASSUMPTION; 0.5 and 1.0 tested.", "eta"),
        ("Fresh CO2 per tube (loading)", 0.045, "mol/s", "Python", "Design choice; 0.030-0.065 tested (catalyst vs recycle trade-off).", "load"),
        ("Kinetics and thermodynamics", None, None, None, SRC["vbf"], None),
        ("Compression", None, None, None, None, None),
        ("Isentropic efficiency per stage", 0.78, "fraction", "Python", SRC["assume"], "etais"),
        ("Drive efficiency", 0.95, "fraction", "Python", SRC["assume"], "etad"),
        ("Distillation", None, None, None, None, None),
        ("Column pressure", 1.2, "bar", "Python", SRC["assume"], "pcol"),
        ("Reflux / minimum reflux", 1.2, "ratio", "Python", "Common design heuristic (1.1-1.5)", "rf"),
    ]
    ref = {}
    r = 2
    for name, val, unit, live, src, key in rows:
        if val is None and unit is None:
            section(wd, r, name, 5)
            if src:
                wd.cell(row=r, column=5, value=src).font = F_S
        else:
            wd.cell(row=r, column=1, value=name).font = F_N
            c = wd.cell(row=r, column=2, value=val)
            c.font = F_IN
            if key in ("cap", "hours", "eff", "purge", "load"):
                c.fill = FILL_K
            c.number_format = "0.0%" if unit == "fraction" else ("#,##0" if abs(val) >= 1000 else "0.000")
            wd.cell(row=r, column=3, value=unit).font = F_N
            wd.cell(row=r, column=4, value=live).font = F_N
            s = wd.cell(row=r, column=5, value=src)
            s.font, s.alignment = F_S, WRAP
            ref[key] = f"'Design basis'!$B${r}"
        r += 1
    wd.freeze_panes = "A2"

    # ------------------------------------------------------------------ Balance
    wbal = wb.create_sheet("Balance")
    header(wbal, 1, ["Quantity", "Value", "Unit", "How it is calculated / source"], [50, 14, 16, 90])
    b = s2["base"]
    e = s2["electricity_MWh_per_t"]
    rows = [
        ("Per tonne of methanol: inputs from the simulation", None, None, None, None),
        ("CO2 fed", b["co2_t_per_t"], "t", SRC["python"], "co2"),
        ("H2 fed", b["h2_kg_per_t"], "kg", SRC["python"], "h2"),
        ("Carbon efficiency (product carbon / fresh carbon)", b["carbon_efficiency"], "fraction", SRC["python"], "ceff"),
        ("CO2 compression electricity", e["co2_compression"], "MWh", SRC["python"] + " CoolProp, 4 stages.", "eco2"),
        ("H2 compression electricity", e["h2_compression"], "MWh", SRC["python"], "eh2"),
        ("Recycle circulator electricity", e["recycle_circulator"], "MWh", SRC["python"], "erec"),
        ("Reactor heat raised as steam (245 C)", s2["heat_GJ_per_t"]["reactor_steam"], "GJ", SRC["python"], "qrx"),
        ("Column reboiler duty", s2["heat_GJ_per_t"]["reboiler"], "GJ", SRC["python"], "qreb"),
        ("Fuel value of purge, flash gas and vent (LHV)", s2["heat_GJ_per_t"]["fuel_gas_lhv"], "GJ", SRC["python"], "fuel"),
        ("Minimum outside heat after heat integration (dT 10 K)", s2["pinch"]["Q_hot_min_GJ_per_t"], "GJ", SRC["python"] + " Pinch analysis.", "qhmin"),
        ("Per tonne of methanol: live formulas", None, None, None, None),
        ("Electrolyser electricity per kg H2", f"={ref['lhv']}/{ref['eff']}", "kWh/kg", "H2 LHV / system efficiency", "sec"),
        ("Electricity: electrolysis", "={h2}*{sec}/1000", "MWh", "kg H2 x kWh/kg", "eel"),
        ("Electricity: total", "={eel}+{eco2}+{eh2}+{erec}", "MWh", "electrolysis + compressors", "etot"),
        ("Share of electricity used by electrolysis", "=IF({etot}=0,0,{eel}/{etot})", "%", "", "share"),
        ("Methanol lower heating value", 19.9, "GJ", "Methanol LHV 19.9 GJ/t (638 kJ/mol liquid methanol burned to CO2 and water vapour)", "lhvm"),
        ("Power-to-methanol efficiency (LHV)", "=IF({etot}=0,0,{lhvm}/({etot}*3.6))", "%", "methanol LHV / electricity (1 MWh = 3.6 GJ)", "eta"),
        ("CO2 above the stoichiometric 1.3735 t", "={co2}/1.3735-1", "%", "lost in purge, flash gas and column vent (44.01/32.04 = 1.3735)", "xs"),
        ("Plant, per year", None, None, None, None),
        ("Methanol produced", f"={ref['cap']}", "t/yr", "", "pm"),
        ("CO2 bought", "={co2}*{pm}/1000", "kt/yr", "", "pco2y"),
        ("H2 produced", "={h2}*{pm}/1000", "t/yr", "", "ph2y"),
        ("Electricity used", "={etot}*{pm}/1000", "GWh/yr", "", "pel"),
        ("Electrolyser size", f"=IF({ref['hours']}=0,0,{{eel}}*{{pm}}/{ref['hours']})", "MW", "electrolysis MWh/yr / full-load hours", "mw"),
        ("Reactor steam raised", "={qrx}*{pm}/1000", "TJ/yr", "", "st"),
    ]
    # assign rows first, then resolve {key} placeholders to cell addresses
    bal_row, r = {}, 2
    for name, val, unit, how, key in rows:
        if key:
            bal_row[key] = r
        r += 1
    addr = {k: f"B{v}" for k, v in bal_row.items()}
    ref.update({f"bal_{k}": f"Balance!B{v}" for k, v in bal_row.items()})
    r = 2
    for name, val, unit, how, key in rows:
        if isinstance(val, str) and val.startswith("="):
            val = val.format(**addr)
        if val is None and unit is None:
            section(wbal, r, name, 4)
        else:
            wbal.cell(row=r, column=1, value=name).font = F_N
            c = wbal.cell(row=r, column=2, value=val)
            if isinstance(val, str) and val.startswith("="):
                c.font = F_LINK if "Design basis" in val else F_CALC
            else:
                c.font = F_IN
            c.number_format = "0.0%" if unit in ("%", "fraction") else ("#,##0" if key in ("pm", "ph2y") else "#,##0.000")
            wbal.cell(row=r, column=3, value=unit).font = F_N
            h = wbal.cell(row=r, column=4, value=how)
            h.font, h.alignment = F_S, WRAP
        r += 1
    wbal.freeze_panes = "A2"

    # ------------------------------------------------------------------ Streams
    wst = wb.create_sheet("Streams")
    st = pd.read_csv(P2 / "stream_table.csv")
    header(wst, 1, list(st.columns), [28] + [11] * (len(st.columns) - 1))
    for i, row in enumerate(st.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            c = wst.cell(row=i, column=j, value=v)
            c.font = F_IN if j > 1 else F_N
    n = len(st) + 1
    wst.cell(row=n + 2, column=1, value="Mass balance check (t/h): fresh CO2 + H2 - product - water - purge - flash gas").font = F_B
    wst.cell(row=n + 3, column=1, value="Difference (should be close to 0; the column vent is the remainder)").font = F_N
    c = wst.cell(row=n + 3, column=5, value="=E2+E3-E11-E12-E7-E9")
    c.font, c.number_format = F_CALC, "0.000"
    wst.cell(row=n + 5, column=1, value="Source: output/2_flowsheet/stream_table.csv (Python flowsheet, Peng-Robinson flash).").font = F_S

    # ------------------------------------------------------------------ Heat integration
    wh = wb.create_sheet("Heat integration")
    hs = pd.read_csv(P2 / "heat_streams_summary.csv")
    header(wh, 1, ["Type", "Stream", "GJ per t methanol"], [10, 40, 18])
    for i, row in enumerate(hs.itertuples(index=False), 2):
        wh.cell(row=i, column=1, value=row[0]).font = F_N
        wh.cell(row=i, column=2, value=row[1]).font = F_N
        c = wh.cell(row=i, column=3, value=float(row[2]))
        c.font, c.number_format = F_IN, "0.000"
    k = len(hs) + 3
    wh.cell(row=k, column=2, value="Total hot").font = F_B
    wh.cell(row=k, column=3, value=f'=SUMIF(A2:A{k - 2},"hot",C2:C{k - 2})').font = F_CALC
    wh.cell(row=k + 1, column=2, value="Total cold").font = F_B
    wh.cell(row=k + 1, column=3, value=f'=SUMIF(A2:A{k - 2},"cold",C2:C{k - 2})').font = F_CALC
    wh.cell(row=k + 2, column=2, value="Surplus = hot - cold (cooling water if fully integrated)").font = F_B
    wh.cell(row=k + 2, column=3, value=f"=C{k}-C{k + 1}").font = F_CALC
    wh.cell(row=k + 4, column=2, value="Pinch result, dTmin 10 K: minimum outside heat (GJ/t)").font = F_N
    c = wh.cell(row=k + 4, column=3, value=s2["pinch"]["Q_hot_min_GJ_per_t"]); c.font = F_IN
    wh.cell(row=k + 5, column=2, value="Pinch result, dTmin 20 K: minimum outside heat (GJ/t)").font = F_N
    c = wh.cell(row=k + 5, column=3, value=s2["pinch"]["Q_hot_min_GJ_per_t_dT20"]); c.font = F_IN
    wh.cell(row=k + 6, column=2, value="Minimum cooling water duty, dTmin 10 K (GJ/t)").font = F_N
    c = wh.cell(row=k + 6, column=3, value=s2["pinch"]["Q_cold_min_GJ_per_t"]); c.font = F_IN
    wh.cell(row=k + 7, column=2, value="Check: surplus minus (cold min - hot min); small = consistent").font = F_N
    wh.cell(row=k + 7, column=3, value=f"=C{k + 2}-(C{k + 6}-C{k + 4})").font = F_CALC
    wh.cell(row=k + 8, column=2, value="Largest approach (K) at which no outside heat is needed").font = F_N
    c = wh.cell(row=k + 8, column=3, value=s2["pinch"]["threshold_dTmin_K"]); c.font = F_IN
    for rr in range(k, k + 9):
        wh.cell(row=rr, column=3).number_format = "0.000"
    wh.cell(row=k + 10, column=2, value=("Below that approach this is a 'threshold' problem: the reactor heat covers every heating duty. "
                                          "Above it a pinch appears near 115 C (shifted), set by the column reboiler.")).font = F_S

    # ------------------------------------------------------------------ Design studies
    wds = wb.create_sheet("Design studies")
    ds = pd.read_csv(P2 / "design_studies.csv")
    cols = ["study", "value", "tubes", "catalyst_t", "GHSV_per_h", "recycle_ratio", "per_pass_co2_conversion", "T_max_C", "dP_bar",
            "carbon_efficiency", "co2_t_per_t", "h2_kg_per_t", "electricity_MWh_per_t", "compression_MWh_per_t"]
    header(wds, 1, cols, [26, 9] + [12] * (len(cols) - 2))
    for i, row in enumerate(ds[cols].itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            c = wds.cell(row=i, column=j, value=None if (isinstance(v, float) and pd.isna(v)) else v)
            c.font = F_IN if j > 1 else F_N
            if j > 2:
                c.number_format = "0.000"
    wds.cell(row=len(ds) + 3, column=1, value="Each row is a full rerun of the converged recycle loop with one input changed (output/2_flowsheet/design_studies.csv).").font = F_S

    # ------------------------------------------------------------------ Validation
    wv = wb.create_sheet("Validation")
    header(wv, 1, ["Quantity", "This model", "Published", "Difference", "Source"], [44, 14, 14, 12, 90])
    vrows = [
        ("CO2 fed per t methanol (t)", f"={ref['bal_co2']}", 1.48, "Van-Dal & Bouallou (2012): 88.0 t/h CO2 for 59.3 t/h methanol, 78 bar loop, 1% purge"),
        ("H2 fed per t methanol (kg)", f"={ref['bal_h2']}", 204, "Van-Dal & Bouallou (2012): 12.1 t/h H2 for 59.3 t/h methanol"),
        ("Electrolyser size for 42 kt/yr at 8,000 h (MW)", f"={ref['bal_mw']}", 52.5, "European Energy (2025): Kasso, 52.5 MW for 42,000 t (its running hours are not published)"),
    ]
    for i, (q, f, pub, src) in enumerate(vrows, 2):
        wv.cell(row=i, column=1, value=q).font = F_N
        c = wv.cell(row=i, column=2, value=f); c.font, c.number_format = F_LINK, "#,##0.000"
        c = wv.cell(row=i, column=3, value=pub); c.font, c.number_format = F_IN, "#,##0.000"
        c = wv.cell(row=i, column=4, value=f"=IF(C{i}=0,0,B{i}/C{i}-1)"); c.font, c.number_format = F_CALC, "0.0%"
        s = wv.cell(row=i, column=5, value=src); s.font, s.alignment = F_S, WRAP
    mc = json.loads((P2 / "method_checks.json").read_text())
    wv.cell(row=6, column=1, value="Method checks (emethanol/checks.py, run by tests/ and step2_flowsheet.py)").font = F_B
    v, eqc, eo, pk = mc["vle_vs_data"], mc["equilibrium_vs_cantera"], mc["eos_vs_thermo"], mc["pinch_kemp"]
    checks = [("Peng-Robinson fugacities vs the thermo library (PRMIX)", f"max |ln phi| difference {eo['max_abs_lnphi_diff']:.1e}"),
              ("Equilibrium solver vs Cantera Gibbs minimisation (4 states)", f"max |mole fraction difference| {eqc['max_abs_dy']:.0e}"),
              ("NRTL methanol-water vs DECHEMA data at 1 atm (25 points)",
               f"mean |y error| {v['mean_abs_dy']:.4f}, max {v['max_abs_dy']:.4f}; mean |T error| {v['mean_abs_dT_K']:.2f} K"),
              ("Pinch algorithm vs the four-stream textbook case", f"{pk['Q_hot_min_kW']:.0f} kW hot / {pk['Q_cold_min_kW']:.0f} kW cold (published 20 / 60)"),
              ("Recycle loop convergence (tear stream)", f"max relative residual below 1e-8 (tests/test_loop.py)")]
    for i, (a, bb) in enumerate(checks, 7):
        wv.cell(row=i, column=1, value=a).font = F_N
        wv.cell(row=i, column=2, value=bb).font = F_N

    # ------------------------------------------------------------------ Equilibrium
    we = wb.create_sheet("Equilibrium")
    G = pd.read_csv(P1 / "equilibrium_map.csv")
    cols = ["T_C", "P_bar", "yield_ideal", "yield_pr", "conv_ideal", "conv_pr", "sel_pr", "vapour_fraction_at_equilibrium"]
    header(we, 1, cols, [10, 10, 14, 14, 14, 14, 14, 18])
    for i, row in enumerate(G[cols].itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            c = we.cell(row=i, column=j, value=float(v))
            c.font = F_IN
            if j > 2:
                c.number_format = "0.000"
    we.cell(row=len(G) + 3, column=1, value="Equilibrium per pass, H2:CO2 = 3, Graaf (1986) constants; ideal gas vs Peng-Robinson. Vapour fraction < 1 = liquid condenses.").font = F_S

    # ------------------------------------------------------------------ Cost sheets
    from workbook_cost_sheets import add_cost_sheets
    add_cost_sheets(wb, {"F_IN": F_IN, "F_CALC": F_CALC, "F_LINK": F_LINK, "F_B": F_B, "F_N": F_N, "F_S": F_S, "FILL_K": FILL_K, "WRAP": WRAP,
                         "header": header, "section": section, "ref": ref})

    # ------------------------------------------------------------------ Sources
    wsr = wb.create_sheet("Sources")
    header(wsr, 1, ["Key", "Reference"], [12, 140])
    for i, (k2, v) in enumerate(SRC.items(), 2):
        wsr.cell(row=i, column=1, value=k2).font = F_N
        c = wsr.cell(row=i, column=2, value=v); c.font, c.alignment = F_N, WRAP

    path = OUT / "e-methanol_TEA.xlsx"
    wb.save(path)
    print("saved", path)


if __name__ == "__main__":
    main()
