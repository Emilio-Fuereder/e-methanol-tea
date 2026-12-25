"""Cost sheets of model/e-methanol_TEA.xlsx. Called by step8_workbook.py; not run on its own.

The cost model is live: change a blue cell on 'Inputs' and 'LCOM', 'Cash flow' and 'RFNBO' recalculate. Results of
the Python optimisation (plant sizes, energy cost), the tornado and the Monte Carlo are pasted values.
"""
import json

import pandas as pd
from common import CAPITAL, ECONOMICS, GAS_LINK, ROOT
from openpyxl.styles import Alignment, Font, PatternFill

P3, P4, AD = CAPITAL, ECONOMICS, GAS_LINK


def add_cost_sheets(wb, st):
    """st: dict with the fonts and helpers of step8_workbook.py."""
    F_IN, F_CALC, F_LINK, F_B, F_N, F_S, FILL_K, WRAP = (st[k] for k in ("F_IN", "F_CALC", "F_LINK", "F_B", "F_N", "F_S", "FILL_K", "WRAP"))
    header, section = st["header"], st["section"]
    R3 = json.loads((P3 / "capex_summary.json").read_text())
    R4 = json.loads((P4 / "results.json").read_text())
    RA = json.loads((AD / "gas_link_results.json").read_text())

    def put(ws, cell, v, font=None, fmt=None, wrap=False, fill=None):
        c = ws[cell]
        c.value = v
        c.font = font or (F_CALC if isinstance(v, str) and v.startswith("=") else F_N)
        if fmt:
            c.number_format = fmt
        if wrap:
            c.alignment = WRAP
        if fill:
            c.fill = fill
        return c

    # ------------------------------------------------------------------ Inputs
    ws = wb.create_sheet("Inputs")
    header(ws, 1, ["Input", "Unit", "Low", "Base (edit here)", "High", "Group", "Source"], [52, 24, 12, 16, 12, 12, 110])
    inp = pd.read_csv(ROOT / "data" / "manual" / "inputs.csv")
    I = {}
    for r, row in enumerate(inp.itertuples(index=False), 2):
        pct = row.unit.startswith("fraction")
        f = "0.0%" if pct else ("#,##0" if abs(row.high) >= 1000 else "0.00##")
        put(ws, f"A{r}", row.label); put(ws, f"B{r}", row.unit); put(ws, f"F{r}", row.group); put(ws, f"G{r}", row.source, F_S, wrap=True)
        put(ws, f"C{r}", row.low, F_IN, f); put(ws, f"E{r}", row.high, F_IN, f); put(ws, f"D{r}", row.base, F_IN, f, fill=FILL_K)
        I[row.key] = f"Inputs!$D${r}"
    n = len(inp) + 3
    put(ws, f"A{n}", "Catalyst activity, equilibrium constant and separator temperature act through the Python plant model: changing them here has no effect on LCOM.", F_S)
    ws.freeze_panes = "A2"

    # ------------------------------------------------------------------ Capital cost
    ws = wb.create_sheet("Capital cost")
    header(ws, 1, ["Tag", "Unit", "Section", "Number", "Size each", "Size unit", "Turton bare module, kEUR", "Towler installed, kEUR", "Sizing basis"], [9, 42, 14, 9, 11, 10, 16, 16, 95])
    eq = pd.read_csv(P3 / "equipment_list.csv")
    for r, e in enumerate(eq.itertuples(index=False), 2):
        for c, v in zip("ABCDEFGHI", (e.tag, e.unit, e.section, e.number, e.size_each, e.size_unit, e.turton_bare_module_kEUR, e.towler_installed_kEUR, e.sizing_basis)):
            put(ws, f"{c}{r}", v, F_IN if c in "DEGH" else (F_S if c == "I" else F_N), "#,##0" if c in "GH" else ("#,##0.0" if c == "E" else None))
    last = len(eq) + 1
    t = last + 2
    s = R3["synthesis_plant_MEUR"]
    put(ws, f"B{t}", "Synthesis plant, EUR million", F_B); put(ws, f"G{t}", "Turton", F_B); put(ws, f"H{t}", "Towler", F_B)
    put(ws, f"B{t+1}", "Sum of the equipment list"); put(ws, f"G{t+1}", f"=SUM(G2:G{last})/1000", fmt="0.0"); put(ws, f"H{t+1}", f"=SUM(H2:H{last})/1000", fmt="0.0")
    put(ws, f"B{t+2}", "Contingency and fee (Turton 18%) / off-sites (Towler 30%)"); put(ws, f"G{t+2}", f"=0.18*G{t+1}", fmt="0.0"); put(ws, f"H{t+2}", f"=0.3*H{t+1}", fmt="0.0")
    put(ws, f"B{t+3}", "Site and off-sites (Turton, 50% of base cost) / engineering 30%"); put(ws, f"G{t+3}", s["turton"]["site_and_offsites_50pct_of_base"], F_IN, "0.0"); put(ws, f"H{t+3}", f"=0.3*(H{t+1}+H{t+2})", fmt="0.0")
    put(ws, f"B{t+4}", "Contingency 10% (Towler)"); put(ws, f"H{t+4}", f"=0.1*(H{t+1}+H{t+2})", fmt="0.0")
    put(ws, f"B{t+5}", "Total", F_B); put(ws, f"G{t+5}", f"=SUM(G{t+1}:G{t+4})", F_B, "0.0"); put(ws, f"H{t+5}", f"=SUM(H{t+1}:H{t+4})", F_B, "0.0")
    put(ws, f"B{t+6}", "Danish Energy Agency catalogue, same capacity (check)"); put(ws, f"G{t+6}", s["danish_energy_agency"], F_IN, "0.0")
    u = t + 8
    put(ws, f"B{u}", "Reference plant, 42,000 t/yr at 8,000 h, EUR million", F_B)
    rows = [("Electrolyser size, MW", "=Balance!B{mw}", "0.0"), ("Electrolyser", f"=G{u+1}*{I['ely_capex_usd']}/{I['fx']}/1000", "0.0"),
            ("Synthesis plant: mean of the two methods", f"=AVERAGE(G{t+5}:H{t+5})", "0.0"), ("First catalyst charge", f"={R3['for_economics']['catalyst_t']:.4f}*{I['cat_eur_kg']}/1000", "0.0"),
            ("Owner's costs", f"={I['owners']}*SUM(G{u+2}:G{u+4})", "0.0"), ("Total capital", f"=SUM(G{u+2}:G{u+5})", "0.0"), ("Electrolyser share", f"=IF(G{u+6}=0,0,G{u+2}/G{u+6})", "0.0%"),
            ("Kasso, as reported in the press", 150, "0.0"), ("Difference", f"=IF(G{u+8}=0,0,G{u+6}/G{u+8}-1)", "0.0%")]
    for k, (a, v, f) in enumerate(rows, 1):
        if isinstance(v, str) and "{mw}" in v:
            v = v.format(mw=st["ref"]["bal_mw"].split("B")[-1])
        put(ws, f"B{u+k}", a, F_B if "Total" in a else F_N)
        put(ws, f"G{u+k}", v, F_IN if not isinstance(v, str) else (F_LINK if "!" in v else F_CALC), f)
    put(ws, f"B{u+11}", "Equipment costs come from output/3_capital_cost/equipment_list.csv, already in 2026 euros for Denmark. Turton et al. Appendix A (CEPCI 397); Towler & Sinnott Table 7.2 (CEPCI 532.9).", F_S)
    ws.freeze_panes = "C2"
    synth_ref = f"'Capital cost'!$G${u+3}"

    # ------------------------------------------------------------------ LCOM
    ws = wb.create_sheet("LCOM")
    header(ws, 1, ["Quantity", "Value", "Unit", "How it is calculated"], [52, 16, 18, 95])
    b, f4 = R4["base"]["supply"], R3["for_economics"]
    L, r = {}, 2

    def line(key, name, val, unit, how="", fmt="#,##0.0", bold=False):
        nonlocal r
        put(ws, f"A{r}", name, F_B if bold else F_N); put(ws, f"C{r}", unit); put(ws, f"D{r}", how, F_S, wrap=True)
        font = F_IN if not isinstance(val, str) else (F_LINK if "Inputs!" in val or "'!" in val or "Balance!" in val else F_CALC)
        put(ws, f"B{r}", val, F_B if bold else font, fmt)
        L[key] = f"$B${r}"
        r += 1

    def sec(text):
        nonlocal r
        section(ws, r, text, 4)
        r += 1

    opt = "Least-cost plant with hourly matching, 2025 hours: output/4_economics/power_cases.csv"
    sec("Plant from the power optimisation (pasted from Python)")
    line("Q", "Methanol", 42000, "t/yr", "", "#,##0")
    line("mw0", "Electrolyser at 63% efficiency", b["ely_mw"], "MW", opt)
    line("flh", "Electrolyser full-load hours", b["ely_full_load_h"], "h/yr", opt, "#,##0")
    line("sto", "Hydrogen store", b["store_t"], "t", opt)
    line("syn", "Synthesis capacity", b["syn_t_h"], "t/h", opt, "0.00")
    line("ratio", "Energy cost / average spot price", b["energy_eur_per_mwh"] / 75.0, "ratio", "PPA cost less surplus sales plus cheap-hour purchases, per MWh used, over the 75 EUR/MWh average", "0.000")
    sec("Yields")
    line("h2", "Hydrogen per tonne", f4["h2_kg"], "kg", "", "0.0")
    line("co2", "CO2 per tonne", f4["co2_t"], "t", "", "0.000")
    line("aux", "Compressors, pumps, fans", f4["loop_mwh"] + 0.047, "MWh/t", "", "0.000")
    line("cat", "Catalyst charge", f4["catalyst_t"], "t")
    line("wat", "Water: electrolysis feed and cooling make-up", f4["water_t"], "t/t", "", "0.00")
    line("o2", "Oxygen per tonne", f4["o2_t"], "t", "", "0.00")
    line("mwh", "Electricity per tonne", f"={L['h2']}*33.33/{I['eff']}/1000+{L['aux']}", "MWh", "H2 x 33.33 kWh/kg / efficiency + auxiliaries", "0.00")
    sec("Capital, EUR million")
    line("mw", "Electrolyser size at the chosen efficiency", f"={L['mw0']}*0.63/{I['eff']}", "MW")
    line("c1", "Electrolyser", f"={L['mw']}*{I['ely_capex_usd']}/{I['fx']}/1000", "EUR million")
    line("c2", "Synthesis plant", f"={synth_ref}*{I['synth_factor']}*({I['location']}/1.15)*({I['cepci']}/887)*(1.106/{I['fx']})*({L['syn']}/5.25)^0.65", "EUR million", "Base estimate scaled with capacity^0.65")
    line("c3", "Hydrogen store", f"={L['sto']}*{I['store_eur_kg']}/1000", "EUR million")
    line("c4", "First catalyst charge", f"={L['cat']}*{I['cat_eur_kg']}/1000", "EUR million")
    line("c5", "Owner's costs", f"={I['owners']}*({L['c1']}+{L['c2']}+{L['c3']}+{L['c4']})", "EUR million")
    line("cap", "Total capital", f"={L['c1']}+{L['c2']}+{L['c3']}+{L['c4']}+{L['c5']}", "EUR million", "", bold=True)
    line("stk", "One set of replacement stacks", f"={L['mw']}*{I['stack_eur']}/1000", "EUR million")
    sec("Yearly operating cost, EUR million")
    line("o_e", "Electricity", f"={L['Q']}*{L['mwh']}*{I['power']}*{L['ratio']}/10^6", "EUR million")
    line("o_t", "Grid and system tariffs", f"={L['Q']}*{L['mwh']}*{I['tariff']}/10^6", "EUR million")
    line("o_c", "CO2", f"={L['Q']}*{L['co2']}*{I['co2_eur']}/10^6", "EUR million")
    line("o_f", "Fixed: maintenance, insurance, staff", f"={L['c1']}*{I['ely_om']}+({L['c2']}+{L['c3']})*{I['syn_om']}+({L['c1']}+{L['c2']}+{L['c3']})*{I['insurance']}+{I['staff']}*{I['wage']}/10^6", "EUR million")
    line("o_o", "Water and catalyst", f"={L['Q']}*{L['wat']}*{I['water_eur']}/10^6+{L['c4']}/{I['cat_life']}", "EUR million")
    line("o_x", "Oxygen sold", f"=-{L['Q']}*{L['o2']}*{I['o2_eur']}/10^6", "EUR million")
    line("op", "Total operating cost", f"=SUM({L['o_e']}:{L['o_x']})", "EUR million", "", bold=True)
    line("wc", "Working capital", f"={L['op']}*45/365", "EUR million", "45 days of operating cost, returned at the end")
    sec("Stack replacements")
    first = r
    for k in range(1, 7):
        line(f"s{k}", f"Replacement {k}: end of year", f"=ROUNDUP({k}*{I['stack_life']}/{L['flh']}-0.000000001,0)", "year", "Counted only if before the end of plant life", "0")
    sec("Levelised cost, EUR/t")
    line("crf", "Capital recovery factor", f"={I['wacc']}*(1+{I['wacc']})^{I['life']}/((1+{I['wacc']})^{I['life']}-1)", "1/yr", "i(1+i)^n / ((1+i)^n - 1)", "0.0000")
    line("pvc", "Capital at the start of operation", f"={L['cap']}*(0.5*(1+{I['wacc']})+0.5)", "EUR million", "Half spent one year earlier")
    line("pvs", "Present value of stacks", "=" + "+".join(f"IF({L[f's{k}']}<{I['life']},{L['stk']}/(1+{I['wacc']})^{L[f's{k}']},0)" for k in range(1, 7)), "EUR million")
    g = lambda e: f"={e}/{L['Q']}*10^6"
    line("l1", "Electricity", g(L["o_e"]), "EUR/t", "", "#,##0")
    line("l2", "Grid tariffs", g(L["o_t"]), "EUR/t", "", "#,##0")
    line("l3", "CO2", g(L["o_c"]), "EUR/t", "", "#,##0")
    line("l4", "Plant capital", g(f"{L['pvc']}*{L['crf']}"), "EUR/t", "", "#,##0")
    line("l5", "Stack replacement", g(f"{L['pvs']}*{L['crf']}"), "EUR/t", "", "#,##0")
    line("l6", "Fixed operating cost", g(L["o_f"]), "EUR/t", "", "#,##0")
    line("l7", "Water, catalyst, working capital, oxygen", g(f"({L['o_o']}+{L['o_x']}+{L['wc']}*{I['wacc']})"), "EUR/t", "", "#,##0")
    line("lcom", "Levelised cost of methanol", f"=SUM({L['l1']}:{L['l7']})", "EUR/t", "", "#,##0.0", bold=True)
    ws[L["lcom"].replace("$", "")].fill = FILL_K
    line("py", "Same number from Python (base inputs)", R4["base"]["lcom_eur_t"], "EUR/t", "output/4_economics/results.json")
    line("chk", "Difference", f"={L['lcom']}-{L['py']}", "EUR/t", "Zero while the inputs are at their base values", "0.000")
    ws.freeze_panes = "A2"
    Lx = {k: "LCOM!" + v for k, v in L.items()}

    # ------------------------------------------------------------------ Cash flow
    ws = wb.create_sheet("Cash flow")
    put(ws, "A1", "Discounted cash flow, EUR million, real 2026 money", F_B)
    put(ws, "A2", "Methanol price, EUR/t"); put(ws, "C2", f"={Lx['lcom']}", F_LINK, "#,##0", fill=FILL_K); put(ws, "D2", "Type a price here to see NPV and IRR; the default is the levelised cost, which gives NPV = 0", F_S)
    put(ws, "A3", "Tax rate"); put(ws, "C3", 0.0, F_IN, "0%", fill=FILL_K); put(ws, "D3", "0% in the base case (return before tax). Danish corporate tax: 22%", F_S)
    put(ws, "A4", "Depreciation, declining balance"); put(ws, "C4", 0.25, F_IN, "0%")
    put(ws, "A5", "Net present value, EUR million", F_B); put(ws, "A6", "Internal rate of return", F_B)
    hdr = ["Year", "Operating?", "Capital and stacks", "Revenue", "Operating cost", "Working capital", "Book value before depreciation", "Depreciation", "Taxable profit", "Loss carried forward", "Tax", "Net cash flow", "Discount factor", "Present value"]
    header(ws, 8, hdr, [8, 11] + [14] * 12)
    r0, nmax = 9, 32
    for k in range(nmax):
        q = r0 + k
        y = f"$A{q}"
        put(ws, f"A{q}", k - 1, F_N, "0")
        put(ws, f"B{q}", f"=IF(AND({y}>=1,{y}<={I['life']}),1,0)", fmt="0")
        stacks = "+".join(f"IF(AND({y}={Lx[f's{j}']},{y}<{I['life']}),{Lx['stk']},0)" for j in range(1, 7))
        put(ws, f"C{q}", f"=-0.5*{Lx['cap']}" if k < 2 else f"=-({stacks})", F_LINK, "#,##0.0;(#,##0.0);-")
        put(ws, f"D{q}", f"=B{q}*$C$2*{Lx['Q']}/10^6", F_LINK, "#,##0.0;(#,##0.0);-")
        put(ws, f"E{q}", f"=-B{q}*{Lx['op']}", F_LINK, "#,##0.0;(#,##0.0);-")
        put(ws, f"F{q}", f"=IF({y}=0,-{Lx['wc']},IF({y}={I['life']},{Lx['wc']},0))", F_LINK, "#,##0.0;(#,##0.0);-")
        put(ws, f"G{q}", f"=-C{q}" if k == 0 else f"=G{q-1}-H{q-1}-C{q}", fmt="#,##0.0;(#,##0.0);-")
        put(ws, f"H{q}", f"=IF({y}={I['life']},G{q},B{q}*$C$4*G{q})", F_LINK, "#,##0.0;(#,##0.0);-")
        put(ws, f"I{q}", f"=D{q}+E{q}-H{q}", fmt="#,##0.0;(#,##0.0);-")
        put(ws, f"J{q}", "=MAX(0,-I%d)" % q if k == 0 else f"=MAX(0,J{q-1}-I{q})", fmt="#,##0.0;(#,##0.0);-")
        put(ws, f"K{q}", "=0" if k == 0 else f"=-$C$3*MAX(0,I{q}-J{q-1})", fmt="#,##0.0;(#,##0.0);-")
        put(ws, f"L{q}", f"=C{q}+D{q}+E{q}+F{q}+K{q}", fmt="#,##0.0;(#,##0.0);-")
        put(ws, f"M{q}", f"=(1+{I['wacc']})^-{y}", F_LINK, "0.000")
        put(ws, f"N{q}", f"=L{q}*M{q}", fmt="#,##0.0;(#,##0.0);-")
    e = r0 + nmax - 1
    put(ws, "C5", f"=SUM(N{r0}:N{e})", F_B, "#,##0.0;(#,##0.0);0.0"); put(ws, "C6", f'=IFERROR(IRR(L{r0}:L{e},0.08),"none")', F_B, "0.0%")
    ws.freeze_panes = "B9"

    # ------------------------------------------------------------------ Power rules
    ws = wb.create_sheet("Power rules")
    c = pd.read_csv(P4 / "lcom_by_case.csv")
    names = {"case": "Electricity rule", "year_shape": "Year of hourly data", "lcom_eur_t": "LCOM, EUR/t", "electrolyser_MW": "Electrolyser, MW", "full_load_h": "Full-load hours", "h2_store_t": "H2 store, t", "synthesis_t_h": "Synthesis, t/h",
             "solar_gwh": "Solar contracted, GWh", "wind_gwh": "Wind contracted, GWh", "bought_gwh": "Bought at spot, GWh", "sold_gwh": "Surplus sold, GWh", "curtailed_gwh": "Curtailed, GWh", "energy_eur_mwh": "Energy, EUR/MWh", "delivered_eur_mwh": "Delivered, EUR/MWh", "capex_MEUR": "Capital, EUR million"}
    header(ws, 1, [names[k] for k in c.columns], [40] + [13] * (len(c.columns) - 1))
    for i, row in enumerate(c.itertuples(index=False), 2):
        for j, v in enumerate(row):
            cell = ws.cell(row=i, column=j + 1, value=v)
            cell.font = F_N if j == 0 else F_IN
            cell.number_format = "0" if j == 1 else ("#,##0" if j in (2, 4) else "#,##0.0")
    put(ws, f"A{len(c)+3}", "Each row is a linear programme over 8,760 real DK1 hours (step4_power_supply.py). Prices keep the year's shape and are scaled to a 75 EUR/MWh average.", F_S)
    ws.freeze_panes = "B2"

    # ------------------------------------------------------------------ Sensitivity
    ws = wb.create_sheet("Sensitivity")
    header(ws, 1, ["Input", "Unit", "Low", "Base", "High", "LCOM at low", "LCOM at high", "Swing, EUR/t"], [52, 24, 12, 12, 12, 14, 14, 14])
    t = pd.read_csv(P4 / "tornado.csv")
    for i, row in enumerate(t.itertuples(index=False), 2):
        f = "0.0%" if row.unit.startswith("fraction") else ("#,##0" if abs(row.high) >= 1000 else "0.00##")
        put(ws, f"A{i}", row.label); put(ws, f"B{i}", row.unit)
        for col, v in zip("CDE", (row.low, row.base, row.high)):
            put(ws, f"{col}{i}", v, F_IN, f)
        put(ws, f"F{i}", row.lcom_low, F_IN, "#,##0"); put(ws, f"G{i}", row.lcom_high, F_IN, "#,##0"); put(ws, f"H{i}", f"=ABS(G{i}-F{i})", fmt="#,##0")
    q = len(t) + 4
    m = R4["monte_carlo"]
    put(ws, f"A{q}", f"Monte Carlo, {m['draws']:,} draws, EUR/t (output/4_economics/results.json)", F_B)
    for k, p in enumerate(("P5", "P10", "P25", "P50", "P75", "P90", "P95", "mean", "sd"), 1):
        put(ws, f"A{q+k}", p); put(ws, f"D{q+k}", m[p], F_IN, "#,##0")
    v = pd.read_csv(P4 / "mc_variance_shares.csv").head(8)
    put(ws, f"F{q}", "Share of variance", F_B)
    for k, row in enumerate(v.itertuples(index=False), 1):
        put(ws, f"F{q+k}", row.share_of_variance, F_IN, "0.0%"); put(ws, f"G{q+k}", row.label)
    ws.freeze_panes = "A2"

    # ------------------------------------------------------------------ Design choices
    ws = wb.create_sheet("Design choices")
    d = pd.read_csv(P4 / "design_economics.csv")
    cols = [("design", "Design", 40, None), ("h2_kg_per_t", "Hydrogen, kg/t", 13, "0.0"), ("co2_t_per_t", "CO2, t/t", 11, "0.000"), ("recycle_ratio", "Recycle ratio", 11, "0.0"), ("T_max_C", "Peak temperature, C", 13, "0"),
            ("carbon_efficiency", "Carbon efficiency", 12, "0.0%"), ("steam_surplus_MW", "Steam surplus, MW", 12, "0.00"), ("synthesis_plant_MEUR", "Synthesis plant, EUR million", 14, "0.0"), ("lcom_eur_t", "LCOM, EUR/t", 12, "#,##0")]
    header(ws, 1, [c[1] for c in cols] + ["Change, EUR/t"], [c[2] for c in cols] + [12])
    for i, row in enumerate(d.itertuples(index=False), 2):
        for j, (k, _, _, f) in enumerate(cols):
            put(ws, f"{'ABCDEFGHI'[j]}{i}", getattr(row, k), F_N if j == 0 else F_IN, f)
        put(ws, f"J{i}", f"=I{i}-$I$2", fmt="+#,##0;-#,##0;0")
    put(ws, f"A{len(d)+3}", "Each row is a new solution of the plant with resized, recosted equipment. A negative steam surplus is made up by an electric boiler. Feed gases are assumed pure.", F_S)

    # ------------------------------------------------------------------ RFNBO
    ws = wb.create_sheet("RFNBO")
    header(ws, 1, ["Greenhouse-gas balance (Delegated Regulation 2023/1185)", "Matched renewable power", "All DK1 grid power", "Unit", "Basis"], [56, 18, 18, 14, 90])
    g = R4["rfnbo"]
    rows = [("Emissions of DK1 power, 2025", g["dk1_2025_g_per_kwh"], g["dk1_2025_g_per_kwh"], "g CO2e/kWh", "Energinet generation data; combustion CO2, CH4 and N2O plus 15% for fuel supply (assumption)"),
            ("Electrolyser power not matched with renewables", 0, f"={Lx['h2']}*33.33/{I['eff']}/1000", "MWh/t", "Matched power counts as zero"),
            ("Compressors, pumps, fans", f"={Lx['aux']}", f"={Lx['aux']}", "MWh/t", "Always grid power"),
            ("CO2 purification", f"=0.123*{Lx['co2']}", f"=0.123*{Lx['co2']}", "MWh/t", "0.123 MWh per t CO2, Danish Energy Agency"),
            ("Emissions from power", "=B2*SUM(B3:B5)/19.9", "=C2*SUM(C3:C5)/19.9", "g CO2e/MJ", "19.9 GJ per t methanol"),
            ("CO2 delivery, 50 km by road", f"={Lx['co2']}*50*0.1/19.9", f"={Lx['co2']}*50*0.1/19.9", "g CO2e/MJ", "0.1 kg CO2e per t km (assumption)"),
            ("Water, chemicals, catalyst", 0.5, 0.5, "g CO2e/MJ", "ASSUMPTION"),
            ("Methanol delivery, 300 km by road", "=300*0.1/19.9", "=300*0.1/19.9", "g CO2e/MJ", "ASSUMPTION"),
            ("Total", "=SUM(B6:B9)", "=SUM(C6:C9)", "g CO2e/MJ", "Biogenic CO2 in the fuel: credited when captured, released when burned, net zero"),
            ("Limit: 70% below 94 g CO2e/MJ", "=0.3*94", "=0.3*94", "g CO2e/MJ", "Directive (EU) 2018/2001 and Delegated Regulation 2023/1185"),
            ("Saving against the fossil comparator", "=1-B10/94", "=1-C10/94", "%", ""),
            ("Meets the limit?", '=IF(B10<=B11,"Yes","No")', '=IF(C10<=C11,"Yes","No")', "", "")]
    for i, (a, b1, c1, un, src) in enumerate(rows, 2):
        put(ws, f"A{i}", a, F_B if a in ("Total", "Meets the limit?") else F_N)
        for col, v in (("B", b1), ("C", c1)):
            put(ws, f"{col}{i}", v, F_IN if not isinstance(v, str) else (F_LINK if "!" in v else F_CALC), "0.0%" if un == "%" else "0.00")
        put(ws, f"D{i}", un); put(ws, f"E{i}", src, F_S)
    z = pd.read_csv(P4 / "zone_renewable_share.csv")
    put(ws, "A16", "DK1 bidding zone, year by year", F_B); put(ws, "B16", "Renewable share", F_B); put(ws, "C16", "g CO2e/MJ", F_B); put(ws, "E16", "Above 90%: grid power counts as renewable (Art. 4(1)). Below 18 g/MJ: no additionality test (Art. 4(2)). 2026 runs to 10 December.", F_S)
    for i, row in enumerate(z.itertuples(index=False), 17):
        put(ws, f"A{i}", str(int(row.year))); put(ws, f"B{i}", row.renewable_share, F_IN, "0.0%"); put(ws, f"C{i}", row.g_per_mj, F_IN, "0.0")

    # ------------------------------------------------------------------ Gas link
    ws = wb.create_sheet("Gas link")
    header(ws, 1, ["Add-on: gas price, power price and methanol", "Value", "Unit", "Note"], [58, 14, 16, 95])
    p = RA["pass_through"]
    rows = [("DK1 power on TTF gas: slope", p["slope_eur_mwh_per_eur_mwh"], "EUR per EUR", f"{p['months']} monthly averages; t = {p['t']:.1f}, R2 = {p['r2']:.2f}", "0.00"), ("Intercept", p["intercept"], "EUR/MWh", "", "0.0"),
            ("e-Methanol on spot power, per 1 EUR/MWh of gas", RA["per_1_eur_mwh_gas"]["e_methanol_spot_eur_t"], "EUR/t", "", "0.0"), ("Fossil methanol, per 1 EUR/MWh of gas", RA["per_1_eur_mwh_gas"]["fossil_methanol_eur_t"], "EUR/t", "35 GJ/t net, IEA", "0.0"),
            ("Gas price at which fixed-price e-methanol matches fossil methanol", RA["breakeven_ttf_fixed_price"], "EUR/MWh", f"TTF averaged {RA['ttf_2022_average']:.0f} in 2022", "0"),
            ("Cost gap to fossil, P10-P90 width: gas and power linked", RA["gap_spot_linked"]["range"], "EUR/t", "Spot-powered plant", "#,##0"), ("Same, drawn independently", RA["gap_spot_if_drawn_independently"]["range"], "EUR/t", "What a Monte Carlo without the link would report", "#,##0")]
    for i, (a, v, un, src, f) in enumerate(rows, 2):
        put(ws, f"A{i}", a); put(ws, f"B{i}", v, F_IN, f); put(ws, f"C{i}", un); put(ws, f"D{i}", src, F_S)
