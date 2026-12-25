"""Step 7: the figures, drawn only from the tables and results that steps 1 to 6 wrote."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CAPITAL, ECONOMICS, EQUILIBRIUM, FIGURES, FLOWSHEET, GAS_LINK
from emethanol.distillation import bubble

BLUE, ORANGE, GREEN, GREY, LIGHT, INK = "#1f5fbf", "#d9601a", "#1b8a6b", "#6b6b6b", "#c4c4c4", "#1a1a1a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "legend.frameon": False})
load = lambda folder, name: json.loads((folder / name).read_text())


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def bars(ax, names, values, colors=BLUE, fmt="{:,.0f}", room=1.15):
    """Horizontal bars, first name on top, each labelled with its value."""
    y = -np.arange(len(names))
    ax.barh(y, values, color=colors, height=0.62)
    for i, v in zip(y, values):
        ax.text(v + max(values) * 0.012, i, fmt.format(v), va="center")
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(values) * room)


def flowsheet():
    s, r = load(FLOWSHEET, "summary.json"), load(CAPITAL, "capex_summary.json")["for_economics"]
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.set(xlim=(0, 110), ylim=(4, 48))
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=color + "18", ec=color, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.3, linespacing=1.35)

    def arrow(points, text="", at=None, color=INK, ha="center"):
        xs, ys = zip(*points)
        ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=1.3, solid_capstyle="butt")
        ax.annotate("", points[-1], points[-2], arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.3, "shrinkA": 0, "shrinkB": 0})
        if text:
            ax.text(*at, text, fontsize=8, ha=ha, va="center", color=color, linespacing=1.3)

    box(12, 30, 16, 10, "Electrolyser\n63% efficient", BLUE)
    box(12, 7, 16, 10, "Compressor\n4 stages", GREY)
    box(40, 16, 16, 15, f"Reactor\n78 bar\n245 °C\n{s['base']['per_pass_co2_conversion']:.0%} of CO₂\nper pass", ORANGE)
    box(64, 16, 12, 15, "Separator\n40 °C", GREY)
    box(84, 16, 12, 15, "Column\n42 stages", GREY)
    arrow([(0, 35), (12, 35)], f"Power\n{s['electricity_MWh_per_t']['electrolysis']:.1f} MWh", (5, 39), BLUE)
    arrow([(0, 12), (12, 12)], f"CO₂\n{r['co2_t']:.2f} t", (5, 16))
    arrow([(28, 35), (34, 35), (34, 26), (40, 26)], f"H₂\n{r['h2_kg']:.0f} kg", (32, 39), BLUE)
    arrow([(20, 40), (20, 45)], f"O₂  {r['o2_t']:.1f} t", (21.5, 43.5), GREY, "left")
    arrow([(28, 12), (34, 12), (34, 21), (40, 21)])
    arrow([(56, 23.5), (64, 23.5)])
    arrow([(76, 23.5), (84, 23.5)], "Crude", (79.7, 25.6))
    arrow([(70, 31), (70, 39), (48, 39), (48, 31)], f"Unreacted gas goes round again:\n{s['base']['recycle_ratio']:.1f} × the fresh feed", (59, 43), ORANGE)
    arrow([(70, 39), (78, 39)], "Purge 1%\n(burned for heat)", (79, 39), GREY, "left")
    arrow([(96, 27), (101, 27)], "Methanol\n1 t", (102, 27), INK, "left")
    arrow([(90, 16), (90, 10)], f"Water {s['water']['made_in_reactor_t_per_t']:.2f} t", (90, 8))
    save(fig, "fig1_flowsheet.png")


def equilibrium():
    g = pd.read_csv(EQUILIBRIUM / "equilibrium_map.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    for p, c in ((30, LIGHT), (50, GREY), (78, ORANGE), (100, BLUE)):
        q = g[g.P_bar == p]
        ax.plot(q.T_C, 100 * q.yield_pr, color=c, lw=2)
        ax.plot(q.T_C, 100 * q.yield_ideal, color=c, lw=1, ls=(0, (4, 3)))
        ax.annotate(f"{p} bar", (300, 100 * q.yield_pr.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center", color=INK)
    ax.plot([], [], color=INK, lw=2, label="Real gas (Peng–Robinson)")
    ax.plot([], [], color=INK, lw=1, ls=(0, (4, 3)), label="Ideal gas")
    ax.legend(loc="upper right")
    ax.set(xlabel="Temperature (°C)", ylabel="CO₂ converted to methanol\nat equilibrium (%)", ylim=(0, None), xlim=(180, 300))
    save(fig, "fig2_equilibrium.png")


def reactor():
    p, r = pd.read_csv(FLOWSHEET / "reactor_profile.csv"), load(FLOWSHEET, "summary.json")["reactor"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.9))
    a.plot(p.z_m, p.T_C, color=ORANGE, lw=2)
    a.axhline(245, color=GREY, lw=1, ls=(0, (4, 3)))
    a.text(7, 243.8, "Boiling water, 245 °C", ha="right", va="top", color=GREY, fontsize=8.5)
    a.set(xlabel="Distance along the tube (m)", ylabel="Gas temperature (°C)")
    for y, c, lab in (("y_H2O", BLUE, "Water"), ("y_CH3OH", ORANGE, "Methanol"), ("y_CO", GREY, "CO")):
        b.plot(p.z_m, 100 * p[y], color=c, lw=2)
        b.annotate(lab, (p.z_m.iloc[-1], 100 * p[y].iloc[-1]), xytext=(4, {"Water": -4, "Methanol": 5, "CO": 0}[lab]), textcoords="offset points", va="center", color=c)
    b.set(xlabel="Distance along the tube (m)", ylabel="Share of the gas (mol %)", ylim=(0, None))
    fig.tight_layout()
    save(fig, "fig3_reactor.png")


def heat_and_column():
    h, c = pd.read_csv(FLOWSHEET / "composite_hot.csv"), pd.read_csv(FLOWSHEET / "composite_cold.csv")
    st = pd.read_csv(FLOWSHEET / "column_stages.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.1))
    a.plot(h.H_MW, h.T_C, color=ORANGE, lw=2, label="Streams to cool")
    a.plot(c.H_MW, c.T_C, color=BLUE, lw=2, label="Streams to heat")
    a.legend(loc="upper left", fontsize=8.5)
    a.set(xlabel="Heat (MW)", ylabel="Temperature (°C)")
    x = np.linspace(0, 1, 101)
    b.plot(x, [bubble(v, 1.2)[1] for v in x], color=BLUE, lw=2)
    b.plot([0, 1], [0, 1], color=LIGHT, lw=1)
    xs, ys = [st.y_vapour[0]], [st.y_vapour[0]]
    for i in range(len(st)):
        xs += [st.x_liquid[i]] * 2
        ys += [st.y_vapour[i], st.y_vapour[i + 1] if i + 1 < len(st) else st.x_liquid[i]]
    b.plot(xs, ys, color=ORANGE, lw=1)
    b.set(xlabel="Methanol in the liquid (mol fraction)", ylabel="Methanol in the vapour", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    save(fig, "fig4_heat_and_column.png")


def capital():
    s = load(CAPITAL, "capex_summary.json")
    c, m = s["total_capital_MEUR"], s["synthesis_plant_MEUR"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    bars(a, ["Electrolyser", "Synthesis plant", "Owner's costs", "First catalyst"], [c["electrolyser"], c["synthesis_plant"], c["owners_costs"], c["first_catalyst"]], fmt="{:.0f}")
    a.set_xlabel("Reference plant (EUR million)")
    bars(b, ["Turton", "Towler & Sinnott", "Danish Energy\nAgency"], [m["turton"]["total"], m["towler"]["total"], m["danish_energy_agency"]], [BLUE, BLUE, LIGHT], "{:.0f}")
    used = m["base_mean_of_turton_and_towler"]
    b.axvline(used, color=INK, lw=1, ls=(0, (4, 3)))
    b.set_ylim(-2.5, 0.95)
    b.text(used, 0.6, f"used: {used:.0f}", ha="center", va="center", fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    b.set_xlabel("Synthesis plant by method (EUR million)")
    fig.tight_layout()
    save(fig, "fig5_capital_cost.png")


def cost_parts(R):
    p = {k: v for k, v in sorted(R["base"]["parts_eur_t"].items(), key=lambda kv: -kv[1]) if v > 0}
    power = ("Electricity", "Grid tariffs")
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    bars(ax, [k.replace("CO2", "CO₂").replace("H2 ", "H₂ ") for k in p], list(p.values()), [ORANGE if k in power else BLUE for k in p])
    ax.set_xlabel(f"EUR per tonne of methanol (total {R['base']['lcom_eur_t']:,.0f}). Orange: electricity and its delivery")
    save(fig, "fig6_cost_breakdown.png")


def rules(R):
    r = R["rules"]
    rows = [("Spot power, not renewable", "spot"), ("Monthly matching", "monthly"), ("Hourly, 90% of output renewable", "hourly_90"), ("Hourly, 95% of output renewable", "hourly_95"),
            ("Hourly, all output renewable", "hourly"), ("Hourly, with a salt cavern for H₂", "hourly_cavern")]
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    bars(ax, [n for n, _ in rows], [r[k] for _, k in rows], [ORANGE if k == "hourly" else BLUE if k == "monthly" else LIGHT for _, k in rows])
    ax.set_xlabel("Levelised cost (EUR per tonne)")
    save(fig, "fig7_electricity_rules.png")


def dispatch():
    h = pd.read_csv(ECONOMICS / "dispatch_hourly_matching_2025.csv.gz", index_col=0, parse_dates=True).loc["2025-03-08":"2025-03-21"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    a.fill_between(h.index, h.solar + h.wind, color=LIGHT, lw=0, label="Contracted wind and solar")
    a.plot(h.index, h.ely, color=BLUE, lw=1.6, label="Electrolyser")
    a.set_ylabel("Power (MW)")
    a.set_ylim(0, (h.solar + h.wind).max() * 1.25)
    a.legend(loc="upper left", ncol=2, fontsize=8.5)
    b.plot(h.index, h.level / 1000, color=ORANGE, lw=1.6, label="Hydrogen in store (t)")
    b.plot(h.index, h.syn, color=GREEN, lw=1.6, ls=(0, (5, 1.5)), label="Methanol made (t per hour)")
    b.set_ylabel("t, or t per hour")
    b.set_ylim(0, (h.level / 1000).max() * 1.4)
    b.legend(loc="upper left", ncol=2, fontsize=8.5)
    b.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    b.xaxis.set_major_formatter(lambda x, _: f"{mdates.num2date(x).day} {mdates.num2date(x):%b}")
    b.set_xlim(h.index[0], h.index[-1])
    save(fig, "fig8_dispatch.png")


def tornado(R, n=10):
    t, L = pd.read_csv(ECONOMICS / "tornado.csv").head(n), R["base"]["lcom_eur_t"]
    name = {"power": "Power price (EUR/MWh)", "eff": "Electrolyser efficiency", "wacc": "Required return", "ely_capex_usd": "Electrolyser cost (USD/kW)", "tariff": "Grid tariffs (EUR/MWh)",
            "synth_factor": "Synthesis plant cost (× base)", "co2_eur": "CO₂ delivered (EUR/t)", "fx": "US dollars per euro", "store_eur_kg": "H₂ store (EUR/kg)", "ely_om": "Electrolyser upkeep (% a year)"}
    fig, ax = plt.subplots(figsize=(7, 3.9))
    for i, r in enumerate(t.itertuples()):
        for v, x in ((r.lcom_low - L, r.low), (r.lcom_high - L, r.high)):
            ax.barh(-i, v, color=ORANGE if v > 0 else BLUE, height=0.62)
            s = f"{x:.0%}" if r.unit.startswith("fraction") else f"{x:,.0f}" if abs(x) >= 10 or x == int(x) else f"{x:g}"
            ax.text(v + (5 if v > 0 else -5), -i, s, va="center", ha="left" if v > 0 else "right", fontsize=8.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(-np.arange(len(t)), [name.get(r.key, r.label) for r in t.itertuples()])
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.10)
    ax.set_xlabel(f"Change in cost from the base case of EUR {L:,.0f} (EUR per tonne)")
    save(fig, "fig9_sensitivity.png")


def monte_carlo(R):
    h, m, k = pd.read_csv(ECONOMICS / "mc_histogram.csv"), R["monte_carlo"], R["market"]
    mid = (h.lcom_from + h.lcom_to) / 2
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(mid, h["count"], width=(h.lcom_to - h.lcom_from) * 0.9, color=[BLUE if m["P10"] <= x <= m["P90"] else LIGHT for x in mid])
    top = h["count"].max()
    for x, t in ((k["fossil_posted_eur_t"], "Fossil methanol,\nposted price"), (m["P50"], "Median"), (k["fueleu_2035"]["ceiling"], "Shipping ceiling\nfrom 2034"), (k["fueleu_2030"]["ceiling"], "Shipping ceiling\nto 2033")):
        ax.plot([x, x], [0, top * 1.05], color=INK, lw=1, ls=(0, (4, 3)))
        ax.text(x, top * 1.07, f"{t}\n{x:,.0f}", ha="right" if "from" in t else "left" if t == "Median" else "center", va="bottom", fontsize=8.5)
    ax.set(xlabel="Levelised cost (EUR per tonne). Blue: the middle 80% of draws", xlim=(750, 2850), ylim=(0, top * 1.05))
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "fig10_monte_carlo.png")


def grid(R):
    z = pd.read_csv(ECONOMICS / "zone_renewable_share.csv")
    x, lim = np.arange(len(z)), R["rfnbo"]["max_grid_g_per_kwh"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a.bar(x, 100 * z.renewable_share, color=BLUE, width=0.62)
    a.axhline(90, color=INK, lw=1, ls=(0, (4, 3)))
    a.text(-0.4, 91.5, "90%: matching no longer needed", fontsize=8.5)
    b.bar(x, z.g_per_kwh, color=BLUE, width=0.62)
    b.axhline(lim, color=INK, lw=1, ls=(0, (4, 3)))
    b.text(5.4, lim + 45, f"Above {lim:.0f}, a plant run\non grid power fails", fontsize=8.5, ha="right")
    for ax, v, f in ((a, 100 * z.renewable_share, "{:.0f}"), (b, z.g_per_kwh, "{:.0f}")):
        for i, q in zip(x, v):
            ax.text(i, 8 if ax is b else q / 2, f.format(q), ha="center", va="center", color="white", fontsize=8.5)
        ax.set_xticks(x, z.year)
    a.set(ylabel="Renewable share of DK1 power (%)", ylim=(0, 105))
    b.set(ylabel="Emissions of DK1 power (g CO₂e/kWh)")
    fig.tight_layout()
    save(fig, "fig11_grid.png")


def cost_down(R):
    p = R["cost_down_path"]
    n, lab = len(p), ["Base case", "Electrolyser\nUSD 1,700/kW", "Efficiency\n68%", "Power\nEUR 55/MWh", "Return\n6%", "Oxygen sold\nEUR 40/t", "All steps"]
    fig, ax = plt.subplots(figsize=(7, 3.1))
    ax.bar([0, n], [p[0]["lcom"], p[-1]["lcom"]], color=BLUE, width=0.62)
    for i in range(1, n):
        ax.bar(i, -p[i]["change"], bottom=p[i]["lcom"], color=GREEN, width=0.62)
        ax.text(i, p[i - 1]["lcom"] + 20, f"−{-p[i]['change']:.0f}", ha="center")
    for i, v in ((0, p[0]["lcom"]), (n, p[-1]["lcom"])):
        ax.text(i, v + 20, f"{v:,.0f}", ha="center")
    ax.axhline(875, color=INK, lw=1, ls=(0, (4, 3)))
    ax.text(n - 0.45, 850, "Fossil methanol, posted price: 875", ha="right", va="top", fontsize=8.5)
    ax.set_xticks(range(n + 1), lab, fontsize=8)
    ax.set(ylabel="EUR per tonne", ylim=(0, p[0]["lcom"] * 1.1))
    save(fig, "fig12_cost_down.png")


def gas():
    q, c, m = load(GAS_LINK, "gas_link_results.json"), pd.read_csv(GAS_LINK / "cost_vs_gas_price.csv"), pd.read_csv(GAS_LINK / "monthly_ttf_dk1.csv")
    s = q["pass_through"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    a.scatter(m.ttf, m.dk1, s=16, color=BLUE)
    x = np.array([5, m.ttf.max()])
    a.plot(x, s["intercept"] + s["slope_eur_mwh_per_eur_mwh"] * x, color=INK, lw=1)
    a.set(xlabel="Dutch gas, TTF (EUR/MWh)", ylabel="Danish power, DK1 (EUR/MWh)")
    for k, col, ls, lab in (("e_methanol_spot", BLUE, "-", "e-Methanol, spot power"), ("e_methanol_fixed", GREEN, (0, (5, 1.5)), "e-Methanol, fixed power price"), ("fossil", ORANGE, "-", "Fossil methanol")):
        b.plot(c.ttf, c[k], color=col, ls=ls, lw=2, label=lab)
    b.legend(fontsize=8, loc="upper left")
    b.set(xlabel="Dutch gas, TTF (EUR/MWh)", ylabel="Cost (EUR per tonne)", ylim=(0, 4300))
    fig.tight_layout()
    save(fig, "fig13_gas_link.png")


def main():
    R = load(ECONOMICS, "results.json")
    for f in (flowsheet, equilibrium, reactor, heat_and_column, capital, dispatch, gas):
        f()
    for f in (cost_parts, rules, tornado, monte_carlo, grid, cost_down):
        f(R)
    print("step 7: 13 figures")


if __name__ == "__main__":
    main()
