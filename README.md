# What Does e-Methanol Cost?

[![Tests](https://github.com/Emilio-Fuereder/e-methanol-tea/actions/workflows/tests.yml/badge.svg)](https://github.com/Emilio-Fuereder/e-methanol-tea/actions/workflows/tests.yml) [![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](requirements.txt) [![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

A plant the size of Kassø in Denmark, modelled from reaction kinetics to cash flow, under EU rules for renewable fuels.

Emilio Füreder, BSc Chemistry, ETH Zürich · December 2026 · [paper](paper/what_does_e_methanol_cost.pdf) · [Excel model](model/e-methanol_TEA.xlsx)

![Flowsheet](output/figures/fig1_flowsheet.png)

## The answer

A tonne costs €1,724, about twice the price of methanol made from gas. Half of that is electricity.

- How sure is the number? 80% of 20,000 Monte Carlo draws fall between €1,539 and €1,892.
- What drives it? The power price: €9.7 per tonne for each €1/MWh, and 66% of the uncertainty.
- What does not? The catalyst. More than doubling its activity saves €46.
- What do EU power rules cost? Hourly instead of monthly matching adds €126, of which €86 pays for the last 5% of output.
- Is it a renewable fuel? Yes with matched power: 3.7 g CO₂e/MJ against a limit of 28.2. On average grid power it narrowly fails.
- Who could pay? Shipping, until the end of 2033 (up to €2,654). From 2034 the ceiling is €1,489, below the cost.

![Cost under each electricity rule](output/figures/fig7_electricity_rules.png)

The rules are moving. Current law requires hourly matching from 2030. On 22 December 2026 the European Commission [proposed 2035 instead](https://energy.ec.europa.eu/news/hydrogen-delegated-regulations-commission-launches-call-feedback-revised-rules-2026-12-22_en). It is a draft and not yet law. For a plant that opens in 2030 the delay is worth at most €47 a tonne over its life.

## How it works

$$\mathrm{CO_2 + 3H_2 \rightleftharpoons CH_3OH + H_2O} \qquad \Delta H^\circ_{298} = -49.1\ \mathrm{kJ/mol}$$

1. Equilibrium with a real-gas equation of state (Peng–Robinson): 27% of the CO₂ could react in one pass at 250 °C and 78 bar.
2. Plant: a cooled tubular reactor with published kinetics (Vanden Bussche and Froment), a converged recycle loop, distillation and heat recovery. Result: 1.476 t CO₂, 203 kg H₂ and 11.07 MWh per tonne.
3. Capital cost: 34 pieces of equipment sized from the balance and priced with two textbook methods.
4. Power: a linear programme picks wind, solar, electrolyser, hydrogen store and operation over 8,760 real hours, under each EU rule.
5. Economics: levelised cost, cash flow, sensitivities, Monte Carlo, the EU emissions test and what buyers could pay.
6. Gas link: how the gas price reaches the cost of e-methanol through the power price.

## How it was checked

- Carbon, hydrogen and oxygen in against out: equal to 1 part in 10¹⁰.
- Equilibrium against Cantera: mole fractions agree to 2 × 10⁻¹².
- Methanol–water boiling against 25 measurements: 0.005 in vapour composition, 0.2 °C.
- CO₂ and H₂ per tonne against a published flowsheet with the same pressure and purge: −0.2% and −0.5%.
- Cost by formula, by yearly cash flow and in Excel: equal to the cent.
- Capital against the reported cost of Kassø: €159 million against about €150 million.

## Run it

```bash
git clone https://github.com/Emilio-Fuereder/e-methanol-tea.git
cd e-methanol-tea
pip install -r requirements.txt
python run_all.py            # about 2 minutes; uses the saved power optimisation
python run_all.py --power    # also solves the 18 power cases again (about 20 minutes more)
python -m pytest             # 46 tests, about 20 seconds
```

## How it is organised

| Path | Contents |
|---|---|
| `steps/` | `step1` to `step8`: equilibrium, flowsheet, capital cost, power supply, economics, gas link, figures, Excel |
| `emethanol/` | The model. Start with `equilibrium.py`, `reactor.py` and `process.py`; then `power.py` and `economics.py` |
| `data/manual/inputs.csv` | All 27 cost inputs with low, base and high value and source |
| `data/raw/` | Hourly Danish power data (Energinet) and monthly Dutch gas prices |
| `output/` | Results of each step, and all figures |
| `model/` | Excel model. Change a yellow cell and the cost, cash flow and emissions test update |

## Limitations

- The two methods for the synthesis plant differ by a factor of 1.8. This is an early-stage estimate, not a quotation.
- The optimiser knows prices and weather in advance. Start-ups, wear from changing load and ageing stacks are not modelled.
- Feeds are assumed pure, so impurities do not limit the purge.
- The emissions and renewable share of the Danish grid are own estimates from Energinet data.

## Licence and use

Code: [MIT](LICENSE). Data: Energinet and others, see [`data/raw/README.md`](data/raw/README.md). Written with an AI coding assistant; each block is checked against an independent code, measured data or a hand calculation. A student study, not investment advice.
