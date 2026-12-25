# Raw data

| File | Content | Source |
|---|---|---|
| `dk1_hourly.csv.gz` | Hourly, 1 Jan 2021 to 20 Dec 2026, UTC: day-ahead price (EUR/MWh), solar and onshore-wind capacity factors, output and gross consumption (MWh) for DK1. Output and consumption are settled to 11 Dec 2026 | Energinet, api.energidataservice.dk: `Elspotprices` (to 30 Sep 2025), `DayAheadPrices` (from 1 Oct 2025, quarter-hours averaged to hours), `ProductionConsumptionSettlement`, `CapacityPerMunicipality` (municipality numbers from 410 = DK1) |
| `dk1_generation_mix.csv` | Yearly generation by type with CO2, CH4 and N2O emissions, DK1, to 10 Dec 2026 | Energinet `DeclarationProduction` (125% heat allocation) |
| `ttf_monthly_average.csv` | Dutch TTF front-month gas future, monthly average of daily closes, EUR/MWh, October 2017 to October 2026 | Calculated from Yahoo Finance (TTF=F); the daily prices may not be redistributed |

Downloaded 21–22 December 2026. Energinet publishes its data openly through Energi Data Service (energidataservice.dk).
