# Forecast results

Chronos-3, fine-tuned on two and a half years of Polish grid data, forecasting the next 24 hours
of national load and day-ahead price. Each forecast was made once a day and scored on what
actually happened — the model had never seen those hours.

*Last run 2026-12-14 22:34 CET · `amazon/chronos-3-base`, 14 daily forecasts*

## KSE load [MW]

![KSE load next 24 h](assets/forecast_load.png)

| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |
|---|---|---|---|---|---|---|
| Chronos-3 zero-shot | 370.4 | 475.5 | 0.274 | 126.444 | 90% | 0.30× |
| PSE forecast | 522.6 | 684.8 | 0.387 | 522.551 | – | 0.43× |
| Seasonal naive | 1,215.4 | 1,817.4 | 0.900 | 437.915 | 85% | 1.00× |
| Chronos-3 fine-tuned | 2,947.3 | 3,353.7 | 2.183 | 1138.110 | 22% | 2.43× |

![KSE load error by lead time](assets/lead_load.png)

![KSE load daily accuracy](assets/daily_load.png)

## RCE day-ahead price [PLN/MWh]

![RCE day-ahead price next 24 h](assets/forecast_price.png)

| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |
|---|---|---|---|---|---|---|
| Chronos-3 zero-shot | 423.8 | 622.3 | 3.091 | 136.522 | 77% | 0.79× |
| Seasonal naive | 539.1 | 826.1 | 3.932 | 226.894 | 40% | 1.00× |
| Chronos-3 fine-tuned | 629.6 | 816.6 | 4.592 | 246.442 | 35% | 1.17× |

![RCE day-ahead price error by lead time](assets/lead_price.png)

![RCE day-ahead price daily accuracy](assets/daily_price.png)

## Skill vs seasonal naive

![skill](assets/skill.png)

## Fine-tuning

![training loss](assets/training.png)

## Run details

- Reads the previous **168 hours**, forecasts the next **24 hours** at 15-minute resolution (UTC).
- One forecast per day for **14 days**, each scored on unseen actuals.
- Data: load: 2024-06-13 → 2026-12-14 · price: 2024-06-13 → 2026-12-15.
- Fine-tuning: all weights, 600 steps at lr 4e-05 over 3209 windows, on `cpu` in 3160s.
- Built with `chronos-forecasting` 3.0.0; data from the public PSE API (`api.raporty.pse.pl`).
