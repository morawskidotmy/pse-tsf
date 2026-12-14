# Forecast results

Chronos-3, fine-tuned on two and a half years of Polish grid data, forecasting the next 24 hours
of national load and day-ahead price. Each forecast was made once a day and scored on what
actually happened — the model had never seen those hours.

*Last run 2026-12-15 00:54 CET · `amazon/chronos-3-small`, 14 daily forecasts*

## KSE load [MW]

![KSE load next 24 h](assets/forecast_load.png)

| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |
|---|---|---|---|---|---|---|
| Chronos-3 zero-shot | 369.2 | 483.6 | 0.273 | 131.500 | 92% | 0.30× |
| PSE forecast | 522.6 | 684.8 | 0.387 | 522.551 | – | 0.43× |
| Chronos-3 fine-tuned | 659.7 | 974.1 | 0.489 | 222.045 | 72% | 0.54× |
| Seasonal naive | 1,215.4 | 1,817.4 | 0.900 | 437.916 | 85% | 1.00× |

![KSE load error by lead time](assets/lead_load.png)

![KSE load daily accuracy](assets/daily_load.png)

## RCE day-ahead price [PLN/MWh]

![RCE day-ahead price next 24 h](assets/forecast_price.png)

| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |
|---|---|---|---|---|---|---|
| Chronos-3 fine-tuned | 380.8 | 582.2 | 2.777 | 126.643 | 78% | 0.71× |
| Chronos-3 zero-shot | 402.5 | 598.0 | 2.935 | 132.820 | 78% | 0.75× |
| Seasonal naive | 539.1 | 826.1 | 3.932 | 226.894 | 40% | 1.00× |

![RCE day-ahead price error by lead time](assets/lead_price.png)

![RCE day-ahead price daily accuracy](assets/daily_price.png)

## Skill vs seasonal naive

![skill](assets/skill.png)

## Fine-tuning

![training loss](assets/training.png)

## Accuracy across runs

![history](assets/history.png)

## Run details

- Reads the previous **168 hours**, forecasts the next **24 hours** at 15-minute resolution (UTC).
- One forecast per day for **14 days**, each scored on unseen actuals.
- Data: load: 2024-06-13 → 2026-12-14 · price: 2024-06-13 → 2026-12-15.
- Fine-tuning: all weights, 500 steps at lr 1e-05 over 3208 windows, on `cpu` in 2158s.
- Inference: native 15-minute resolution, context upsampling off for both models.
- Built with `chronos-forecasting` 3.0.0; data from the public PSE API (`api.raporty.pse.pl`).
