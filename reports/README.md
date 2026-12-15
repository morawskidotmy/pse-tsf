# Forecast results

Chronos-3, fine-tuned on two and a half years of Polish grid data, forecasting the next 24 hours
of national load and day-ahead price. Each forecast was made once a day and scored on what
actually happened — the model had never seen those hours.

*Last run 2026-12-15 01:26 CET · `amazon/chronos-3-small`, 14 daily forecasts*

## KSE load [MW]

![KSE load next 24 h](assets/forecast_load.png)

| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |
|---|---|---|---|---|---|---|
| Chronos-3 zero-shot | 350.4 | 467.7 | 0.259 | 127.745 | 91% | 0.29× |
| Chronos-3 fine-tuned | 420.1 | 542.3 | 0.311 | 130.697 | 78% | 0.35× |
| PSE forecast | 522.6 | 684.8 | 0.387 | 522.551 | – | 0.43× |
| Seasonal naive | 1,215.4 | 1,817.4 | 0.900 | 437.916 | 85% | 1.00× |

![KSE load error by lead time](assets/lead_load.png)

![KSE load daily accuracy](assets/daily_load.png)

## RCE day-ahead price [PLN/MWh]

![RCE day-ahead price next 24 h](assets/forecast_price.png)

| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |
|---|---|---|---|---|---|---|
| Chronos-3 zero-shot | 387.1 | 577.3 | 2.824 | 129.172 | 78% | 0.72× |
| Chronos-3 fine-tuned | 393.3 | 580.1 | 2.868 | 126.782 | 72% | 0.73× |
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
- Fine-tuning: all weights, 500 steps at lr 1e-05 over 3208 windows, on `cpu` in 1599s.
- Inference: native 15-minute resolution, context upsampling off for both models.
- Built with `chronos-forecasting` 3.0.0; data from the public PSE API (`api.raporty.pse.pl`).
