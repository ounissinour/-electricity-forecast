# Electricity consumption forecast (BME Data Science Competition)

Forecasts the 96 quarter-hour loads of day 40 for every (etap, consumer) series,
using days 1-38. The metric is MAE. The model is one global **LightGBM** model with L1 loss,
averaged over 3 seeds.

## Files
- `electricity_forecast.py`: the final pipeline (features, validation, submission)
- `src/`: experiments, baselines and the v1 model

## Run
Put `timeseries_train.csv` / `timeseries_validation.csv` (or the `.parquet` versions) from the competition into `data/`, then run:

```
pip install lightgbm pandas pyarrow numpy
python electricity_forecast.py          # train on all days and write submissions/submission.csv
python electricity_forecast.py --val    # 4-fold backtest (MAE) first
```

## Results
Local validation: each day t is predicted as if it were day 40, using only days up to t-2. Metric: MAE.

| Validation day | Baseline (median 4 weeks) | LightGBM v1 | LightGBM v2 (final) |
|---|---|---|---|
| 33 | 1.7279 | 1.5731 | 1.4637 |
| 36 | 1.8358 | 1.5307 | 1.4277 |
| 37 | 1.7960 | 1.5228 | 1.3862 |
| 38 | 1.6747 | 1.3455 | 1.2847 |
| **Mean MAE** | 1.7586 | 1.4930 | **1.3906** |
