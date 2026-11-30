# Electricity consumption forecast (BME Data Science Competition)

Forecasts the 96 quarter-hour loads of day 40 for every (etap, consumer) series,
using days 1-38. The metric is MAE. The model is one global **LightGBM** model with L1 loss,
averaged over 3 seeds.

## Files
- `electricity_forecast.py`: the final pipeline (features, validation, submission)
- `colab_run.ipynb`: runs the pipeline on Google Colab
- `src/`: experiments, baselines, the v1 model, and the scripts that make the report figures (output goes to `report/`, which is not in the repo)

## Run
Put `timeseries_train.csv` / `timeseries_validation.csv` (or the `.parquet` versions) from the competition into `data/`, then run:

```
pip install lightgbm pandas pyarrow numpy
python electricity_forecast.py          # train on all days and write submissions/submission.csv
python electricity_forecast.py --val    # 4-fold backtest (MAE) first
```
