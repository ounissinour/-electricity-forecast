"""
=====================================================================
 Electricity Consumption Forecasting  -  BME Large Homework (2026)
 Author : Nour Ounissi  (Neptun: RSPN69)
 Kaggle : bme-vik-tmit-villamos-energia-fogyasztas-elorejelzese-2026-osz
 Team   : BME_EN_RSPN69_Nour
=====================================================================

TASK
    For every (consumer, etap) series we know days 1..38 (96 quarter-hour
    values per day). Day 39 is missing. We must predict all 96 values of
    day 40  ->  a TWO-DAY-AHEAD forecast. Metric: Mean Absolute Error (MAE).

PIPELINE (one section each below)
    1. Load the data into a 3-D array  X[series, day, quarter]
    2. Find the weekday of each etap (weekends = the two lowest days)
    3. Build features for a target day t using only days <= t-2
    4. Baselines      (simple rules, as a reference)
    5. Validation     (pretend day 36/37/38 is "day 40", measure MAE)
    6. Final model    (train on targets 29..38, predict day 40, write CSV)

HOW TO RUN
    python electricity_forecast.py            # validation + submission
    python electricity_forecast.py --no-val   # only the submission

    Needs: pandas, numpy, lightgbm, pyarrow
    Data:  data/timeseries_train.csv and data/timeseries_validation.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "submissions")

N_DAYS, N_Q = 38, 96          # days in the training window, quarters per day
GAP = 2                       # target day t is predicted from days <= t-2


# ---------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------
def read_table(name):
    """Read a CSV once and cache it as Parquet (much faster next time)."""
    pq = os.path.join(DATA, name + ".parquet")
    if not os.path.exists(pq):
        dtypes = {"rowID": "int64", "name": "category", "etap": "category", "daynum": "int16",
                  "quarternum": "int16", "load": "float32"}
        pd.read_csv(os.path.join(DATA, name + ".csv"), dtype=dtypes).to_parquet(pq)
    return pd.read_parquet(pq)


def load_cube():
    """
    Returns
        keys : DataFrame with one row per series (columns etap, name)
        X    : float32 array of shape (n_series, 38, 96);  X[i, d-1, q] = load of day d, quarter q
    Every series has all 38*96 values, so a simple reshape works.
    """
    tr = read_table("timeseries_train").sort_values(["etap", "name", "daynum", "quarternum"])
    keys = tr[["etap", "name"]].drop_duplicates().reset_index(drop=True)
    X = tr["load"].to_numpy(np.float32).reshape(len(keys), N_DAYS, N_Q)
    return keys, X


# ---------------------------------------------------------------------
# 2. WEEKDAY OF EACH ETAP
# ---------------------------------------------------------------------
def etap_weekday_offset(keys, X):
    """
    Etaps start on different weekdays. Businesses use less power at the
    weekend, so for each etap we try all 7 shifts s and keep the one where
    the days with (day - s) % 7 in {0, 1} (= Saturday, Sunday) have the
    lowest average load.  Weekday of any day d is then (d - s) % 7
    with 0 = Sat, 1 = Sun, 2 = Mon, ... 6 = Fri.
    """
    offsets = {}
    for e in keys["etap"].unique():
        daily_mean = X[(keys["etap"] == e).values].mean(axis=(0, 2))   # one value per day
        days = np.arange(1, len(daily_mean) + 1)
        offsets[e] = min(range(7), key=lambda s: daily_mean[np.isin((days - s) % 7, [0, 1])].mean())
    return offsets


# ---------------------------------------------------------------------
# 3. FEATURES FOR TARGET DAY t   (uses only days <= t - 2)
# ---------------------------------------------------------------------
def smooth(A):
    """Average every quarter with its two neighbours (reduces noise)."""
    P = np.pad(A, ((0, 0), (1, 1)), mode="edge")
    return (P[:, :-2] + P[:, 1:-1] + P[:, 2:]) / 3


def build_features(X, keys, offsets, t):
    """
    One row per (series, quarter) for target day t.
    Output has n_series * 96 rows, in the same order as X[:, t-1, :].ravel().
    """
    n = X.shape[0]
    day = lambda d: X[:, d - 1]                       # (n, 96) values of day d
    S = np.stack([day(t - 7 * k) for k in range(1, 5)])   # same weekday 1..4 weeks ago, (4, n, 96)
    H = X[:, : t - GAP]                               # visible history, days 1..t-2

    # -- quarter-level features (one value per series and quarter)
    per_quarter = {
        "sw1": S[0], "sw2": S[1], "sw3": S[2], "sw4": S[3],           # same weekday lags
        "sw_med3": np.median(S[:3], 0), "sw_med4": np.median(S, 0),   # robust "typical" value
        "sw_mean4": S.mean(0), "sw_min4": S.min(0), "sw_max4": S.max(0), "sw_std4": S.std(0),
        "sw1_sm": smooth(S[0]), "sw_med4_sm": smooth(np.median(S, 0)),
        "lag2": day(t - 2), "lag3": day(t - 3), "lag2_sm": smooth(day(t - 2)),  # most recent days
        "med7": np.median(H[:, -7:], 1), "med14": np.median(H[:, -14:], 1),
    }

    # -- day-level features (one value per series, copied to all 96 quarters)
    dm = H.mean(2)                                    # daily mean load, (n, t-2)
    per_series = {
        "dmean_lag2": dm[:, -1], "dmean_lag3": dm[:, -2],
        "dmean_sw1": S[0].mean(1), "dmean_sw_med": np.median(S.mean(2), 0),
        "dmean_14": dm[:, -14:].mean(1), "dstd_14": dm[:, -14:].std(1),
        "zero_frac": (H == 0).mean((1, 2)),
        "hist_mean": H.mean((1, 2)), "hist_std": H.std((1, 2)),
        "trend": dm[:, -7:].mean(1) - dm[:, -14:-7].mean(1),          # last week vs the week before
    }

    out = {k: v.ravel() for k, v in per_quarter.items()}
    for k, v in per_series.items():
        out[k] = np.repeat(v, N_Q)
    out["q"] = np.tile(np.arange(N_Q), n)                                       # quarter of day
    out["wd"] = np.repeat([(t - offsets[e]) % 7 for e in keys["etap"]], N_Q)    # weekday of target
    return pd.DataFrame(out)


def make_dataset(X, keys, offsets, target_days):
    """Stack features + targets for several target days."""
    frames = []
    for t in target_days:
        f = build_features(X, keys, offsets, t)
        f["y"] = X[:, t - 1].ravel()
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    return df.drop(columns="y"), df["y"].to_numpy()


# LightGBM settings. objective="l1" = minimise absolute error = the competition metric.
PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1)
N_TREES = 900


def mae(a, b):
    return float(np.abs(a - b).mean())


# ---------------------------------------------------------------------
# 4 + 5. BASELINES AND VALIDATION
# ---------------------------------------------------------------------
def validate(X, keys, offsets):
    """
    Backtest: treat day t in {36, 37, 38} as the unknown day.
    The model trains on target days 29..t-2 and only sees days <= t-2 for t.
    """
    print("\nValidation (MAE, lower is better)")
    print(f"{'target day':>10} | {'last day':>8} | {'median 4 wk':>11} | {'LightGBM':>8}")
    for t in [36, 37, 38]:
        y = X[:, t - 1].ravel()
        Xtr, ytr = make_dataset(X, keys, offsets, range(29, t - 1))
        Xva = build_features(X, keys, offsets, t)
        model = lgb.train({**PARAMS, "seed": 0}, lgb.Dataset(Xtr, ytr), N_TREES)
        pred = np.clip(model.predict(Xva), 0, None)
        print(f"{t:>10} | {mae(Xva['lag2'], y):8.4f} | {mae(Xva['sw_med4'], y):11.4f} | {mae(pred, y):8.4f}")


# ---------------------------------------------------------------------
# 6. FINAL MODEL AND SUBMISSION
# ---------------------------------------------------------------------
def make_submission(X, keys, offsets, n_seeds=3):
    Xtr, ytr = make_dataset(X, keys, offsets, range(29, N_DAYS + 1))   # all targets 29..38
    X40 = build_features(X, keys, offsets, 40)

    preds = []
    for seed in range(n_seeds):                                          # average a few seeds
        model = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(Xtr, ytr), N_TREES)
        preds.append(model.predict(X40))
        print(f"  model {seed + 1}/{n_seeds} trained")
    p = np.clip(np.mean(preds, 0), 0, None)                              # load cannot be negative

    # attach predictions to (etap, name, quarter) and match the rowIDs of the validation file
    out = keys.loc[keys.index.repeat(N_Q), ["etap", "name"]].reset_index(drop=True)
    out["quarternum"] = np.tile(np.arange(N_Q), len(keys))
    out["prediction"] = p
    va = read_table("timeseries_validation")
    sub = (va.merge(out, on=["etap", "name", "quarternum"], how="left")[["rowID", "prediction"]]
             .sort_values("rowID"))
    assert len(sub) == len(va) and sub["prediction"].notna().all()

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "submission.csv")
    sub.to_csv(path, index=False)
    print(f"Saved {path}  ({len(sub)} rows)")


if __name__ == "__main__":
    keys, X = load_cube()
    print(f"{len(keys)} series, array shape {X.shape}")
    offsets = etap_weekday_offset(keys, X)
    print("Saturday offset per etap:", offsets)
    if "--no-val" not in sys.argv:
        validate(X, keys, offsets)
    print("\nTraining final model for day 40 ...")
    make_submission(X, keys, offsets)
