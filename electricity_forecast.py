"""
PIPELINE (one section each below)
    1. Load the data into a 3-D array  X[series, day, quarter]
    2. Calendar from the data: weekday of each etap + holiday detection
    3. Cross-etap profile of every consumer (from its other etaps)
    4. Features for a target day t, using only days <= t-2
    5. Validation     (pretend day 33/36/37/38 is "day 40", measure MAE)
    6. Final model    (global LightGBM, L1 loss, 3 seeds, write CSV)

HOW TO RUN
    python electricity_forecast.py            # only the submission (~25 min)
    python electricity_forecast.py --val      # validation first (~30 min more)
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
FIRST_TARGET = 16             # earliest training target day (needs 14 days of history)
VAL_DAYS = [33, 36, 37, 38]   # validation folds (33 has the same weekday as day 40)

# LightGBM settings. objective="l1" = minimise absolute error = the competition metric.
PARAMS = dict(objective="l1", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1)
N_TREES = 700
N_SEEDS = 3


# 1. load data into a 3-D array X[series, day, quarter] (38*96 values per series)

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
        X    : float32 array (n_series, 38, 96);  X[i, d-1, q] = load of day d, quarter q
    Every series has all 38*96 values, so a simple reshape works.
    """
    tr = read_table("timeseries_train").sort_values(["etap", "name", "daynum", "quarternum"])
    keys = tr[["etap", "name"]].drop_duplicates().reset_index(drop=True)
    keys["etap"], keys["name"] = keys["etap"].astype(str), keys["name"].astype(str)
    X = tr["load"].to_numpy(np.float32).reshape(len(keys), N_DAYS, N_Q)
    return keys, X



# 2. calendar from the data (no external calendar is used)

def weekday(d, s):
    """Weekday of day number d in an etap with Saturday offset s: 0=Sat, 1=Sun, 2=Mon ... 6=Fri."""
    return (np.asarray(d) - s) % 7


def etap_weekday_offset(keys, X):
    """
    Etaps start on different weekdays. Businesses use less power at the weekend,
    so for each etap we try all 7 shifts s and keep the one where the days with
    weekday(d, s) in {0, 1} (= Sat, Sun) have the lowest average load.
    """
    offsets = {}
    for e in keys["etap"].unique():
        daily_mean = X[(keys["etap"] == e).values].mean(axis=(0, 2))
        days = np.arange(1, len(daily_mean) + 1)
        offsets[e] = min(range(7), key=lambda s: daily_mean[weekday(days, s) < 2].mean())
    return offsets


def detect_holidays(keys, X, offsets, ratio=0.85):
    """
    A working day whose etap-wide mean load is below 85% of the typical (median)
    working-day level is treated as a holiday (detected as an anomaly in the data).
    """
    holidays = {}
    for e, s in offsets.items():
        daily_mean = X[(keys["etap"] == e).values].mean(axis=(0, 2))
        days = np.arange(1, len(daily_mean) + 1)
        work = weekday(days, s) >= 2
        holidays[e] = set(days[work & (daily_mean < ratio * np.median(daily_mean[work]))].tolist())
    return holidays


# 3. CROSS-ETAP PROFILE

def cross_etap_profiles(keys, X, offsets, holidays):
    """
    Most consumers appear in several etaps. For each series we compute its typical
    curve per weekday (median over clean days -> shape (7, 96)), and then, for every
    series, the average of these curves over the OTHER etaps of the same consumer.
    Returns profile (n, 7, 96), level (n,), number of other etaps (n,).  NaN if none.
    """
    n = len(keys)
    P = np.full((n, 7, N_Q), np.nan, np.float32)
    days = np.arange(1, N_DAYS + 1)
    for e, s in offsets.items():
        idx = np.where((keys["etap"] == e).values)[0]
        clean = ~np.isin(days, list(holidays[e]))
        for w in range(7):
            P[idx, w] = np.median(X[idx][:, (weekday(days, s) == w) & clean], axis=1)
    level = P.mean(axis=(1, 2))
    prof = np.full_like(P, np.nan)
    prof_level = np.full(n, np.nan, np.float32)
    n_other = np.zeros(n, np.float32)
    for g in keys.groupby("name").indices.values():
        if len(g) < 2:
            continue
        sum_p, sum_l = P[g].sum(0), level[g].sum()
        for i in g:                                   # leave-own-etap-out average
            prof[i] = (sum_p - P[i]) / (len(g) - 1)
            prof_level[i] = (sum_l - level[i]) / (len(g) - 1)
            n_other[i] = len(g) - 1
    return prof, prof_level, n_other


# 4. features for target day t (uses only days <= t - 2)

def smooth(A):
    """Average every quarter with its two neighbours (reduces noise)."""
    P = np.pad(A, ((0, 0), (1, 1)), mode="edge")
    return (P[:, :-2] + P[:, 1:-1] + P[:, 2:]) / 3


class Features:
    def __init__(self, keys, X):
        self.keys, self.X = keys, X
        self.offsets = etap_weekday_offset(keys, X)
        self.holidays = detect_holidays(keys, X, self.offsets)
        self.xprof, self.xlevel, self.n_other = cross_etap_profiles(keys, X, self.offsets, self.holidays)
        self.etap_rows = {e: np.where((keys["etap"] == e).values)[0] for e in self.offsets}

    def build(self, t):
        """One row per (series, quarter) for target day t, in the order of X[:, t-1, :].ravel()."""
        X = self.X
        n = X.shape[0]
        nan_day = np.full((n, N_Q), np.nan, np.float32)
        day = lambda d: X[:, d - 1] if d >= 1 else nan_day       # (n, 96) values of day d
        S = np.stack([day(t - 7 * k) for k in range(1, 5)])      # same weekday 1..4 weeks ago
        H = X[:, : t - GAP]                                       # visible history, days 1..t-2
        dm = H.mean(axis=2)                                       # daily mean load (n, t-2)

        with np.errstate(all="ignore"):                           # early targets have NaN lags
            q = {   # quarter-level features
                "sw1": S[0], "sw2": S[1], "sw3": S[2], "sw4": S[3],
                "sw_med3": np.nanmedian(S[:3], 0), "sw_med4": np.nanmedian(S, 0),
                "sw_mean4": np.nanmean(S, 0), "sw_min4": np.nanmin(S, 0), "sw_max4": np.nanmax(S, 0),
                "sw_std4": np.nanstd(S, 0), "sw1_sm": smooth(S[0]), "sw_med4_sm": smooth(np.nanmedian(S, 0)),
                "lag2": day(t - 2), "lag3": day(t - 3), "lag2_sm": smooth(day(t - 2)),
                "med7": np.median(H[:, -7:], 1), "med14": np.median(H[:, -14:], 1),
            }
            d = {   # series-level features (copied to the 96 quarters)
                "dmean_lag2": dm[:, -1], "dmean_lag3": dm[:, -2],
                "dmean_sw1": S[0].mean(1), "dmean_sw_med": np.nanmedian(S.mean(2), 0),
                "dmean_14": dm[:, -14:].mean(1), "dstd_14": dm[:, -14:].std(1),
                "zero_frac": (H == 0).mean((1, 2)), "hist_mean": H.mean((1, 2)), "hist_std": H.std((1, 2)),
                "trend": dm[:, -7:].mean(1) - dm[:, -14:-7].mean(1),
                "xetap_lvl": self.xlevel, "n_other_etaps": self.n_other,
                "xetap_ratio": dm.mean(1) / self.xlevel,
            }

        for k in ["swc_med", "swc_mean", "type_last", "type_med5", "type_med10", "xetap_prof"]:
            q[k] = nan_day.copy()
        for k in ["hol_in_sw", "type_dmean3", "lag2_is_hol", "is_work", "wd"]:
            d[k] = np.full(n, np.nan, np.float32)

        for e, s in self.offsets.items():                         # calendar-dependent features
            rows, hol = self.etap_rows[e], self.holidays[e]
            Xe = X[rows]
            w = int(weekday(t, s))
            # same weekday with holidays removed (look back up to 5 weeks, keep the 4 newest clean days)
            sw = [t - 7 * k for k in range(1, 6) if t - 7 * k >= 1 and (t - 7 * k) not in hol][:4]
            if sw:
                A = Xe[:, np.array(sw) - 1]
                q["swc_med"][rows], q["swc_mean"][rows] = np.median(A, 1), A.mean(1)
            # the most recent clean days of the same TYPE: any working day for a working-day
            # target, the same weekend day for a weekend target
            hist = np.arange(1, t - GAP + 1)
            same = (weekday(hist, s) >= 2) if w >= 2 else (weekday(hist, s) == w)
            cand = hist[same & ~np.isin(hist, list(hol))]
            if len(cand):
                q["type_last"][rows] = Xe[:, cand[-1] - 1]
                q["type_med5"][rows] = np.median(Xe[:, cand[-5:] - 1], 1)
                q["type_med10"][rows] = np.median(Xe[:, cand[-10:] - 1], 1)
                d["type_dmean3"][rows] = Xe[:, cand[-3:] - 1].mean((1, 2))
            q["xetap_prof"][rows] = self.xprof[rows, w]
            d["hol_in_sw"][rows] = sum((t - 7 * k) in hol for k in range(1, 5))
            d["lag2_is_hol"][rows] = float((t - 2) in hol)
            d["is_work"][rows] = float(w >= 2)
            d["wd"][rows] = w
        q["type_med5_sm"] = smooth(q["type_med5"])

        out = {k: np.asarray(v, np.float32).ravel() for k, v in q.items()}
        for k, v in d.items():
            out[k] = np.repeat(np.asarray(v, np.float32), N_Q)
        out["q"] = np.tile(np.arange(N_Q, dtype=np.float32), n)   # quarter of day
        return pd.DataFrame(out)

    def dataset(self, target_days):
        """Stack features + targets for several target days."""
        frames = [self.build(t) for t in target_days]
        y = np.concatenate([self.X[:, t - 1].ravel() for t in target_days])
        return pd.concat(frames, ignore_index=True), y


def mae(a, b):
    return float(np.abs(a - b).mean())



# validation: pretend day t in VAL_DAYS is the unknown day 40, train on days <= t-2

def validate(F):
    """
    Backtest: treat day t in VAL_DAYS as the unknown day. The model trains on target
    days FIRST_TARGET..t-2 (never on t itself) and only sees days <= t-2 for t.
    """
    print("\nValidation (MAE, lower is better)")
    print(f"{'target day':>10} | {'last day':>8} | {'median 4 wk':>11} | {'LightGBM':>8}")
    scores = []
    for t in VAL_DAYS:
        Xtr, ytr = F.dataset(range(FIRST_TARGET, t - 1))
        Xva, yva = F.dataset([t])
        model = lgb.train({**PARAMS, "seed": 0}, lgb.Dataset(Xtr, ytr), N_TREES)
        pred = np.clip(model.predict(Xva), 0, None)
        scores.append(mae(pred, yva))
        print(f"{t:>10} | {mae(Xva['lag2'], yva):8.4f} | {mae(Xva['sw_med4'], yva):11.4f} | {scores[-1]:8.4f}")
    print(f"mean LightGBM MAE: {np.mean(scores):.4f}")


# final model: train on all targets FIRST_TARGET..N_DAYS, predict day 40

def make_submission(F, keys):
    Xtr, ytr = F.dataset(range(FIRST_TARGET, N_DAYS + 1))         # all targets 16..38
    X40 = F.build(40)
    train_set = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    preds = []
    for seed in range(N_SEEDS):                                   # average a few seeds
        model = lgb.train({**PARAMS, "seed": seed}, train_set, N_TREES)
        preds.append(model.predict(X40))
        print(f"  model {seed + 1}/{N_SEEDS} trained", flush=True)
    p = np.clip(np.mean(preds, 0), 0, None)                       # load cannot be negative

    # attach predictions to (etap, name, quarter) and match the rowIDs of the validation file
    out = keys.loc[keys.index.repeat(N_Q), ["etap", "name"]].reset_index(drop=True)
    out["quarternum"] = np.tile(np.arange(N_Q), len(keys))
    out["prediction"] = p
    va = read_table("timeseries_validation")
    va["etap"], va["name"] = va["etap"].astype(str), va["name"].astype(str)
    sub = (va.merge(out, on=["etap", "name", "quarternum"], how="left")[["rowID", "prediction"]]
           .sort_values("rowID"))
    assert len(sub) == len(va) and sub["prediction"].notna().all()

    os.makedirs(OUT, exist_ok=True)
    for f in ["submission.csv", "sub_lgb_v2.csv"]:
        sub.to_csv(os.path.join(OUT, f), index=False)
    print(f"Saved submissions/submission.csv ({len(sub)} rows)")


if __name__ == "__main__":
    keys, X = load_cube()
    print(f"{len(keys)} series, array shape {X.shape}")
    F = Features(keys, X)
    print("Saturday offset per etap:", F.offsets)
    print("Detected holidays:", F.holidays)
    if "--val" in sys.argv:
        validate(F)
    print("\nTraining final model for day 40 ...", flush=True)
    make_submission(F, keys)
