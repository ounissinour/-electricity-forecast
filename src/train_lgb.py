import numpy as np, pandas as pd, lightgbm as lgb, sys
from common import load_cube
from features import build, etap_weekday_offset
keys, X = load_cube()
off = etap_weekday_offset(keys, X); print("Saturday offsets", off)

def make(ts):
    fs, ys = [], []
    for t in ts:
        f = build(X, keys, off, t); f["t"] = t; fs.append(f)
        ys.append(X[:, t - 1].ravel() if t <= 38 else None)
    return pd.concat(fs, ignore_index=True), (np.concatenate(ys) if ys[0] is not None else None)

params = dict(objective="l1", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=0)
res = {}
for val_t in [36, 37, 38]:
    tr_ts = list(range(29, val_t - 1))   # targets whose history ends before val history ends (avoid overlap leakage)
    Xtr, ytr = make(tr_ts); Xva, yva = make([val_t])
    cols = [c for c in Xtr.columns if c != "t"]
    m = lgb.train(params, lgb.Dataset(Xtr[cols], ytr), 1500, valid_sets=[lgb.Dataset(Xva[cols], yva)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    p = np.clip(m.predict(Xva[cols], num_iteration=m.best_iteration), 0, None)
    base = Xva["sw_med4"].values
    res[val_t] = (np.abs(p - yva).mean(), np.abs(base - yva).mean(), m.best_iteration)
    print(f"val day {val_t}: LGB MAE {res[val_t][0]:.4f} | baseline {res[val_t][1]:.4f} | iters {m.best_iteration}", flush=True)
imp = pd.Series(m.feature_importance("gain"), cols).sort_values(ascending=False); print(imp.head(15))
