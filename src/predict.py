import numpy as np, pandas as pd, lightgbm as lgb, os
from common import load_cube, D
from features import build, etap_weekday_offset
keys, X = load_cube(); off = etap_weekday_offset(keys, X)
params = dict(objective="l1", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=0)
fs = []
for t in range(29, 39):
    f = build(X, keys, off, t); f["y"] = X[:, t - 1].ravel(); fs.append(f)
tr = pd.concat(fs, ignore_index=True); cols = [c for c in tr.columns if c != "y"]
preds = []
for seed in range(3):
    m = lgb.train({**params, "seed": seed}, lgb.Dataset(tr[cols], tr["y"]), 900)
    preds.append(m.predict(build(X, keys, off, 40)[cols]))
p = np.clip(np.mean(preds, 0), 0, None)
out = keys.loc[keys.index.repeat(96), ["etap", "name"]].reset_index(drop=True)
out["quarternum"] = np.tile(np.arange(96), len(keys)); out["prediction"] = p
va = pd.read_parquet(f"{D}/timeseries_validation.parquet")
sub = va.merge(out, on=["etap", "name", "quarternum"], how="left")[["rowID", "prediction"]].sort_values("rowID")
assert len(sub) == len(va) and sub.prediction.notna().all()
os.makedirs(f"{D}/../submissions", exist_ok=True)
sub.to_csv(f"{D}/../submissions/sub_lgb_v1.csv", index=False)
print(sub.shape, sub.prediction.describe())
