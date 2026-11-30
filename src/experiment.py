"""Compare LightGBM variants on several J+2 validation folds.
usage: python experiment.py NAME  (configs below)"""
import sys, time, json, numpy as np, lightgbm as lgb
from common import load_cube
from features_v2 import FeatureBuilder

FOLDS = [33, 36, 37, 38]
PARAMS = dict(objective="l1", learning_rate=0.08, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, verbose=-1, num_threads=8, seed=0)
CONFIGS = {
    "v1":          dict(v2=False, first=29, resid=False),
    "v2":          dict(v2=True, first=29, resid=False),
    "v2_more":     dict(v2=True, first=16, resid=False),
    "v2_more_res": dict(v2=True, first=16, resid=True),
}
name = sys.argv[1]; cfg = CONFIGS[name]
n_trees = int(sys.argv[2]) if len(sys.argv) > 2 else 600
keys, X = load_cube()
fb = FeatureBuilder(keys, X, use_v2=cfg["v2"])
print("holidays", fb.hol, flush=True)
res = {}
for t in FOLDS:
    t0 = time.time()
    Xtr, ytr = fb.dataset(range(cfg["first"], t - 1))
    Xva, yva = fb.dataset([t])
    base_tr = Xtr["sw_med3"].fillna(Xtr["med7"]).values if cfg["resid"] else 0
    base_va = Xva["sw_med3"].fillna(Xva["med7"]).values if cfg["resid"] else 0
    m = lgb.train(PARAMS, lgb.Dataset(Xtr, ytr - base_tr), n_trees,
                  valid_sets=[lgb.Dataset(Xva, yva - base_va)], callbacks=[lgb.record_evaluation(ev := {})])
    curve = np.array(ev["valid_0"]["l1"])
    p = np.clip(m.predict(Xva) + base_va, 0, None)
    res[t] = dict(mae=float(np.abs(p - yva).mean()), best_it=int(curve.argmin() + 1), best=float(curve.min()),
                  base=float(np.abs(Xva["sw_med4"].values - yva).mean()))
    print(f"{name} fold {t}: MAE {res[t]['mae']:.4f} (best {res[t]['best']:.4f} @ {res[t]['best_it']}) "
          f"baseline {res[t]['base']:.4f}  rows {len(Xtr)}  {time.time() - t0:.0f}s", flush=True)
print(f"{name} MEAN MAE {np.mean([r['mae'] for r in res.values()]):.4f}")
import os; os.makedirs("../results", exist_ok=True)
json.dump(res, open(f"../results/exp_{name}.json", "w"), indent=1)
if cfg["v2"]:
    import pandas as pd
    imp = pd.Series(m.feature_importance("gain"), Xtr.columns); imp = imp / imp.sum()
    print(imp.sort_values(ascending=False).head(20).round(4).to_string())
