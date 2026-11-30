"""Figures + baseline table for the final report (v2).
Re-trains one backtest model (target day 38, train targets 16..36) for the example and importance plots."""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import electricity_forecast as ef

OUT = "../report/fig"; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C = ["#2a78d6", "#eb6834", "#9b9a95", "#1baf7a"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.axisbelow": True})
keys, X = ef.load_cube(); F = ef.Features(keys, X)
FOLDS = ef.VAL_DAYS

# Fig 1: daily mean load, weekends shaded, detected holidays marked
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
for ax, e in zip(axs, ["ETAP-1", "ETAP-5"]):
    m = X[(keys.etap == e).values].mean((0, 2)); d = np.arange(1, 39); s = F.offsets[e]
    for dd in d[ef.weekday(d, s) < 2]: ax.axvspan(dd - .5, dd + .5, color="#eceae4", lw=0)
    ax.plot(d, m, color=C[0], lw=2, marker="o", ms=3)
    h = sorted(F.holidays[e]); ax.plot(h, m[np.array(h) - 1], "o", color=C[1], ms=6, label="detected holiday")
    ax.set_title(f"{e} (shaded = weekend)", color=INK, fontsize=9, loc="left"); ax.set_xlabel("day number")
axs[0].set_ylabel("mean normalised load"); axs[1].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/weekly.png", dpi=200); plt.close(fig)

# Baselines on every fold
base = {}
for t in FOLDS:
    f = F.build(t); y = X[:, t - 1].ravel()
    base[t] = {"Value of day t-2 (most recent day)": ef.mae(f.lag2, y),
               "Same weekday one week before (t-7)": ef.mae(f.sw1, y),
               "Median of last 7 days": ef.mae(f.med7, y),
               "Median of same weekday, last 4 weeks": ef.mae(f.sw_med4, y),
               "Same, holidays removed": ef.mae(f.swc_med, y),
               "Median of last 5 clean days of the same type": ef.mae(f.type_med5, y)}
json.dump(base, open("../report/baselines.json", "w"), indent=1)
print(pd.DataFrame(base).round(4))

# Fig 2: MAE per fold (LightGBM numbers from the experiment logs)
exp = {k: json.load(open(f"../report/exp_{k}.json")) for k in ["v1", "v2_more"]}
res = {"Last day (t-2)": [base[t]["Value of day t-2 (most recent day)"] for t in FOLDS],
       "Median same weekday, 4 wk": [base[t]["Median of same weekday, last 4 weeks"] for t in FOLDS],
       "LightGBM v1": [exp["v1"][str(t)]["mae"] for t in FOLDS],
       "LightGBM v2 (final)": [exp["v2_more"][str(t)]["mae"] for t in FOLDS]}
fig, ax = plt.subplots(figsize=(7.2, 2.7)); w = .2; x = np.arange(len(FOLDS))
for i, (k, v) in enumerate(res.items()):
    b = ax.bar(x + (i - 1.5) * w, v, w - .02, color=C[i], label=k)
    ax.bar_label(b, fmt="%.2f", fontsize=6.5, color=INK2, padding=2)
ax.set_xticks(x, [f"target day {t}" for t in FOLDS]); ax.set_ylabel("MAE (lower is better)")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.18), fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/mae.png", dpi=200); plt.close(fig)

# Fig 3 + 4: backtest model on day 38
Xtr, ytr = F.dataset(range(ef.FIRST_TARGET, 37))
m = lgb.train({**ef.PARAMS, "seed": 0}, lgb.Dataset(Xtr, ytr), ef.N_TREES)
va = F.build(38); p = np.clip(m.predict(va), 0, None).reshape(-1, 96)
y = X[:, 37]; b4 = va.sw_med4.values.reshape(-1, 96)
err = np.abs(p - y).mean(1); i = int(np.argsort(err)[len(err) // 2])     # a typical (median-error) series
fig, ax = plt.subplots(figsize=(7.2, 2.6)); h = np.arange(96) / 4
ax.plot(h, y[i], color=INK, lw=2, label="actual")
ax.plot(h, b4[i], color=C[1], lw=2, label=f"baseline (MAE {np.abs(b4[i] - y[i]).mean():.2f})")
ax.plot(h, p[i], color=C[0], lw=2, label=f"LightGBM v2 (MAE {err[i]:.2f})")
ax.set_xlabel("hour of day"); ax.set_ylabel("normalised load"); ax.set_xlim(0, 24)
ax.set_title(f"Backtest example: {keys.name[i]}, {keys.etap[i]}, day 38 (median-error series)",
             fontsize=9, loc="left", color=INK)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/example.png", dpi=200); plt.close(fig)
imp = pd.Series(m.feature_importance("gain"), Xtr.columns); imp = imp / imp.sum() * 100
json.dump(imp.sort_values(ascending=False).round(2).to_dict(), open("../report/importance.json", "w"), indent=1)
top = imp.sort_values().tail(14)
fig, ax = plt.subplots(figsize=(7.2, 3.1)); ax.barh(top.index, top.values, color=C[0], height=.7)
ax.set_xlabel("share of total gain (%)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/importance.png", dpi=200); plt.close(fig)
print("backtest day38 MAE:", ef.mae(p, y), "example series", keys.name[i], keys.etap[i])
