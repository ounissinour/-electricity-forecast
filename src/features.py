import numpy as np, pandas as pd

def etap_weekday_offset(keys, X):
    """For each etap find s so that days with (d-s)%7 in {0,1} (Sat,Sun) are lowest. Returns dict etap->s (day number of a Saturday mod 7)."""
    off = {}
    for e in keys.etap.unique():
        m = X[(keys.etap == e).values].mean((0, 2))  # per day
        days = np.arange(1, len(m) + 1)
        best = min(range(7), key=lambda s: m[np.isin((days - s) % 7, [0, 1])].mean())
        off[e] = best
    return off

def build(X, keys, off, t):
    """Feature rows for target day t (1-indexed) using only days <= t-2. Returns DataFrame (n_series*96 rows)."""
    n = X.shape[0]
    g = lambda d: X[:, d - 1]                     # (n,96) day d
    sw = [t - 7 * k for k in range(1, 5)]         # same weekday days
    S = np.stack([g(d) for d in sw], 0)           # (4,n,96)
    H = X[:, : t - 2]
    def sm(A):  # smooth across quarters (q-1,q,q+1)
        P = np.pad(A, ((0, 0), (1, 1)), mode="edge"); return (P[:, :-2] + P[:, 1:-1] + P[:, 2:]) / 3
    f = {
        "sw1": S[0], "sw2": S[1], "sw3": S[2], "sw4": S[3],
        "sw_med3": np.median(S[:3], 0), "sw_med4": np.median(S, 0), "sw_mean4": S.mean(0),
        "sw_min4": S.min(0), "sw_max4": S.max(0), "sw_std4": S.std(0),
        "sw1_sm": sm(S[0]), "sw_med4_sm": sm(np.median(S, 0)),
        "lag2": g(t - 2), "lag3": g(t - 3), "lag2_sm": sm(g(t - 2)),
        "med7": np.median(H[:, -7:], 1), "med14": np.median(H[:, -14:], 1),
    }
    # daily-level context, broadcast to quarters
    dm = H.mean(2)  # (n, t-2) daily means
    daily = {
        "dmean_lag2": dm[:, -1], "dmean_lag3": dm[:, -2],
        "dmean_sw1": S[0].mean(1), "dmean_sw_med": np.median(S.mean(2), 0),
        "dmean_14": dm[:, -14:].mean(1), "dstd_14": dm[:, -14:].std(1),
        "zero_frac": (H == 0).mean((1, 2)), "hist_mean": H.mean((1, 2)), "hist_std": H.std((1, 2)),
        "trend": dm[:, -7:].mean(1) - dm[:, -14:-7].mean(1),
    }
    wd = np.array([(t - off[e]) % 7 for e in keys.etap])  # 0=Sat,1=Sun,2=Mon...
    out = {k: v.ravel() for k, v in f.items()}
    for k, v in daily.items(): out[k] = np.repeat(v, 96)
    out["q"] = np.tile(np.arange(96), n)
    out["wd"] = np.repeat(wd, 96)
    return pd.DataFrame(out)

