"""Feature set v2: v1 features + holiday-aware weekly stats, recent same-day-type profile, cross-etap profile."""
import numpy as np, pandas as pd

N_Q = 96


def etap_weekday_offset(keys, X):
    off = {}
    for e in keys.etap.unique():
        m = X[(keys.etap == e).values].mean((0, 2))
        days = np.arange(1, len(m) + 1)
        off[e] = min(range(7), key=lambda s: m[np.isin((days - s) % 7, [0, 1])].mean())
    return off


def weekday(d, s):
    """0 = Sat, 1 = Sun, 2 = Mon ... 6 = Fri"""
    return (np.asarray(d) - s) % 7


def detect_holidays(keys, X, off, ratio=0.85):
    """A working day whose etap-wide mean load is < ratio * the median working-day level behaves like a holiday."""
    hol = {}
    for e, s in off.items():
        m = X[(keys.etap == e).values].mean((0, 2))
        days = np.arange(1, len(m) + 1)
        work = weekday(days, s) >= 2
        ref = np.median(m[work])
        hol[e] = set(days[work & (m < ratio * ref)].tolist())
    return hol


def cross_etap_profiles(keys, X, off, hol):
    """For every series: median profile per weekday (7, 96) over its clean days, then for each series
    the mean of these profiles over the *other* etaps of the same consumer (NaN if none)."""
    n = len(keys)
    P = np.full((n, 7, N_Q), np.nan, np.float32)
    days = np.arange(1, X.shape[1] + 1)
    for e, s in off.items():
        idx = np.where((keys.etap == e).values)[0]
        wd = weekday(days, s)
        clean = ~np.isin(days, list(hol[e]))
        for w in range(7):
            sel = (wd == w) & clean
            P[idx, w] = np.median(X[idx][:, sel], 1)
    lvl = np.nanmean(P, (1, 2))
    tot = pd.DataFrame({"name": keys.name.values})
    out = np.full_like(P, np.nan)
    out_lvl = np.full(n, np.nan, np.float32)
    nother = np.zeros(n, np.int16)
    for _, g in tot.groupby("name").groups.items():
        g = np.asarray(g)
        if len(g) < 2:
            continue
        S, L = P[g].sum(0), lvl[g].sum()
        for i in g:
            out[i] = (S - P[i]) / (len(g) - 1)
            out_lvl[i] = (L - lvl[i]) / (len(g) - 1)
            nother[i] = len(g) - 1
    return out, out_lvl, nother


def smooth(A):
    P = np.pad(A, ((0, 0), (1, 1)), mode="edge")
    return (P[:, :-2] + P[:, 1:-1] + P[:, 2:]) / 3


class FeatureBuilder:
    def __init__(self, keys, X, use_v2=True):
        self.keys, self.X, self.use_v2 = keys, X, use_v2
        self.off = etap_weekday_offset(keys, X)
        self.hol = detect_holidays(keys, X, self.off)
        self.xp, self.xlvl, self.nother = cross_etap_profiles(keys, X, self.off, self.hol)
        self.etap_idx = {e: np.where((keys.etap == e).values)[0] for e in self.off}

    def build(self, t):
        X, keys = self.X, self.keys
        n, nd = X.shape[0], X.shape[1]
        day = lambda d: X[:, d - 1] if d >= 1 else np.full((n, N_Q), np.nan, np.float32)
        S = np.stack([day(t - 7 * k) for k in range(1, 5)])
        H = X[:, : t - 2]
        with np.errstate(all="ignore"):
            f = {
                "sw1": S[0], "sw2": S[1], "sw3": S[2], "sw4": S[3],
                "sw_med3": np.nanmedian(S[:3], 0), "sw_med4": np.nanmedian(S, 0), "sw_mean4": np.nanmean(S, 0),
                "sw_min4": np.nanmin(S, 0), "sw_max4": np.nanmax(S, 0), "sw_std4": np.nanstd(S, 0),
                "sw1_sm": smooth(S[0]), "sw_med4_sm": smooth(np.nanmedian(S, 0)),
                "lag2": day(t - 2), "lag3": day(t - 3), "lag2_sm": smooth(day(t - 2)),
                "med7": np.median(H[:, -7:], 1), "med14": np.median(H[:, -14:], 1),
            }
            dm = H.mean(2)
            daily = {
                "dmean_lag2": dm[:, -1], "dmean_lag3": dm[:, -2],
                "dmean_sw1": S[0].mean(1), "dmean_sw_med": np.nanmedian(S.mean(2), 0),
                "dmean_14": dm[:, -14:].mean(1), "dstd_14": dm[:, -14:].std(1),
                "zero_frac": (H == 0).mean((1, 2)), "hist_mean": H.mean((1, 2)), "hist_std": H.std((1, 2)),
                "trend": dm[:, -7:].mean(1) - dm[:, -14:-7].mean(1),
            }
        wd = np.zeros(n, np.int8)
        if self.use_v2:
            Q = {k: np.full((n, N_Q), np.nan, np.float32) for k in
                 ["swc_med", "swc_mean", "type_med5", "type_med10", "type_last", "xetap_prof"]}
            D = {k: np.full(n, np.nan, np.float32) for k in
                 ["hol_in_sw", "type_dmean3", "lag2_is_hol", "is_work"]}
            for e, s in self.off.items():
                idx = self.etap_idx[e]
                w = int(weekday(t, s)); wd[idx] = w
                hol = self.hol[e]
                Xe = X[idx]
                # same weekday, holidays removed (up to 5 weeks back, keep the 4 most recent clean ones)
                sw = [t - 7 * k for k in range(1, 6) if t - 7 * k >= 1 and (t - 7 * k) not in hol][:4]
                if sw:
                    A = Xe[:, np.array(sw) - 1]
                    Q["swc_med"][idx] = np.median(A, 1); Q["swc_mean"][idx] = A.mean(1)
                D["hol_in_sw"][idx] = sum((t - 7 * k) in hol for k in range(1, 5))
                # most recent clean days of the same type (working day vs. this exact weekend day)
                hist = np.arange(1, t - 1)
                hw = weekday(hist, s)
                same = (hw >= 2) if w >= 2 else (hw == w)
                cand = hist[same & ~np.isin(hist, list(hol))]
                if len(cand):
                    Q["type_last"][idx] = Xe[:, cand[-1] - 1]
                    Q["type_med5"][idx] = np.median(Xe[:, cand[-5:] - 1], 1)
                    Q["type_med10"][idx] = np.median(Xe[:, cand[-10:] - 1], 1)
                    D["type_dmean3"][idx] = Xe[:, cand[-3:] - 1].mean((1, 2))
                D["lag2_is_hol"][idx] = float((t - 2) in hol)
                D["is_work"][idx] = float(w >= 2)
                Q["xetap_prof"][idx] = self.xp[idx, w]
            f.update(Q)
            f["type_med5_sm"] = smooth(Q["type_med5"])
            daily.update(D)
            daily["xetap_lvl"] = self.xlvl
            daily["n_other_etaps"] = self.nother.astype(np.float32)
            with np.errstate(all="ignore"):
                daily["xetap_ratio"] = dm.mean(1) / self.xlvl
        else:
            for e, s in self.off.items():
                wd[self.etap_idx[e]] = weekday(t, s)
        out = {k: np.asarray(v, np.float32).ravel() for k, v in f.items()}
        for k, v in daily.items():
            out[k] = np.repeat(np.asarray(v, np.float32), N_Q)
        out["q"] = np.tile(np.arange(N_Q), n).astype(np.float32)
        out["wd"] = np.repeat(wd, N_Q).astype(np.float32)
        return pd.DataFrame(out)

    def dataset(self, ts):
        fs, ys = [], []
        for t in ts:
            fs.append(self.build(t))
            if t <= self.X.shape[1]:
                ys.append(self.X[:, t - 1].ravel())
        return pd.concat(fs, ignore_index=True), (np.concatenate(ys) if ys else None)
