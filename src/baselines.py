import numpy as np
from common import load_cube
keys, X = load_cube()
def mae(a,b): return np.abs(a-b).mean()
# target day t (1-indexed); history = days 1..t-2
for t in [36,37,38]:
    y = X[:, t-1]; H = X[:, :t-2]; n = H.shape[1]
    sw = [t-7-1 - 7*k for k in range(5) if t-7-1-7*k >= 0]  # same weekday indices
    res = {
      "last day (t-2)": H[:,-1],
      "same weekday t-7": X[:, t-8],
      "median same wd 2w": np.median(X[:, sw[:2]],1),
      "median same wd 3w": np.median(X[:, sw[:3]],1),
      "median same wd 4w": np.median(X[:, sw[:4]],1),
      "mean same wd 3w": X[:, sw[:3]].mean(1),
      "median last 7d": np.median(H[:,-7:],1),
      "median last 14d": np.median(H[:,-14:],1),
    }
    print(f"--- target day {t}")
    for k,v in res.items(): print(f"  {k:22s} {mae(y,v):.4f}")
