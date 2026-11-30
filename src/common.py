import numpy as np, pandas as pd
import os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
def load_cube():
    tr = pd.read_parquet(f"{D}/timeseries_train.parquet").sort_values(["etap","name","daynum","quarternum"])
    keys = tr[["etap","name"]].drop_duplicates().reset_index(drop=True)
    X = tr.load.to_numpy(np.float32).reshape(len(keys), 38, 96)
    return keys, X
