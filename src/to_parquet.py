import pandas as pd, sys
d = sys.argv[1]
dt = {"rowID":"int64","name":"category","etap":"category","daynum":"int16","quarternum":"int16","load":"float32"}
for f in ["timeseries_train","timeseries_validation"]:
    df = pd.read_csv(f"{d}/{f}.csv", dtype=dt)
    df.to_parquet(f"{d}/{f}.parquet")
    print(f, df.shape)
tr = pd.read_parquet(f"{d}/timeseries_train.parquet")
va = pd.read_parquet(f"{d}/timeseries_validation.parquet")
print(tr.describe().T)
print("customers", tr.name.nunique(), "etaps", tr.etap.nunique(), "cust-etap pairs", tr.groupby(["name","etap"],observed=True).ngroups)
print("val pairs", va.groupby(["name","etap"],observed=True).ngroups)
print("NaN load", tr.load.isna().sum(), "zeros", (tr.load==0).sum(), "neg", (tr.load<0).sum())
c = tr.groupby(["name","etap"],observed=True).size(); print("rows per pair", c.describe())
print("custs in n etaps", tr.groupby("name",observed=True).etap.nunique().value_counts())
print(tr.groupby("etap",observed=True).name.nunique())
