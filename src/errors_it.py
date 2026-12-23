"""Why is the forecast off? Splits the test error of the demo model (XGBoost, structured features) by cause.

1. How the salary was stated: only "from", only "to", or both. The target is the midpoint, so one-sided offers shift it.
2. Noise floor: how much salaries differ between vacancies with the same role, level, experience, city and format.
3. Learning curve: would more vacancies help?

Usage (from the repository root): PYTHONPATH=src python src/errors_it.py data/raw/hh_kz_2024_2025.parquet
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

from it_model import encoder, structured

df = pd.read_parquet("data/it_prepared.parquet").reset_index(drop=True)
raw = pd.read_parquet(sys.argv[1], columns=["id", "salary_from", "salary_to", "period"], filters=[("id", "in", df.id.tolist())]).drop_duplicates("id").set_index("id").loc[df.id]
f, t = raw.salary_from.to_numpy(), raw.salary_to.to_numpy()
df["stated"] = np.select([np.isnan(t), np.isnan(f), f == t], ["only from", "only to", "exact"], "range")
tr, te = np.flatnonzero(df.split == "train"), np.flatnonzero(df.split == "test")
y = df.y.to_numpy()
X, _ = structured(df, encoder(df.loc[tr]))
fit = lambda i, seed=0: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=5, colsample_bytree=0.5, subsample=0.8, random_state=seed, n_jobs=6).fit(X[i], y[i])
p = fit(tr).predict(X[te])
T = df.loc[te].assign(pred=np.exp(p), err=np.abs(np.exp(p) - df.salary[te]), ratio=np.exp(p - y[te]))
T["ape"] = T.err / T.salary
agg = lambda c: T.groupby(c, observed=True).agg(n=("err", "size"), median_salary=("salary", "median"), mae=("err", "mean"), median_ae=("err", "median"), mape=("ape", "mean"), pred_to_true=("ratio", "median")).round(3)
T["salary_band"] = pd.cut(T.salary, [0, 2.5e5, 5e5, 1e6, 1e7], labels=["<250k", "250-500k", "500k-1M", ">1M"])
out = {}
for c in ["stated", "salary_band", "level", "role"]:
    a = agg(c); out[c] = a.reset_index().to_dict("records"); print("\n", a[a.n >= 10].to_string())
print("\nmedian abs error", round(T.err.median()), "| within 20%:", round((T.ape < .2).mean(), 3), "| within 30%:", round((T.ape < .3).mean(), 3))
r = df[df.stated == "range"].index
print("employers' own ranges: median to/from", round(float(np.median(t[r] / f[r])), 2), "| share", round(len(r) / len(df), 3))
top = T.err.sort_values(ascending=False)
print("share of total error from the worst 10%:", round(top.head(len(T) // 10).sum() / top.sum(), 3))

keys = ["role", "level", "experience", "city", "format", "employment"]
g = df.groupby(keys).y
m = g.transform("size") >= 5
loo = (g.transform("sum") - df.y) / (g.transform("size") - 1)   # mean of the other vacancies in the group
print(f"\nsame {keys}: {m.sum()} vacancies in groups of 5+, typical spread (std of log) {np.sqrt(((df.y - g.transform('mean'))[m] ** 2).sum() / (m.sum() - g.ngroup()[m].nunique())):.3f}; model RMSE log on test {np.sqrt(np.mean((p - y[te]) ** 2)):.3f}")
dup = df.assign(t=df.title.str.lower().str.strip()).groupby(["t", "city", "experience"]).y
d = dup.transform("size") >= 5
print(f"same title, city and experience: n={d.sum()}, std {np.sqrt(((df.y - dup.transform('mean'))[d] ** 2).sum() / (d.sum() - dup.ngroup()[d].nunique())):.3f}")

curve = {}
for n in (400, 800, 1500, 2200, len(tr)):
    s = [r2_score(y[te], fit(np.random.default_rng(k).choice(tr, n, replace=False), k).predict(X[te])) for k in range(5)]
    curve[n] = [float(np.mean(s)), float(np.std(s))]
print("learning curve R²:", {k: [round(x, 3) for x in v] for k, v in curve.items()})
out["learning_curve_r2"] = curve
json.dump(out, open("results/errors_it.json", "w"), indent=2, ensure_ascii=False, default=float)
