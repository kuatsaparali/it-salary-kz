"""Check for compare_it.py: are the scores inflated by test texts that nearly repeat a training text?

Usage (from the repository root): PYTHONPATH=src python src/check_it.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import r2_score

df = pd.read_parquet("data/it_prepared.parquet", columns=["id", "text", "split", "salary", "y"])
p = pd.read_parquet("results/test_preds.parquet").set_index("id")
tr, te = df[df.split != "test"], df[df.split == "test"].reset_index(drop=True)
v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr.text.str.lower())
sim = (v.transform(te.text.str.lower()) @ v.transform(tr.text.str.lower()).T).toarray().max(1)

P = pd.DataFrame({"XGBoost structured": p["XGBoost | structured"], "Ridge + TF-IDF": p["Linear (Ridge) | + TF-IDF"], "XGBoost + e5": p["XGBoost | + e5"]})
P = P.loc[te.id].reset_index(drop=True)

rng, out = np.random.default_rng(42), {}
for name, m in {"all": sim >= 0, "max similarity to train < 0.8": sim < 0.8, "< 0.5": sim < 0.5}.items():
    y, s, Q = te.y[m].to_numpy(), te.salary[m].to_numpy(), P[m]
    print(f"\n{name}: n={m.sum()}")
    out[name] = {"n": int(m.sum())}
    for c in Q:
        q = Q[c].to_numpy()
        out[name][c] = {"mae": float(np.abs(np.exp(q) - s).mean()), "r2": float(r2_score(y, q))}
        print(f"  {c:33s} MAE {out[name][c]['mae']:>8,.0f}  R² {out[name][c]['r2']:.3f}")
    boot = rng.integers(0, len(y), (2000, len(y)))
    for a, b in [("Ridge + TF-IDF", "XGBoost structured"), ("XGBoost + e5", "XGBoost structured")]:
        d = [r2_score(y[i], Q[a].to_numpy()[i]) - r2_score(y[i], Q[b].to_numpy()[i]) for i in boot]
        out[name][f"{a} - {b}"] = np.percentile(d, [2.5, 97.5]).tolist()
        print(f"  {a} - {b}: [{out[name][f'{a} - {b}'][0]:+.3f}, {out[name][f'{a} - {b}'][1]:+.3f}]")
json.dump(out, open("results/check_it.json", "w"), indent=2, ensure_ascii=False)
