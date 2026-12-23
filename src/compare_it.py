"""Salary models for IT vacancies: structured features only vs structured + text.

Question: does the vacancy text improve the prediction beyond city, experience, role, level, format,
English and skills? Every model is fitted on train (Jul 2024 - Jan 2025); settings are picked on
val (Feb 2025); test (Mar - Apr 2025) is only scored. Differences: paired bootstrap 95% intervals.

Text: frozen multilingual-e5 embeddings (src/embed_it.py) or TF-IDF. The linear model gets them in full;
trees get 64 PCA components (e5) or 64 SVD components (TF-IDF), fitted on train.

Usage (from the repository root): PYTHONPATH=src python src/compare_it.py
"""
import json
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from metrics import report

warnings.filterwarnings("ignore", message="X does not have valid feature names")
CAT = ["role", "level", "format", "english", "city", "experience", "employment", "gross"]
df = pd.read_parquet("data/it_prepared.parquet").reset_index(drop=True)
NUM = ["month", "n_skills"] + [c for c in df if c.startswith("sk_")]
emb = np.load("data/it_emb_e5.npy")
assert len(emb) == len(df)
ix = {s: np.flatnonzero(df.split == s) for s in ("train", "val", "test")}
tr, y = ix["train"], df.y.to_numpy()

ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=5).fit(df.loc[tr, CAT])
S = sp.hstack([ohe.transform(df[CAT]), df[NUM].to_numpy(float) / df.loc[tr, NUM].max().clip(lower=1).to_numpy()]).tocsr()
tfidf = [TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True).fit(df.title[tr].str.lower()),
         TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000, sublinear_tf=True).fit(df.text[tr].str.lower())]
T = sp.hstack([tfidf[0].transform(df.title.str.lower()), tfidf[1].transform(df.text.str.lower())]).tocsr()
Sd = S.toarray()
e5_64 = PCA(64, random_state=0).fit(emb[tr]).transform(emb)
svd_64 = TruncatedSVD(64, random_state=0).fit(T[tr]).transform(T)

# e5 vectors are unit length with tiny per-dimension spread, so they are centred and rescaled for Ridge.
E = (emb - emb[tr].mean(0)) / emb[tr].std(0) / np.sqrt(emb.shape[1])
LINEAR = {"structured": S, "+ e5": sp.csr_matrix(np.hstack([Sd, E])), "+ TF-IDF": sp.hstack([S, T]).tocsr()}
DENSE = {"structured": Sd, "+ e5": np.hstack([Sd, e5_64]), "+ TF-IDF": np.hstack([Sd, svd_64])}

MODELS = {
    "Linear (Ridge)": (LINEAR, [dict(alpha=a) for a in (0.1, 0.3, 1, 3, 10)], lambda **k: Ridge(**k)),
    "Random Forest": (DENSE, [dict(max_features=f, min_samples_leaf=m) for f in (0.1, 0.3) for m in (1, 3)],
                      lambda **k: RandomForestRegressor(300, n_jobs=6, random_state=0, **k)),
    "CatBoost": (DENSE, [dict(depth=d) for d in (4, 6)],
                 lambda **k: CatBoostRegressor(iterations=1500, learning_rate=0.05, random_seed=0, verbose=0, thread_count=6, allow_writing_files=False, **k)),
    "LightGBM": (DENSE, [dict(num_leaves=n) for n in (7, 31)],
                 lambda **k: LGBMRegressor(n_estimators=400, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, random_state=0, n_jobs=6, verbose=-1, **k)),
    "XGBoost": (DENSE, [dict(max_depth=d) for d in (3, 5)],
                lambda **k: XGBRegressor(n_estimators=400, learning_rate=0.03, colsample_bytree=0.5, subsample=0.8, random_state=0, n_jobs=6, **k)),
}

pred = {("Median", "none"): np.full(len(ix["test"]), np.median(y[tr]))}
chosen = {}
for name, (views, grid, make) in MODELS.items():
    for view, X in views.items():
        fits = [(r2_score(y[ix["val"]], m.predict(X[ix["val"]])), str(g), m) for g in grid for m in [make(**g).fit(X[tr], y[tr])]]
        best = max(fits, key=lambda f: f[0])
        chosen[f"{name} | {view}"] = {"params": best[1], "val_r2": best[0]}
        pred[name, view] = best[2].predict(X[ix["test"]])

test = df.loc[ix["test"]].reset_index(drop=True)
boot = np.random.default_rng(42).integers(0, len(test), (2000, len(test)))
yt = test.y.to_numpy()
b = {k: np.array([r2_score(yt[i], v[i]) for i in boot]) for k, v in pred.items()}
out = {"n": {s: len(i) for s, i in ix.items()}, "chosen_on_val": chosen, "test": {}, "text_effect_r2": {}}
print(out["n"])
for (m, v), p in pred.items():
    r = report(test, p)
    r["rmse_kzt"] = float(np.sqrt(np.mean((np.exp(p) - test.salary) ** 2)))
    r["r2_log_95ci"] = np.percentile(b[m, v], [2.5, 97.5]).tolist()
    out["test"][f"{m} | {v}"] = r
    print(f"{m:15s} {v:11s} MAE {r['mae_kzt']:>8,.0f}  RMSE {r['rmse_kzt']:>8,.0f}  MAPE {r['mape']:.1%}  R² {r['r2_log']:.3f} "
          f"[{r['r2_log_95ci'][0]:.3f}, {r['r2_log_95ci'][1]:.3f}]  {chosen.get(f'{m} | {v}', {}).get('params', '')}")
print("\nR² gain from adding text (same model):")
for m in MODELS:
    for v in ("+ e5", "+ TF-IDF"):
        d = b[m, v] - b[m, "structured"]
        res = [float(r2_score(yt, pred[m, v]) - r2_score(yt, pred[m, "structured"])), *np.percentile(d, [2.5, 97.5]).tolist()]
        out["text_effect_r2"][f"{m} | {v}"] = res
        print(f"{m:15s} {v:9s} {res[0]:+.3f} [{res[1]:+.3f}, {res[2]:+.3f}]")

pd.DataFrame({"id": test.id, "y": yt, **{f"{m} | {v}": p for (m, v), p in pred.items()}}).to_parquet("results/test_preds.parquet", index=False)
json.dump(out, open("results/compare_it.json", "w"), indent=2, ensure_ascii=False)
