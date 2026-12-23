"""SHAP explanation of the IT salary model (XGBoost, structured features) and interval reliability by group.

SHAP values are exact TreeSHAP (xgboost pred_contribs) in log salary; one-hot columns are summed back to their
feature. exp(value) - 1 is the change in percent relative to the average forecast. This describes the model,
it is not proof that a skill causes a higher salary.
Skill effects: mean SHAP among vacancies with the skill minus mean among those without, 95% interval over
30 models refitted on bootstrap samples of train.

Usage (from the repository root): PYTHONPATH=src python src/shap_it.py
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from it_model import load

df, ix, S, _, group = load()
group = np.array(group[:S.shape[1]])
y, tr, te = df.y.to_numpy(), ix["train"], ix["test"]
P = dict(n_estimators=400, learning_rate=0.03, max_depth=5, colsample_bytree=0.5, subsample=0.8, random_state=0, n_jobs=6)
feats = list(dict.fromkeys(group))


def shap(model, X):
    c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame({f: c[:, :-1][:, group == f].sum(1) for f in feats}), float(c[0, -1])


m = xgb.XGBRegressor(**P).fit(S[tr], y[tr])
V, base = shap(m, S[te])
assert np.allclose(V.sum(axis=1) + base, m.predict(S[te]), atol=1e-3)   # SHAP adds up to the forecast

skills = [f for f in feats if f.startswith("sk_")]
G = V.drop(columns=skills).assign(skills=V[skills].sum(axis=1))
imp = G.abs().mean().sort_values(ascending=False)
print("mean |SHAP|, log salary:\n", imp.round(3).to_string())

test = df.loc[te].reset_index(drop=True)
eff = {c: (np.expm1(V[c].groupby(test[c]).mean()) * 100).round(1).to_dict() for c in ["level", "format", "english", "experience", "role"]}
for c, e in eff.items():
    n = test[c].value_counts()
    print(c, {k: (v, int(n[k])) for k, v in sorted(e.items(), key=lambda t: t[1])})

use = [s for s in skills if df.loc[tr, s].sum() >= 60 and test[s].sum() >= 15]
gap = lambda W: np.array([W[s][test[s] == 1].mean() - W[s][test[s] == 0].mean() for s in use])
rng = np.random.default_rng(42)
B = []
for _ in range(30):
    i = rng.choice(tr, len(tr))
    B.append(gap(shap(xgb.XGBRegressor(**P).fit(S[i], y[i]), S[te])[0]))
sk = pd.DataFrame({"skill": [s[3:] for s in use], "effect_pct": np.expm1(gap(V)) * 100, "lo": np.expm1(np.percentile(B, 2.5, 0)) * 100,
                   "hi": np.expm1(np.percentile(B, 97.5, 0)) * 100, "n_train": [int(df.loc[tr, s].sum()) for s in use], "n_test": [int(test[s].sum()) for s in use]}).sort_values("effect_pct")
print(sk.round(1).to_string(index=False))

iv = np.load("results/interval_test_preds.npz")["constant | structured | calibrated"]
ins = (y[te] >= iv[:, 0]) & (y[te] <= iv[:, 2])
cov = {c: {k: [float(ins[(test[c] == k)].mean()), int((test[c] == k).sum())] for k in test[c].value_counts().index if (test[c] == k).sum() >= 20} for c in ["level", "experience", "format"]}
third = pd.qcut(iv[:, 1], 3, labels=["low forecast", "mid", "high"])
cov["forecast third"] = {k: [float(ins[third == k].mean()), int((third == k).sum())] for k in third.categories}
print("coverage", json.dumps(cov, ensure_ascii=False, indent=0))

r = np.exp(y[te] - iv[:, 1])
typical = np.flatnonzero((test.level == "middle") & (test.city == "Астана") & (np.abs(np.log(r)) > np.median(np.abs(np.log(r))) * .8) & (np.abs(np.log(r)) < np.median(np.abs(np.log(r))) * 1.2))
print("examples with a typical error:", [(int(i), test.title[i], round(test.salary[i]), np.exp(iv[i]).round(-3).tolist()) for i in typical[:8]])
G.assign(id=test.id).to_parquet("results/shap_test.parquet", index=False)
V.assign(id=test.id).to_parquet("results/shap_test_by_skill.parquet", index=False)
json.dump({"base_log": base, "importance_mean_abs": imp.astype(float).to_dict(), "mean_effect_pct": eff, "skills": sk.to_dict("records"), "interval_coverage_by_group": cov},
          open("results/shap_it.json", "w"), indent=2, ensure_ascii=False, default=float)
