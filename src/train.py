"""Train the model of the demo and save it to model/: XGBoost on structured features + one calibrated 80% interval.

Fitted on train, interval calibrated on val, so the saved model is exactly the one scored on test
(results/intervals_it.json, "constant | structured | calibrated").

Usage (from the repository root): PYTHONPATH=src python src/train.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from xgboost import XGBRegressor

from it_model import CAT, encoder, structured

df = pd.read_parquet("data/it_prepared.parquet").reset_index(drop=True)
tr, va, te = (np.flatnonzero(df.split == s) for s in ("train", "val", "test"))
y = df.y.to_numpy()
ohe = encoder(df.loc[tr])
X, num = structured(df, ohe)
make = lambda: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=5, colsample_bytree=0.5, subsample=0.8, random_state=0, n_jobs=6)
res = y[tr] - cross_val_predict(make(), X[tr], y[tr], cv=KFold(5, shuffle=True, random_state=0))
lo, hi = np.quantile(res, [0.1, 0.9])
m = make().fit(X[tr], y[tr])
pv = m.predict(X[va])
e = np.sort(np.maximum(pv + lo - y[va], y[va] - pv - hi))
k = e[int(np.ceil(0.8 * (len(e) + 1))) - 1]
lo, hi = float(lo - k), float(hi + k)

# value -> column of the one-hot block, so that the demo does not need scikit-learn
onehot, start = {}, 0
for c, cats, n in zip(CAT, ohe.categories_, ohe._n_features_outs):
    probe = df.loc[tr[:1], CAT].copy()
    onehot[c] = {}
    for v in cats:
        probe[c] = v
        onehot[c][v] = start + int(ohe.transform(probe)[0, start:start + n].argmax())
    start += n

pt = m.predict(X[te])
true = df.salary.to_numpy()[te]
metrics = {"n_train": len(tr), "n_test": len(te), "mae_kzt": float(np.abs(np.exp(pt) - true).mean()), "r2_log": float(r2_score(y[te], pt)),
           "coverage": float(((y[te] >= pt + lo) & (y[te] <= pt + hi)).mean())}
m.get_booster().save_model("model/xgb.json")
json.dump({"onehot": onehot, "numeric": num, "n_onehot": start, "interval_log": [lo, hi], "test": metrics}, open("model/meta.json", "w"), indent=1, ensure_ascii=False)
print(metrics, "| interval", lo, hi)
