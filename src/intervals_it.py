"""80% salary intervals for IT vacancies (10th-90th percentile), scored on test (Mar-Apr 2025).

Methods
  constant     point forecast (XGBoost) +- the same residual quantiles for everybody
  quantile     one model per quantile (LightGBM / CatBoost, pinball loss)
  + calibrated conformalised quantile regression: the interval is widened or narrowed by one number so
               that it covers 80% of validation vacancies (Feb 2025)
Metrics: coverage (target 80%), median width relative to the forecast, pinball loss in log salary.

Usage (from the repository root): PYTHONPATH=src python src/intervals_it.py
"""
import json
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold, cross_val_predict
from xgboost import XGBRegressor

from it_model import load

warnings.filterwarnings("ignore", message="X does not have valid feature names")
Q = (0.1, 0.5, 0.9)
df, ix, S, X_text, _ = load()
y = df.y.to_numpy()
tr, va, te = ix["train"], ix["val"], ix["test"]


def lgbm(X):
    m = [LGBMRegressor(objective="quantile", alpha=q, n_estimators=400, learning_rate=0.03, num_leaves=15, colsample_bytree=0.5,
                       subsample=0.8, subsample_freq=1, random_state=0, n_jobs=6, verbose=-1).fit(X[tr], y[tr]) for q in Q]
    return lambda i: np.column_stack([k.predict(X[i]) for k in m])


def catb(X):
    m = CatBoostRegressor(loss_function="MultiQuantile:alpha=0.1,0.5,0.9", iterations=800, learning_rate=0.05, depth=6, random_seed=0,
                          verbose=0, thread_count=6, allow_writing_files=False).fit(X[tr], y[tr])
    return lambda i: m.predict(X[i])


def const(X):
    make = lambda: XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=5, colsample_bytree=0.5, subsample=0.8, random_state=0, n_jobs=6)
    res = y[tr] - cross_val_predict(make(), X[tr], y[tr], cv=KFold(5, shuffle=True, random_state=0))
    m, r = make().fit(X[tr], y[tr]), np.quantile(res, [0.1, 0.9])
    return lambda i: (lambda p: np.column_stack([p + r[0], p, p + r[1]]))(m.predict(X[i]))


def calibrate(f):
    P = np.sort(f(va), axis=1)
    e = np.maximum(P[:, 0] - y[va], y[va] - P[:, 2])
    k = np.sort(e)[int(np.ceil(0.8 * (len(e) + 1))) - 1]
    return float(k), lambda i: np.sort(f(i), axis=1) + np.array([-k, 0, k])


methods = {}
for view, X in {"structured": S, "+ text": X_text}.items():
    for name, make in {"constant": const, "LightGBM quantile": lgbm, "CatBoost quantile": catb}.items():
        f = make(X)
        methods[f"{name} | {view}"] = lambda i, f=f: np.sort(f(i), axis=1)
        k, g = calibrate(f)
        methods[f"{name} | {view} | calibrated"] = g
        print(f"{name} | {view}: calibration shift {k:+.3f}")

boot = np.random.default_rng(42).integers(0, len(te), (2000, len(te)))
t, test = y[te], df.loc[te].reset_index(drop=True)
out, preds = {}, {}
for name, f in methods.items():
    P = preds[name] = f(te)
    pin = np.mean([np.maximum(q * (t - P[:, j]), (q - 1) * (t - P[:, j])) for j, q in enumerate(Q)], axis=0)
    inside = (t >= P[:, 0]) & (t <= P[:, 2])
    out[name] = {"coverage": float(inside.mean()), "coverage_95ci": np.percentile(inside[boot].mean(1), [2.5, 97.5]).tolist(),
                 "median_width_kzt": float(np.median(np.exp(P[:, 2]) - np.exp(P[:, 0]))),
                 "median_ratio_high_to_low": float(np.median(np.exp(P[:, 2] - P[:, 0]))), "pinball": float(pin.mean()),
                 "median_mae_kzt": float(np.abs(np.exp(P[:, 1]) - test.salary).mean())}
    o = out[name]
    print(f"{name:47s} cover {o['coverage']:.1%} [{o['coverage_95ci'][0]:.1%}, {o['coverage_95ci'][1]:.1%}]  width {o['median_width_kzt']:>8,.0f}  high/low {o['median_ratio_high_to_low']:.2f}  pinball {o['pinball']:.4f}  MAE {o['median_mae_kzt']:,.0f}")

np.savez("results/interval_test_preds.npz", id=test.id, y=t, **preds)
json.dump(out, open("results/intervals_it.json", "w"), indent=2, ensure_ascii=False)
