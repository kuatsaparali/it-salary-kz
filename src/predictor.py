"""Forecast, 80% range and explanation for one vacancy. Needs only model/, numpy and xgboost."""
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from features import SKILLS, english, level, work_format
from textclean import mask, strip_html

DIR = Path(__file__).resolve().parent.parent / "model"
META = json.loads((DIR / "meta.json").read_text(encoding="utf-8"))
MODEL = xgb.Booster(model_file=str(DIR / "xgb.json"))
LAST_MONTH = 9   # April 2025, the last month in the data


def features(title, description, role, city, experience, employment, schedule):
    text = mask(title + ". " + strip_html(description))
    f = {"role": role, "city": city, "experience": experience, "employment": employment, "gross": "False", "month": LAST_MONTH,
         "level": level(title, text), "english": english(text), "format": work_format(schedule, text)}
    f |= {f"sk_{k}": int(bool(p.search(text))) for k, p in SKILLS.items()}
    f["n_skills"] = sum(v for k, v in f.items() if k.startswith("sk_"))
    return f


def predict(f):
    x = np.zeros((1, META["n_onehot"] + len(META["numeric"])))
    owner = [""] * x.shape[1]   # which feature a column belongs to
    for c, cols in META["onehot"].items():
        for v, j in cols.items():
            owner[j] = c
        if f[c] in cols:
            x[0, cols[f[c]]] = 1
    for j, c in enumerate(META["numeric"], META["n_onehot"]):
        owner[j], x[0, j] = c, f[c]
    phi = MODEL.predict(xgb.DMatrix(x), pred_contribs=True)[0]   # TreeSHAP in log salary, last value = average forecast
    y, (lo, hi) = float(phi.sum()), META["interval_log"]
    effect = {}
    for o, v in zip(owner, phi[:-1]):
        effect[o] = effect.get(o, 0.0) + float(v)
    pct = lambda v: round((np.exp(v) - 1) * 100, 1)
    absent = sum(v for k, v in effect.items() if k.startswith("sk_") and not f[k])
    factors = [{"key": k, "value": None if k.startswith("sk_") else f[k], "effect_pct": pct(v)} for k, v in effect.items() if not k.startswith("sk_") or f[k]]
    factors.append({"key": "absent_skills", "value": None, "effect_pct": pct(absent)})
    return {"salary": float(np.exp(y)), "low": float(np.exp(y + lo)), "high": float(np.exp(y + hi)), "average": float(np.exp(phi[-1])),
            "factors": sorted(factors, key=lambda t: -abs(t["effect_pct"])), "skills": [k[3:] for k, v in f.items() if k.startswith("sk_") and v],
            "level": f["level"], "english": f["english"], "format": f["format"]}
