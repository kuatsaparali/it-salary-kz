"""The demo must return exactly what the evaluated model returned on test. Needs data/ and results/."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from predictor import features, predict  # noqa: E402


def test_same_as_evaluated_model():
    df = pd.read_parquet(ROOT / "data/it_prepared.parquet")
    z = np.load(ROOT / "results/interval_test_preds.npz")
    ref = np.exp(z["constant | structured | calibrated"])
    test = df[df.split == "test"].reset_index(drop=True)
    assert (test.id.values == z["id"]).all()
    for i in range(0, len(test), 5):
        r = predict(test.loc[i].to_dict())
        assert np.allclose([r["low"], r["salary"], r["high"]], ref[i], rtol=2e-3), test.title[i]


def test_features_match_training():
    df = pd.read_parquet(ROOT / "data/it_prepared.parquet")
    bad = 0
    for _, t in df.sample(300, random_state=0).iterrows():
        body = t.text[len(t.title) + 2:] if t.text.startswith(t.title) else t.text
        f = features(t.title, body, t.role, t.city, t.experience, t.employment, "remote" if t.format == "remote" else "fullDay")
        bad += any(f[c] != t[c] for c in ["level", "english", "format", *[c for c in df if c.startswith("sk_")]])
    assert bad == 0


def test_api():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    r = c.post("/api/predict", json={"title": "Python Developer", "description": "Docker, Kafka. Зарплата 900 000 тг", "city": "Нет такого города"}).json()
    assert r["low"] < r["salary"] < r["high"] and {"python", "docker", "kafka"} <= set(r["skills"])
    assert np.isclose(r["average"] * np.prod([1 + x["effect_pct"] / 100 for x in r["factors"]]), r["salary"], rtol=0.02)
    assert c.post("/api/predict", json={"title": ""}).status_code == 422
    assert c.get("/").status_code == 200
    json.dumps(c.get("/api/options").json())
