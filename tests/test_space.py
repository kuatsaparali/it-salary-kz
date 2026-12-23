"""The browser version must agree with the Python one on real vacancies. Needs data/ and Node.js."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from predictor import features, predict  # noqa: E402

RUN = """
import { readFileSync } from "node:fs";
import { load } from "./predictor.js";
const m = load(JSON.parse(readFileSync("model.json", "utf8")), s => s);
console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map(m.predict)));
"""


def test_browser_equals_python():
    df = pd.read_parquet(ROOT / "data/it_prepared.parquet")
    cases = [{"title": t.title, "description": t.text[len(t.title) + 2:] if t.text.startswith(t.title) else t.text, "role": t.role, "city": t.city,
              "experience": t.experience, "employment": t.employment, "schedule": "remote" if t.format == "remote" else "fullDay"}
             for t in df.itertuples()]
    # Money and currency are already masked in the dataset, so add raw ones.
    cases += [{**c, "description": f"Оклад {s}. " + c["description"]} for c, s in
              zip(cases, ["500 000 тг", "от 300 тыс. тенге", "450к на руки", "1.5 млн ₸", "2000 USD", "до 900\u00a0000 ₸", "350000", "20 руб"])]
    out = subprocess.run(["node", "--input-type=module", "-e", RUN], cwd=ROOT / "space", input=json.dumps(cases), capture_output=True, text=True, check=True).stdout
    for c, a in zip(cases, json.loads(out), strict=True):
        b = predict(features(**c))
        assert [a[k] for k in ("level", "english", "format", "skills")] == [b[k] for k in ("level", "english", "format", "skills")], c["title"]
        assert np.allclose([a[k] for k in ("salary", "low", "high", "average")], [b[k] for k in ("salary", "low", "high", "average")], rtol=1e-4), c["title"]
        fa, fb = ({f["key"]: f["effect_pct"] for f in r["factors"]} for r in (a, b))
        assert fa.keys() == fb.keys() and all(abs(fa[k] - fb[k]) < 0.11 for k in fa), c["title"]
