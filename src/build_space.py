"""Build the static page for Hugging Face Spaces: space/model.json (trees + text rules) and space/index.html.

Usage (from the repository root): PYTHONPATH=src python src/build_space.py
"""
import inspect
import json
import re
from pathlib import Path

import features as F
import textclean as T
from predictor import LAST_MONTH, META

SETS = {"w": r"\p{L}\p{N}_", "d": r"\p{Nd}", "s": r"\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"}
W = f"[{SETS['w']}]"


def js(p):
    """Python regex -> JavaScript: there \\w, \\d and \\b do not know Cyrillic letters."""
    out, i, inside = "", 0, False
    while i < len(p):
        c = p[i]
        if c == "\\":
            e = p[i + 1]
            i += 2
            if e == "b":
                out += f"(?:(?<={W})(?!{W})|(?<!{W})(?={W}))"
            elif e in SETS:
                out += SETS[e] if inside else f"[{SETS[e]}]"
            else:
                assert not e.isalnum(), p
                out += "\\" + e if e in r"\^$.*+?()[]{}|/" else e
            continue
        inside = c == "[" or (inside and c != "]")
        out += c
        i += 1
    return out


def literal(func, start):
    """The regex written inside a function of features.py that begins with `start`."""
    found = [p for p in re.findall(r're\.\w+\(r"([^"]+)"', inspect.getsource(func)) if p.startswith(start)]
    assert len(found) == 1, (func.__name__, found)
    return js(found[0])


rules = {"levels": [[n, js(p), js(p.split("|")[0])] for n, p in F.LEVELS], "skills": {k: js(p.pattern) for k, p in F.SKILLS.items()},
         "cefr": [[n, js(p)] for n, p in F.CEFR], "money": js(T.MONEY.pattern), "currency": js(T.CURRENCY.pattern), "space": js(r"\s+"),
         "english": literal(F.english, "англ"), "fluent": literal(F.english, "свободн"), "hybrid": literal(F.work_format, "гибрид")}

learner = json.loads(Path("model/xgb.json").read_text())["learner"]
trees = [[t["left_children"], t["right_children"], t["split_indices"], t["split_conditions"], t["sum_hessian"], t["base_weights"]]
         for t in learner["gradient_booster"]["model"]["trees"]]
# In a leaf, split_conditions holds the output of the leaf.
for t in trees:
    t[5] = [c if l < 0 else 0 for l, c in zip(t[0], t[3])]
model = {**META, "last_month": LAST_MONTH, "rules": rules, "base": float(learner["learner_model_param"]["base_score"].strip("[]")), "trees": trees}
Path("space/model.json").write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

page = Path("app/index.html").read_text(encoding="utf-8")
for old, new in [
    ("<script>\n", '<script type="module">\nimport { load } from "./predictor.js";\nlet model;\n'),
    ('fetch("/api/options").then(r => r.json()).then(o => {\n',
     'fetch("./model.json").then(r => r.json()).then(m => {\n  model = load(m);\n  const o = { roles: Object.keys(m.onehot.role), cities: Object.keys(m.onehot.city), test: m.test };\n'),
    ('    const r = await fetch("/api/predict", { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(Object.fromEntries(new FormData(e.target))) });\n'
     "    if (!r.ok) throw 0;\n    show(await r.json());\n",
     "    await ready;\n    show(model.predict(Object.fromEntries(new FormData(e.target))));\n"),
    ("Проверьте должность и что сервер запущен, затем попробуйте ещё раз.", "Обновите страницу и попробуйте ещё раз."),
    ("Сервер не отвечает. Запустите его и обновите страницу.", "Модель не загрузилась. Обновите страницу."),
]:
    assert page.count(old) == 1, old
    page = page.replace(old, new)
Path("space/index.html").write_text(page, encoding="utf-8")
