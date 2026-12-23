"""Figures for the diploma: feature importance, skill effects, explanation of one vacancy.

Usage (from the repository root): PYTHONPATH=src python src/plots_it.py [test_row_number]
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

UP, DOWN, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.major.size": 0})
RU = {"experience": "Опыт", "skills": "Навыки", "role": "Роль", "city": "Город", "n_skills": "Число навыков", "level": "Уровень", "employment": "Занятость",
      "format": "Формат работы", "month": "Месяц публикации", "english": "Английский", "gross": "До или после налогов"}
SK = {"pc_repair": "Ремонт и настройка ПК", "video_surveillance": "Видеонаблюдение", "helpdesk": "Help Desk", "windows_server": "Windows Server", "excel": "Excel", "node": "Node.js",
      "javascript": "JavaScript", "ci_cd": "CI/CD", "1c": "1С", "kafka": "Kafka", "erp_crm": "ERP, CRM", "bpmn_uml": "BPMN, UML", "postgresql": "PostgreSQL", "cisco": "Cisco, MikroTik",
      "typescript": "TypeScript", "kubernetes": "Kubernetes", "mssql": "MS SQL", "docker": "Docker", "microservices": "Микросервисы", "linux": "Linux", "html_css": "HTML, CSS", "php": "PHP"}
r = json.load(open("results/shap_it.json"))


def finish(fig, ax, title, sub, path):
    ax.set_axisbelow(True); ax.xaxis.grid(True, color=GRID, lw=.8)
    fig.suptitle(title, x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.text(.02, .905, sub, ha="left", va="top", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, .89)); fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)


imp = pd.Series(r["importance_mean_abs"]).sort_values()
v = np.expm1(imp) * 100
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh([RU[i] for i in imp.index], v, color=UP, height=.6)
for i, x in enumerate(v): ax.text(x + .3, i, f"{x:.1f}%", va="center", fontsize=10)
ax.set_xlabel("Насколько в среднем признак сдвигает прогноз, %")
finish(fig, ax, "Сильнее всего на прогноз влияет опыт", "Среднее |SHAP|, 525 тестовых IT-вакансий, март–апрель 2025", "results/shap_importance.png")

sk = pd.DataFrame(r["skills"]); sk = sk[(sk.lo > 0) | (sk.hi < 0)].sort_values("effect_pct").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8, 7.2))
for i, s in sk.iterrows():
    c = UP if s.effect_pct > 0 else DOWN
    ax.plot([s.lo, s.hi], [i, i], color=c, lw=2, alpha=.45, solid_capstyle="round"); ax.plot(s.effect_pct, i, "o", color=c, ms=8)
    pos = s.effect_pct > 0
    ax.text(s.hi + .7 if pos else s.lo - .7, i, f"{s.effect_pct:+.0f}%", va="center", ha="left" if pos else "right", fontsize=10)
ax.axvline(0, color=AXIS, lw=1); ax.margins(x=.09); ax.set_yticks(range(len(sk)), [SK.get(s, s) for s in sk.skill])
ax.set_xlabel("Сдвиг прогноза, если навык указан в вакансии, %")
finish(fig, ax, "Какие навыки связаны с более высоким прогнозом", "SHAP; линия — 95% интервал. Показаны навыки, у которых интервал не включает ноль.\nЭто связь в модели, а не доказательство причины", "results/shap_skills.png")

n = int(sys.argv[1]) if len(sys.argv) > 1 else 37
df = pd.read_parquet("data/it_prepared.parquet"); t = df[df.split == "test"].iloc[n]
z = np.load("results/interval_test_preds.npz"); lo, mid, hi = np.exp(z["constant | structured | calibrated"][n]) / 1e3
g = pd.read_parquet("results/shap_test.parquet"); assert g.id[n] == t.id == z["id"][n]
s = g.drop(columns="id").iloc[n]
assert abs(np.exp(s.sum() + r["base_log"]) / 1e3 - mid) < 1
s = s[s.abs().sort_values().index]; e = np.expm1(s) * 100
val = {"experience": {"noExperience": "нет", "between1And3": "1–3 года", "between3And6": "3–6 лет", "moreThan6": "больше 6 лет"}[t.experience], "city": t.city, "role": t.role, "level": t.level, "n_skills": t.n_skills}
fig, ax = plt.subplots(figsize=(8.6, 5.4))
ax.barh([f"{RU[i]}: {val[i]}" if i in val else RU[i] for i in s.index], e, color=[UP if x > 0 else DOWN for x in e], height=.6)
for i, x in enumerate(e): ax.text(x + (.6 if x >= 0 else -.6), i, f"{x:+.0f}%" if abs(x) >= .5 else "0%", va="center", ha="left" if x >= 0 else "right", fontsize=10)
ax.axvline(0, color=AXIS, lw=1); ax.margins(x=.15); ax.set_xlabel(f"Сдвиг от среднего прогноза {np.exp(r['base_log'])/1e3:.0f} тыс. ₸, % (проценты перемножаются)")
finish(fig, ax, f"Пример: {t.title}", f"Прогноз {mid:.0f} тыс. ₸, вилка {lo:.0f}–{hi:.0f} тыс. ₸. В вакансии указано {t.salary/1e3:.0f} тыс. ₸", "results/shap_example.png")
b = pd.read_parquet("results/shap_test_by_skill.parquet").iloc[n]
have = [c for c in df if c.startswith("sk_") and t[c] == 1]
print(t.title, t.city, t.experience, round(lo), round(mid), round(hi), t.salary, e.round(1).to_dict(), {c: round(float(np.expm1(b[c]) * 100), 1) for c in have})
