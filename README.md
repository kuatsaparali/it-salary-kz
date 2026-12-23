# IT salary forecast for Kazakhstan

Paste an IT vacancy and get a salary forecast in KZT, an 80% range and the reasons behind it.
The model is trained on hh.kz vacancies.

**[Try it online](https://huggingface.co/spaces/kukonish/it-salary-kz)** (the page is in Russian, nothing to install)

![Explanation of one forecast](results/shap_example.png)

## Run the demo locally

A small FastAPI app with the same page and an API.

Python 3.10+. The trained model is in the repository, no data download is needed.

```bash
git clone https://github.com/kuatsaparali/it-salary-kz.git
cd it-salary-kz
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --port 8010
```

Open http://localhost:8010. API docs: http://localhost:8010/docs.
On macOS XGBoost needs OpenMP: `brew install libomp`.

```bash
curl -X POST localhost:8010/api/predict -H "Content-Type: application/json" \
  -d '{"title": "Middle Python Developer", "description": "FastAPI, Docker, Kafka", "city": "Астана", "experience": "between3And6"}'
```

### Version without a server

`space/` holds the same demo as a static page: the trees and TreeSHAP run in the browser (this is what the [online demo](https://huggingface.co/spaces/kukonish/it-salary-kz) runs).
`tests/test_space.py` checks that it gives the same forecasts as the Python model on all 3,854 vacancies.

```bash
python3 -m http.server 8011 --directory space
```

## Data

[chagatai-htr/headhunter-kazakhstan-all-regions](https://huggingface.co/datasets/chagatai-htr/headhunter-kazakhstan-all-regions)
(CC-BY-4.0), Jul 2024 – Apr 2025. 3,854 IT vacancies in KZT: train Jul 2024 – Jan 2025 (3,027),
validation Feb 2025 (302), test Mar – Apr 2025 (525). Reposts are removed from validation and test,
money amounts in the text are masked. Target: log of the midpoint of the stated salary.

Features are read from the text by rules: level, work format, English, 60+ technologies; plus role, city,
experience and employment from hh.kz.

## Results on test

R² of log salary:

| Model | Features only | + e5 embeddings | + TF-IDF |
|---|---|---|---|
| Linear (Ridge) | 0.590 | 0.634 | **0.684** |
| Random Forest | 0.612 | 0.616 | 0.633 |
| CatBoost | 0.622 | 0.641 | 0.660 |
| LightGBM | 0.632 | 0.655 | 0.652 |
| XGBoost | 0.631 | 0.664 | 0.655 |

- **Does the text help beyond the extracted features?** Moderately: +0.00 to +0.09 R². The gain is outside the
  bootstrap noise in 4 of 10 cases. About a fifth of test texts closely repeat a training text; without them the TF-IDF gain of
  the linear model is no longer significant, the gain of XGBoost + e5 is (`results/check_it.json`).
- **The demo uses XGBoost on features only**: MAE 141k KZT, R² 0.64. It is slightly less accurate than the best
  model, but fast and fully explainable.
- **Range:** the stated salary is inside it for 78.5% of test vacancies (target 80%, 95% CI 75–82%). Quantile
  regression did not beat this simple calibrated range.

### Why the error is large

- Vacancies with the same role, level, experience, city, format and employment still differ: the typical spread is 0.36 in log
  salary, close to the model error (0.38). Most of what is left is not in the data.
- Employers themselves state wide ranges: the upper bound is typically 1.5 times the lower one.
- Offers above 1M KZT are rare and underestimated by about 40%. The worst 10% of forecasts make 38% of the total error.
- More vacancies still help: R² grows from 0.56 (400 vacancies) to 0.64 (3,027).

## Limits

- Prices are those of 2024 – early 2025; the forecast is not adjusted for later salary growth.
- It predicts the salary stated in a vacancy, not what a person actually earns. Pay before and after tax is mixed.
- SHAP explains the model. It does not prove that a skill raises the salary.
- Vacancies in USD, RUB and EUR (about 10%) are excluded. Rules sometimes misread the level or English.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-research.txt
mkdir -p data/raw && curl -L -o data/raw/hh_kz_2024_2025.parquet \
  https://huggingface.co/datasets/chagatai-htr/headhunter-kazakhstan-all-regions/resolve/main/headhunter-kazakhstan-all-regions.parquet
export PYTHONPATH=src; PY=.venv/bin/python
$PY src/prepare_it.py data/raw/hh_kz_2024_2025.parquet data/it_prepared.parquet
$PY src/embed_it.py data/it_prepared.parquet data/it_emb_e5.npy
$PY src/compare_it.py      # models with and without text
$PY src/check_it.py        # near-duplicates
$PY src/intervals_it.py    # 80% ranges
$PY src/shap_it.py         # explanations
$PY src/plots_it.py        # figures
$PY src/errors_it.py data/raw/hh_kz_2024_2025.parquet
$PY src/train.py           # model of the demo
$PY src/build_space.py     # static version in space/
$PY -m pytest              # test_space.py needs Node.js
```

Related: [kz-salary-prediction](https://github.com/kuatsaparali/kz-salary-prediction), the same task for all professions.
