---
title: IT Salary Kazakhstan
emoji: 💼
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
short_description: Salary range for an IT vacancy in Kazakhstan
---

# IT salary forecast for Kazakhstan

Paste an IT vacancy and get a salary forecast in tenge, an 80% range and the reasons behind it. The page is in Russian.

The model (XGBoost, 400 trees) runs in the browser, so the vacancy text is not sent anywhere.

- Trained on 3,027 hh.kz vacancies, July 2024 to January 2025.
- On 525 later vacancies (March and April 2025): R² 0.64 on log salary, mean absolute error 141k ₸, the range covers 78.5%.
- Salaries may have grown since then, so forecasts can be too low.

Code, model comparison and SHAP analysis: https://github.com/kuatsaparali/it-salary-kz
