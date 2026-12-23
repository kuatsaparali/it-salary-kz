"""Shared metrics, so every model is scored the same way. Predictions are in log-KZT."""
import numpy as np
from sklearn.metrics import r2_score


def report(part, pred_log):
    true = part["salary"].to_numpy()
    pred = np.exp(pred_log)
    by_exp = {
        e: float(np.median(np.abs(pred[m] - true[m])))
        for e in part["experience"].unique()
        for m in [(part["experience"] == e).to_numpy()]
    }
    return {
        "mae_kzt": float(np.mean(np.abs(pred - true))),
        "median_ae_kzt": float(np.median(np.abs(pred - true))),
        "mape": float(np.mean(np.abs(pred - true) / true)),
        "r2_log": float(r2_score(part["y"], pred_log)),
        # < 1 means the model systematically underpredicts (e.g. after wage growth)
        "median_pred_to_true": float(np.median(pred / true)),
        "median_ae_by_experience": by_exp,
    }
