"""
Shared regression/classification metrics for the Assam flood project.
NSE and KGE aren't in sklearn (they're hydrology-standard), so implemented here.
"""
import numpy as np
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)


def nse(y_true, y_pred):
    """Nash-Sutcliffe Efficiency. 1 = perfect, 0 = as good as predicting the mean, <0 = worse than the mean."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    numerator = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - numerator / denominator


def kge(y_true, y_pred):
    """Kling-Gupta Efficiency (2009 formulation)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    r = np.corrcoef(y_true, y_pred)[0, 1]
    alpha = np.std(y_pred) / np.std(y_true)
    beta = np.mean(y_pred) / np.mean(y_true)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def mape(y_true, y_pred):
    """Mean Absolute Percentage Error. Undefined/unstable near y_true=0, so guard against it."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = np.abs(y_true) > 1e-6
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def pbias(y_true, y_pred):
    """Percent Bias. 0 = unbiased; positive = model underpredicts on average; negative = overpredicts.
    Standard hydrology metric (Moriasi et al. 2007) — directly answers 'does this model
    systematically run high or low', which NSE/R2 alone don't tell you."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return 100 * np.sum(y_true - y_pred) / np.sum(y_true)


def regression_metrics(y_true, y_pred, model_name=""):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "model": model_name,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape(y_true, y_pred),
        "R2": r2,
        "NSE": nse(y_true, y_pred),
        "KGE": kge(y_true, y_pred),
        "PBIAS": pbias(y_true, y_pred),
    }


def classification_metrics(y_true_binary, y_pred_binary, y_pred_score=None, model_name=""):
    result = {
        "model": model_name,
        "accuracy": accuracy_score(y_true_binary, y_pred_binary),
        "precision": precision_score(y_true_binary, y_pred_binary, zero_division=0),
        "recall": recall_score(y_true_binary, y_pred_binary, zero_division=0),
        "f1": f1_score(y_true_binary, y_pred_binary, zero_division=0),
    }
    if y_pred_score is not None and len(np.unique(y_true_binary)) > 1:
        result["auc"] = roc_auc_score(y_true_binary, y_pred_score)
    else:
        result["auc"] = float("nan")
    cm = confusion_matrix(y_true_binary, y_pred_binary)
    result["confusion_matrix"] = cm.tolist()
    return result
