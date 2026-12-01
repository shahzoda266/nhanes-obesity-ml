"""Evaluation helpers: threshold metrics, bootstrap confidence intervals and
subgroup (fairness) analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)


def youden_threshold(y_true, proba) -> float:
    """Threshold maximising Youden's J = TPR + TNR - 1 (chosen on validation data)."""
    fpr, tpr, thr = roc_curve(y_true, proba)
    return float(thr[np.argmax(tpr - fpr)])


def classification_metrics(y_true, proba, threshold: float = 0.5, sample_weight=None) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1], sample_weight=sample_weight).ravel()
    return {
        "TPR (Recall)": tp / (tp + fn) if tp + fn else np.nan,
        "TNR (Specificity)": tn / (tn + fp) if tn + fp else np.nan,
        "Precision": precision_score(y_true, pred, zero_division=0, sample_weight=sample_weight),
        "F1": f1_score(y_true, pred, zero_division=0, sample_weight=sample_weight),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred, sample_weight=sample_weight),
        "ROC-AUC": roc_auc_score(y_true, proba, sample_weight=sample_weight),
        "PR-AUC": average_precision_score(y_true, proba, sample_weight=sample_weight),
        "Brier score": brier_score_loss(y_true, proba, sample_weight=sample_weight),
    }


def bootstrap_auc(y_true, proba_a, proba_b=None, n_boot: int = 2000, seed: int = 42) -> dict:
    """Percentile bootstrap 95% CI for ROC-AUC, and optionally for the paired
    difference AUC(a) - AUC(b) evaluated on the same resampled patients."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    a = np.asarray(proba_a)
    b = None if proba_b is None else np.asarray(proba_b)
    aucs, diffs = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        auc_a = roc_auc_score(y[idx], a[idx])
        aucs.append(auc_a)
        if b is not None:
            diffs.append(auc_a - roc_auc_score(y[idx], b[idx]))
    out = {"auc": roc_auc_score(y, a), "ci_low": np.percentile(aucs, 2.5), "ci_high": np.percentile(aucs, 97.5)}
    if b is not None:
        diffs = np.asarray(diffs)
        out.update({
            "diff": roc_auc_score(y, a) - roc_auc_score(y, b),
            "diff_ci_low": np.percentile(diffs, 2.5),
            "diff_ci_high": np.percentile(diffs, 97.5),
            # two-sided bootstrap p-value for H0: no difference
            "p_value": min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
        })
    return out


def subgroup_table(df: pd.DataFrame, group_col: str, y_col: str, proba_col: str, threshold: float) -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        if sub[y_col].nunique() < 2:
            continue
        m = classification_metrics(sub[y_col], sub[proba_col], threshold)
        rows.append({
            "group": g, "n": len(sub), "obesity rate": sub[y_col].mean(),
            "ROC-AUC": m["ROC-AUC"], "TPR (Recall)": m["TPR (Recall)"],
            "TNR (Specificity)": m["TNR (Specificity)"], "Precision": m["Precision"],
        })
    return pd.DataFrame(rows)
