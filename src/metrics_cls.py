"""Classification metrics from predicted / true labels (1-6).

Plain accuracy is not reported as a headline: predicting class 3 for everything already gives ~87%.
Macro-F1 and balanced accuracy (= macro recall) weight every class equally.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

CLASSES = [1, 2, 3, 4, 5, 6]


def summarize_cls(y_true, y_pred):
    """-> (per-class DataFrame, confusion DataFrame, dict of scalar metrics). Classes absent from y_true are skipped in macro averages."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    table = pd.DataFrame({"class": CLASSES, "n": n, "precision": p, "recall": r, "f1": f}).set_index("class")
    present = [c for c in CLASSES if (y_true == c).any()]
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CLASSES),
                      index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES])
    scalars = {"macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
               "bal_acc": balanced_accuracy_score(y_true, y_pred),
               "acc": float((y_true == y_pred).mean())}
    return table, cm, scalars
