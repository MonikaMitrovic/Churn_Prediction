import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute the metrics from the churn probabilities predicted by the model."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "recall": recall_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions),
        "accuracy": accuracy_score(y_true, predictions),
    }
