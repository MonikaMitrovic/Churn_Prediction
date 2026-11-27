import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD = 0.5


def compute_metrics(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float = THRESHOLD
) -> dict[str, float]:
    """Metrike iz verovatnoća koje je dao model (funkcija oceni iz junior_modeling)."""
    predikcije = (probabilities >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "recall": recall_score(y_true, predikcije),
        "precision": precision_score(y_true, predikcije, zero_division=0),
        "F1": f1_score(y_true, predikcije),
        "accuracy": accuracy_score(y_true, predikcije),
    }
