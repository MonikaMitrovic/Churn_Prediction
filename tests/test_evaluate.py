import pandas as pd
import numpy as np

from churn_prediction.evaluate import compute_metrics


def test_threshold_changes_recall():
    y_true = pd.Series([0, 0, 1, 1])
    probabilities = np.array([0.10, 0.40, 0.35, 0.80])

    assert compute_metrics(y_true, probabilities, threshold=0.5)["recall"] == 0.5
    assert compute_metrics(y_true, probabilities, threshold=0.3)["recall"] == 1.0
