"""Evaluate the saved model on the test set: models/ + test_df.csv -> metrics."""

import joblib
import pandas as pd

from churn_prediction.evaluate import compute_metrics
from churn_prediction.features import split_features_target
from churn_prediction.paths import MODEL_FILE, TEST_FILE
from churn_prediction.config import load_config


def main() -> None:
    config = load_config()
    model = joblib.load(MODEL_FILE)
    test_df = pd.read_csv(TEST_FILE)
    X, y = split_features_target(test_df)
    probabilities = model.predict_proba(X)[:, 1]
    metrics = compute_metrics(
        y, probabilities, threshold=config["prediction"]["threshold"]
    )
    for name, value in metrics.items():
        print(f"{name:10s} {value:.3f}")


if __name__ == "__main__":
    main()
