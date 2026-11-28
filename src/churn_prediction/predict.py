import pandas as pd
from sklearn.pipeline import Pipeline

from churn_prediction.data import clean
from churn_prediction.features import select_features, ID_COLUMN
from churn_prediction.evaluate import THRESHOLD


def predict(
    model: Pipeline, raw: pd.DataFrame, threshold: float = THRESHOLD
) -> pd.DataFrame:
    """Sirovi podaci o kupcima -> verovatnoća odlaska i oznaka rizičnih"""
    df = clean(raw)
    X = select_features(df)
    probabilities = model.predict_proba(X)[:, 1]
    flagged = pd.DataFrame(
        {
            ID_COLUMN: df[ID_COLUMN],
            "churn_probability": probabilities,
            "churn_flag": (probabilities >= threshold).astype(int),
        }
    )
    return flagged
