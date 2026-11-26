import pandas as pd
from sklearn.pipeline import Pipeline
from churn_prediction.features import build_preprocessor, split_features_target
from sklearn.linear_model import LogisticRegression


def build_model() -> Pipeline:
    """Pobednik iz junior_modeling: priprema + logistička regresija."""
    return Pipeline(
        [
            ("priprema", build_preprocessor()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )


def train(df: pd.DataFrame) -> Pipeline:
    """Trenira model na celom skupu za treniranje (eda_df) i vraća ga."""
    X, y = split_features_target(df)
    model = build_model()
    model.fit(X, y)
    return model
