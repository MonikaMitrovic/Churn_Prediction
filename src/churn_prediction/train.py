import pandas as pd
from sklearn.pipeline import Pipeline
from churn_prediction.features import build_preprocessor, split_features_target
from sklearn.linear_model import LogisticRegression


def build_model(params: dict) -> Pipeline:
    """Pobednik iz junior_modeling: priprema + logistička regresija."""
    return Pipeline(
        [
            ("priprema", build_preprocessor()),
            ("model", LogisticRegression(**params)),
        ]
    )


def train(df: pd.DataFrame, params: dict) -> Pipeline:
    """Trenira model na celom skupu za treniranje (eda_df) i vraća ga."""
    X, y = split_features_target(df)
    model = build_model(params)
    model.fit(X, y)
    return model
