import pandas as pd
from sklearn.pipeline import Pipeline
from churn_prediction.features import build_preprocessor, split_features_target
from sklearn.linear_model import LogisticRegression


def build_model(params: dict) -> Pipeline:
    """The winner from junior_modeling: preprocessing + logistic regression."""
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", LogisticRegression(**params)),
        ]
    )


def train(df: pd.DataFrame, params: dict) -> Pipeline:
    """Train the model on the whole training set (eda_df) and return it."""
    X, y = split_features_target(df)
    model = build_model(params)
    model.fit(X, y)
    return model
