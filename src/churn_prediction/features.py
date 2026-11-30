import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_prediction.data import TARGET

ID_COLUMN = "customerid"
NUMERIC_COLUMNS = ["tenure", "monthlycharges", "totalcharges"]
CATEGORICAL_COLUMNS = [
    "gender",
    "seniorcitizen",
    "partner",
    "dependents",
    "phoneservice",
    "multiplelines",
    "internetservice",
    "onlinesecurity",
    "onlinebackup",
    "deviceprotection",
    "techsupport",
    "streamingtv",
    "streamingmovies",
    "contract",
    "paperlessbilling",
    "paymentmethod",
]


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the model input columns (without the ID and the target)."""
    return df[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS]


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split into model input (X) and target (y); map churn Yes/No to 1/0."""
    X = select_features(df)
    y = df[TARGET].map({"No": 0, "Yes": 1})
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Scale the numeric columns and one-hot encode the categorical columns."""
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    return preprocessor
