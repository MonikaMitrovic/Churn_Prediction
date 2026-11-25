import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_prediction.data import TARGET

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


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """odvaja ulaz modela X od cilja (y); churn yes/no pretvara u 1/0"""
    X = df[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS]
    y = df[TARGET].map({"No": 0, "Yes": 1})
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Skaliranje brojeva i one-hot kodiranje kategorija."""
    priprema = ColumnTransformer(
        [
            ("brojevi", StandardScaler(), NUMERIC_COLUMNS),
            (
                "kategorije",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    return priprema
