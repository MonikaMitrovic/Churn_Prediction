import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "churn"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning rules found in section 1 of the churn_eda notebook."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.lower()
    df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
    df["seniorcitizen"] = df["seniorcitizen"].map({0: "No", 1: "Yes"})
    df.loc[(df["tenure"] == 0) & df["totalcharges"].isna(), "totalcharges"] = 0.0

    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split into an EDA set (80%) and a test set (20%)."""
    eda_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )

    return eda_df, test_df
