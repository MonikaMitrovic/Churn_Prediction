"""Zajednicke funkcije za eda.ipynb i modeling.ipynb.

Cilj: identicno ciscenje i IDENTICAN split u oba fajla, tako da test set
ostane isti i nikad ne 'procuri' u EDA ili trening.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Churn"


def load_and_clean(path: str) -> pd.DataFrame:
    """Ciscenje koje NE koristi nikakve statistike podataka (samo tipovi i domenska pravila)."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # TotalCharges: prazni stringovi (" ") kod klijenata sa tenure == 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Domensko pravilo (ne statistika): nema tenure -> nista nije naplaceno
    df.loc[(df["tenure"] == 0) & df["TotalCharges"].isna(), "TotalCharges"] = 0.0

    # SeniorCitizen je 0/1 ali je kategorija -> ista notacija kao ostale
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return df


def get_splits(path: str):
    """Stratifikovani split na train_df (80%) i test_df (20%, zakljucan do samog kraja)."""
    df = load_and_clean(path)
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
