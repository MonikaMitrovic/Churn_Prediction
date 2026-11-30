"""Build the processed data: raw CSV -> data/03_processed/."""

import pandas as pd

from churn_prediction.data import clean, split
from churn_prediction.paths import RAW_DATA_FILE, TEST_FILE, TRAIN_FILE


def main() -> None:
    raw = pd.read_csv(RAW_DATA_FILE)
    df = clean(raw)
    eda_df, test_df = split(df)

    TRAIN_FILE.parent.mkdir(parents=True, exist_ok=True)
    eda_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print(f"eda: {eda_df.shape} -> {TRAIN_FILE}")
    print(f"test: {test_df.shape} -> {TEST_FILE}")


if __name__ == "__main__":
    main()
