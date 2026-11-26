"""Trenira finalni model: data/03_processed/eda_df.csv -> models/."""

import joblib
import pandas as pd

from churn_prediction.paths import TRAIN_FILE, MODEL_FILE
from churn_prediction.train import train


def main() -> None:
    eda_df = pd.read_csv(TRAIN_FILE)
    model = train(eda_df)

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    print(f"model istreniran na {len(eda_df)} kupaca -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
