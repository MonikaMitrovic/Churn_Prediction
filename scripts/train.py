"""Train the final model: data/03_processed/eda_df.csv -> models/."""

import joblib
import pandas as pd

from churn_prediction.paths import TRAIN_FILE, MODEL_FILE
from churn_prediction.train import train
from churn_prediction.config import load_config


def main() -> None:
    config = load_config()
    eda_df = pd.read_csv(TRAIN_FILE)
    model = train(eda_df, config["model"])

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    print(f"model trained on {len(eda_df)} customers -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
