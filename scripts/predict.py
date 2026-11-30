"""Predvidja odlazak novih kupaca: data/01_raw/new_customers.csv -> data/04_predictions/."""

import joblib
import pandas as pd

from churn_prediction.paths import MODEL_FILE, NEW_CUSTOMERS_FILE, PREDICTIONS_FILE
from churn_prediction.predict import predict
from churn_prediction.config import load_config


def main() -> None:
    config = load_config()
    model = joblib.load(MODEL_FILE)
    raw = pd.read_csv(NEW_CUSTOMERS_FILE)
    predictions = predict(model, raw, threshold=config["prediction"]["threshold"])

    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS_FILE, index=False)

    # Kolona sadrži samo 0 i 1, pa je zbir jednak broju jedinica, tj. broju označenih kupaca
    n_flagged = predictions["churn_flag"].sum()
    print(
        f"Broj kupaca {len(predictions)}, {n_flagged} označeno kao rizično -> {PREDICTIONS_FILE}"
    )


if __name__ == "__main__":
    main()
