import tomllib
from pathlib import Path

from churn_prediction.paths import CONFIG_FILE


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Load the settings from config/model.toml."""
    with open(path, "rb") as f:
        return tomllib.load(f)
