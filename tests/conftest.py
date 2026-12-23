import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_FILENAME, ROOT_DIR
from src.predict import load_bundle
from src.train import train

RAW_PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
RAW_TARGET = "default payment next month"


def make_raw_data(n_rows: int = 800, seed: int = 0) -> pd.DataFrame:
    """Synthetic applicants in the original UCI layout; default risk grows with delays and utilisation."""
    rng = np.random.default_rng(seed)
    limit = rng.integers(1, 51, n_rows) * 10_000
    utilisation = rng.beta(2, 3, n_rows) * 1.2
    status = rng.choice([-2, -1, 0, 1, 2, 3], size=(n_rows, 6), p=[0.1, 0.2, 0.45, 0.12, 0.09, 0.04])
    bills = (limit * utilisation)[:, None] * rng.uniform(0.8, 1.1, (n_rows, 6))
    payments = bills * rng.uniform(0.0, 0.4, (n_rows, 6))

    delays = status.clip(min=0)
    logit = -4.0 + 2.0 * delays[:, 0] + 1.5 * delays[:, 1:].mean(axis=1) + 3.0 * utilisation
    defaulted = rng.random(n_rows) < 1 / (1 + np.exp(-logit))

    frame = pd.DataFrame(
        {
            "ID": np.arange(1, n_rows + 1),
            "LIMIT_BAL": limit,
            "SEX": rng.integers(1, 3, n_rows),
            "EDUCATION": rng.choice(7, n_rows, p=[0.01, 0.35, 0.45, 0.13, 0.02, 0.02, 0.02]),
            "MARRIAGE": rng.choice(4, n_rows, p=[0.02, 0.45, 0.5, 0.03]),
            "AGE": rng.integers(21, 70, n_rows),
        }
    )
    for month, column in enumerate(RAW_PAY_STATUS):
        frame[column] = status[:, month]
    for month in range(6):
        frame[f"BILL_AMT{month + 1}"] = bills[:, month].round().astype(int)
    for month in range(6):
        frame[f"PAY_AMT{month + 1}"] = payments[:, month].round().astype(int)
    frame[RAW_TARGET] = defaulted.astype(int)
    return frame


@pytest.fixture
def raw_data() -> pd.DataFrame:
    return make_raw_data()


@pytest.fixture
def data_csv(tmp_path: Path, raw_data: pd.DataFrame) -> Path:
    path = tmp_path / "credit_card_default.csv"
    raw_data.to_csv(path, index=False)
    return path


@pytest.fixture
def applicant() -> dict:
    return json.loads((ROOT_DIR / "examples" / "applicant.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("trained")
    data_path = root / "credit_card_default.csv"
    make_raw_data().to_csv(data_path, index=False)
    train(data_path, root / "models", root / "reports", fast=True)
    return root / "models" / MODEL_FILENAME


@pytest.fixture(scope="session")
def bundle(model_path: Path) -> dict:
    return load_bundle(model_path)
