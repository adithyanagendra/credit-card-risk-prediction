from pathlib import Path

import pandas as pd

from src.config import FEATURES, TARGET

COLUMN_ALIASES = {
    "PAY_0": "PAY_1",
    "default payment next month": TARGET,
    "default.payment.next.month": TARGET,
}
EDUCATION_CODES = [1, 2, 3, 4]
MARRIAGE_CODES = [1, 2, 3]
EDUCATION_OTHER = 4
MARRIAGE_OTHER = 3


def read_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".xls":
        # The UCI spreadsheet has an extra X1..X23/Y header row above the real column names.
        return pd.read_excel(path, header=1)
    return pd.read_csv(path)


def clean(raw: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    df = raw.rename(columns=COLUMN_ALIASES)
    columns = [*FEATURES, TARGET] if require_target else FEATURES
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df[columns].apply(pd.to_numeric, errors="coerce")
    invalid = df.columns[df.isna().any()].tolist()
    if invalid:
        raise ValueError(f"Missing or non-numeric values in: {', '.join(invalid)}")
    if (df["LIMIT_BAL"] <= 0).any():
        raise ValueError("LIMIT_BAL must be positive")
    if require_target and not df[TARGET].isin([0, 1]).all():
        raise ValueError(f"'{TARGET}' must only contain 0 and 1")

    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin(EDUCATION_CODES), EDUCATION_OTHER)
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin(MARRIAGE_CODES), MARRIAGE_OTHER)
    return df


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    df = clean(read_raw(path))
    return df[FEATURES], df[TARGET].astype(int)
