import pandas as pd
import pytest

from src.config import FEATURES, TARGET
from src.data import clean, load_dataset, read_raw

RAW_TARGET = "default payment next month"


def test_clean_renames_columns_and_drops_id(raw_data):
    cleaned = clean(raw_data)

    assert list(cleaned.columns) == [*FEATURES, TARGET]
    assert cleaned["PAY_1"].tolist() == raw_data["PAY_0"].tolist()
    assert cleaned[TARGET].tolist() == raw_data[RAW_TARGET].tolist()


def test_clean_folds_undocumented_category_codes(raw_data):
    raw = raw_data.head(7).copy()
    raw["EDUCATION"] = [0, 1, 2, 3, 4, 5, 6]
    raw["MARRIAGE"] = [0, 1, 2, 3, 0, 1, 2]

    cleaned = clean(raw)

    assert cleaned["EDUCATION"].tolist() == [4, 1, 2, 3, 4, 4, 4]
    assert cleaned["MARRIAGE"].tolist() == [3, 1, 2, 3, 3, 1, 2]


def test_clean_accepts_dotted_target_name(raw_data):
    cleaned = clean(raw_data.rename(columns={RAW_TARGET: "default.payment.next.month"}))

    assert TARGET in cleaned.columns


def test_clean_without_target_keeps_features_only(raw_data):
    cleaned = clean(raw_data.drop(columns=RAW_TARGET), require_target=False)

    assert list(cleaned.columns) == FEATURES


def test_clean_rejects_missing_columns(raw_data):
    with pytest.raises(ValueError, match="LIMIT_BAL"):
        clean(raw_data.drop(columns="LIMIT_BAL"))


def test_clean_rejects_non_numeric_values(raw_data):
    raw = raw_data.head(3).copy()
    raw["AGE"] = ["unknown", 30, 40]

    with pytest.raises(ValueError, match="AGE"):
        clean(raw)


def test_clean_rejects_non_binary_target(raw_data):
    raw = raw_data.head(3).copy()
    raw[RAW_TARGET] = [0, 1, 2]

    with pytest.raises(ValueError, match="0 and 1"):
        clean(raw)


def test_clean_rejects_non_positive_credit_limit(raw_data):
    raw = raw_data.head(3).copy()
    raw["LIMIT_BAL"] = [50_000, 0, 20_000]

    with pytest.raises(ValueError, match="LIMIT_BAL"):
        clean(raw)


def test_load_dataset_splits_features_and_target(data_csv, raw_data):
    X, y = load_dataset(data_csv)

    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == len(raw_data)
    assert set(y.unique()) <= {0, 1}


def test_read_raw_reads_csv(data_csv, raw_data):
    pd.testing.assert_frame_equal(read_raw(data_csv), raw_data)
