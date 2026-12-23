import numpy as np
import pandas as pd
import pytest

from src.config import BILL_AMOUNTS, PAY_AMOUNTS, PAY_STATUS
from src.data import clean
from src.features import ENGINEERED_FEATURES, add_features


def make_applicant(**overrides) -> pd.DataFrame:
    row = {
        "LIMIT_BAL": 100_000,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 1,
        "AGE": 30,
        **dict.fromkeys(PAY_STATUS, 0),
        **dict.fromkeys(BILL_AMOUNTS, 0),
        **dict.fromkeys(PAY_AMOUNTS, 0),
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_utilisation_and_bill_trend_are_relative_to_credit_limit():
    bills = dict(zip(BILL_AMOUNTS, [50_000, 40_000, 30_000, 30_000, 20_000, 10_000]))

    features = add_features(make_applicant(**bills)).iloc[0]

    assert features["utilisation"] == pytest.approx(0.5)
    assert features["avg_utilisation"] == pytest.approx(0.3)
    assert features["bill_trend"] == pytest.approx(0.4)


def test_delay_features_ignore_on_time_statuses():
    statuses = dict(zip(PAY_STATUS, [2, 0, -1, 1, -2, 0]))

    features = add_features(make_applicant(**statuses)).iloc[0]

    assert features["avg_delay"] == pytest.approx(0.5)
    assert features["max_delay"] == 2
    assert features["months_delayed"] == 2


@pytest.mark.parametrize(
    ("paid", "billed", "expected"),
    [(5_000, 20_000, 0.25), (0, 0, 1.0), (0, -3_000, 1.0), (30_000, 20_000, 1.0)],
)
def test_repayment_ratio_compares_payment_with_previous_statement(paid, billed, expected):
    features = add_features(make_applicant(PAY_AMT1=paid, BILL_AMT2=billed)).iloc[0]

    assert features["repayment_ratio"] == pytest.approx(expected)


def test_average_repayment_ratio_uses_five_matched_months():
    amounts = {
        **dict(zip(BILL_AMOUNTS, [99_999, 10_000, 10_000, 10_000, 10_000, 10_000])),
        **dict(zip(PAY_AMOUNTS, [5_000, 5_000, 5_000, 5_000, 5_000, 99_999])),
    }

    features = add_features(make_applicant(**amounts)).iloc[0]

    assert features["avg_repayment_ratio"] == pytest.approx(0.5)


def test_add_features_keeps_input_unchanged_and_values_finite(raw_data):
    df = clean(raw_data)
    original = df.copy()

    features = add_features(df)

    pd.testing.assert_frame_equal(df, original)
    assert set(ENGINEERED_FEATURES) <= set(features.columns)
    assert np.isfinite(features[ENGINEERED_FEATURES].to_numpy(dtype=float)).all()
