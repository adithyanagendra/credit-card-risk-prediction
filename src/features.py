import pandas as pd

from src.config import BILL_AMOUNTS, PAY_AMOUNTS, PAY_STATUS

ENGINEERED_FEATURES = [
    "utilisation",
    "avg_utilisation",
    "repayment_ratio",
    "avg_repayment_ratio",
    "avg_delay",
    "max_delay",
    "months_delayed",
    "bill_trend",
]


def _repayment_ratio(paid: pd.Series, billed: pd.Series) -> pd.Series:
    """Share of a statement that was repaid, capped at 1; a statement with nothing owed counts as repaid."""
    ratio = paid / billed.where(billed > 0)
    return ratio.fillna(1.0).clip(0.0, 1.0)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    limit = out["LIMIT_BAL"]
    delays = out[PAY_STATUS].clip(lower=0)

    out["utilisation"] = out["BILL_AMT1"] / limit
    out["avg_utilisation"] = out[BILL_AMOUNTS].mean(axis=1) / limit
    # PAY_AMTk is paid against the previous month's statement, BILL_AMT(k+1).
    out["repayment_ratio"] = _repayment_ratio(out["PAY_AMT1"], out["BILL_AMT2"])
    out["avg_repayment_ratio"] = _repayment_ratio(
        out[PAY_AMOUNTS[:-1]].sum(axis=1), out[BILL_AMOUNTS[1:]].sum(axis=1)
    )
    out["avg_delay"] = delays.mean(axis=1)
    out["max_delay"] = delays.max(axis=1)
    out["months_delayed"] = (delays > 0).sum(axis=1)
    out["bill_trend"] = (out["BILL_AMT1"] - out["BILL_AMT6"]) / limit
    return out
