import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import BILL_AMOUNTS, CATEGORICAL_FEATURES, PAY_AMOUNTS, PAY_STATUS
from src.features import ENGINEERED_FEATURES, add_features

MONETARY_FEATURES = ["LIMIT_BAL", *BILL_AMOUNTS, *PAY_AMOUNTS]
NUMERIC_FEATURES = ["AGE", *PAY_STATUS, *ENGINEERED_FEATURES]


def signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("monetary", make_pipeline(FunctionTransformer(signed_log1p), StandardScaler()), MONETARY_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(model: ClassifierMixin) -> Pipeline:
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )
