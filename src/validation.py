import math
from collections.abc import Mapping
from typing import Any

from src.config import BILL_AMOUNTS, FEATURES, PAY_AMOUNTS, PAY_STATUS

FIELD_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "LIMIT_BAL": (1, None),
    "SEX": (1, 2),
    "EDUCATION": (0, 6),
    "MARRIAGE": (0, 3),
    "AGE": (18, 100),
    **dict.fromkeys(PAY_STATUS, (-2, 9)),
    **dict.fromkeys(BILL_AMOUNTS, (None, None)),
    **dict.fromkeys(PAY_AMOUNTS, (0, None)),
}
INTEGER_FIELDS = {"SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY_STATUS}


class InvalidApplicant(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def _parse_field(field: str, value: Any) -> float:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{field} is required")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")

    low, high = FIELD_BOUNDS[field]
    if low is not None and number < low:
        raise ValueError(f"{field} must be at least {low}")
    if high is not None and number > high:
        raise ValueError(f"{field} must be at most {high}")
    if field in INTEGER_FIELDS:
        if not number.is_integer():
            raise ValueError(f"{field} must be a whole number")
        return int(number)
    return number


def validate_applicant(data: Mapping[str, Any]) -> dict[str, float]:
    record, errors = {}, []
    for field in FEATURES:
        try:
            record[field] = _parse_field(field, data.get(field))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise InvalidApplicant(errors)
    return record
