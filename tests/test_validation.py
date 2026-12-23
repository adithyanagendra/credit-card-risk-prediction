import pytest

from src.config import FEATURES
from src.validation import InvalidApplicant, validate_applicant


def test_validate_applicant_converts_form_strings(applicant):
    record = validate_applicant({field: str(value) for field, value in applicant.items()})

    assert list(record) == FEATURES
    assert record["EDUCATION"] == 2 and isinstance(record["EDUCATION"], int)
    assert record["LIMIT_BAL"] == pytest.approx(50_000)


def test_validate_applicant_collects_every_problem(applicant):
    del applicant["LIMIT_BAL"]
    applicant.update(AGE="thirty", SEX=3, PAY_1=1.5, PAY_AMT2=-100, BILL_AMT1="nan")

    with pytest.raises(InvalidApplicant) as excinfo:
        validate_applicant(applicant)

    assert excinfo.value.errors == [
        "LIMIT_BAL is required",
        "SEX must be at most 2",
        "AGE must be a number",
        "PAY_1 must be a whole number",
        "BILL_AMT1 must be a finite number",
        "PAY_AMT2 must be at least 0",
    ]


def test_negative_bill_amounts_are_allowed(applicant):
    applicant["BILL_AMT3"] = -2_500

    assert validate_applicant(applicant)["BILL_AMT3"] == -2_500
