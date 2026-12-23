from src.config import BILL_AMOUNTS, PAY_AMOUNTS, PAY_STATUS

MONTH_LABELS = ["Month 1 (latest)", "Month 2", "Month 3", "Month 4", "Month 5", "Month 6"]
MONTH_ROWS = list(zip(MONTH_LABELS, PAY_STATUS, BILL_AMOUNTS, PAY_AMOUNTS))

DEFAULT_APPLICANT = {
    "LIMIT_BAL": 120000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 2,
    "AGE": 35,
    **dict.fromkeys(PAY_STATUS, 0),
    **dict(zip(BILL_AMOUNTS, [42000, 40500, 39000, 37500, 36000, 34500])),
    **dict(zip(PAY_AMOUNTS, [2000, 1800, 1800, 1600, 1500, 1500])),
}

OPTIONS = {
    "SEX": [(1, "Male"), (2, "Female")],
    "EDUCATION": [(1, "Graduate school"), (2, "University"), (3, "High school"), (4, "Other")],
    "MARRIAGE": [(1, "Married"), (2, "Single"), (3, "Other")],
    "PAY_STATUS": [
        (-2, "No credit used"),
        (-1, "Paid in full"),
        (0, "Revolving credit"),
        (1, "1 month late"),
        *((months, f"{months} months late") for months in range(2, 9)),
        (9, "9+ months late"),
    ],
}
