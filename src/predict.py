import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import MODEL_PATH, REPORTS_DIR
from src.data import clean, read_raw
from src.validation import validate_applicant

logger = logging.getLogger(__name__)

RECOMMENDATIONS = {
    "Low": "Approve with a standard credit limit.",
    "Medium": "Approve with a reduced limit or review the recent repayment history first.",
    "High": "Decline or refer the application for manual underwriting.",
}


def load_bundle(path: str | Path = MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def risk_band(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "High"
    if probability >= threshold / 2:
        return "Medium"
    return "Low"


def predict_frame(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    features = clean(df, require_target=False)[bundle["features"]]
    probability = bundle["pipeline"].predict_proba(features)[:, 1]
    threshold = bundle["threshold"]
    return pd.DataFrame(
        {
            "default_probability": probability.round(4),
            "predicted_default": (probability >= threshold).astype(int),
            "risk_band": [risk_band(p, threshold) for p in probability],
        },
        index=df.index,
    )


def predict_applicant(bundle: dict, applicant: Mapping[str, Any]) -> dict[str, Any]:
    record = validate_applicant(applicant)
    prediction = predict_frame(bundle, pd.DataFrame([record])).iloc[0]
    band = prediction["risk_band"]
    return {
        "default_probability": float(prediction["default_probability"]),
        "predicted_default": int(prediction["predicted_default"]),
        "risk_band": band,
        "recommendation": RECOMMENDATIONS[band],
        "threshold": round(float(bundle["threshold"]), 4),
    }


def score_file(bundle: dict, input_path: Path, output_path: Path) -> pd.DataFrame:
    raw = read_raw(input_path)
    scored = raw.join(predict_frame(bundle, raw))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_path, index=False)
    return scored


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score credit card applicants with the trained model.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="path to the saved model bundle")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="CSV or XLS file with one applicant per row")
    source.add_argument("--applicant", type=Path, help="JSON file describing a single applicant")
    parser.add_argument(
        "--output", type=Path, default=REPORTS_DIR / "predictions.csv", help="where to write predictions for --input"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        bundle = load_bundle(args.model)
        if args.applicant:
            applicant = json.loads(args.applicant.read_text(encoding="utf-8"))
            print(json.dumps(predict_applicant(bundle, applicant), indent=2))
            return
        scored = score_file(bundle, args.input, args.output)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    bands = scored["risk_band"].value_counts()
    logger.info("Wrote %d predictions to %s", len(scored), args.output)
    logger.info("Risk bands: %s", ", ".join(f"{band} {count}" for band, count in bands.items()))


if __name__ == "__main__":
    main()
