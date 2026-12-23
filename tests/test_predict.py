import json

import pandas as pd
import pytest

from src.config import PAY_AMOUNTS, PAY_STATUS
from src.predict import RECOMMENDATIONS, load_bundle, main, predict_applicant, predict_frame, risk_band
from src.validation import InvalidApplicant

BANDS = {"Low", "Medium", "High"}


@pytest.mark.parametrize(
    ("probability", "band"),
    [(0.0, "Low"), (0.19, "Low"), (0.2, "Medium"), (0.39, "Medium"), (0.4, "High"), (0.95, "High")],
)
def test_risk_band_is_relative_to_threshold(probability, band):
    assert risk_band(probability, threshold=0.4) == band


def test_predict_applicant_returns_probability_label_and_band(bundle, applicant):
    result = predict_applicant(bundle, applicant)

    assert set(result) == {"default_probability", "predicted_default", "risk_band", "recommendation", "threshold"}
    assert 0.0 <= result["default_probability"] <= 1.0
    assert result["risk_band"] in BANDS
    assert result["predicted_default"] == int(result["risk_band"] == "High")
    assert result["recommendation"] == RECOMMENDATIONS[result["risk_band"]]


def test_missed_payments_raise_the_predicted_risk(bundle, applicant):
    reliable = {**applicant, **dict.fromkeys(PAY_STATUS, -1), "BILL_AMT1": 5_000}
    struggling = {**applicant, **dict.fromkeys(PAY_STATUS, 3), **dict.fromkeys(PAY_AMOUNTS, 0)}

    low = predict_applicant(bundle, reliable)["default_probability"]
    high = predict_applicant(bundle, struggling)["default_probability"]

    assert high > low


def test_predict_applicant_validates_input(bundle, applicant):
    applicant["AGE"] = 12

    with pytest.raises(InvalidApplicant, match="AGE must be at least 18"):
        predict_applicant(bundle, applicant)


def test_predict_frame_scores_raw_rows(bundle, raw_data):
    predictions = predict_frame(bundle, raw_data)

    assert list(predictions.columns) == ["default_probability", "predicted_default", "risk_band"]
    assert predictions.index.equals(raw_data.index)
    assert predictions["default_probability"].between(0, 1).all()
    assert set(predictions["risk_band"]) <= BANDS
    assert (predictions["predicted_default"] == (predictions["risk_band"] == "High")).all()


def test_load_bundle_explains_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.train"):
        load_bundle(tmp_path / "missing.joblib")


def test_cli_writes_predictions_csv(model_path, data_csv, raw_data, tmp_path):
    output = tmp_path / "out" / "predictions.csv"

    main(["--model", str(model_path), "--input", str(data_csv), "--output", str(output)])

    scored = pd.read_csv(output)
    assert len(scored) == len(raw_data)
    assert {"ID", "default_probability", "predicted_default", "risk_band"} <= set(scored.columns)


def test_cli_scores_single_applicant(model_path, applicant, tmp_path, capsys):
    path = tmp_path / "applicant.json"
    path.write_text(json.dumps(applicant), encoding="utf-8")

    main(["--model", str(model_path), "--applicant", str(path)])

    result = json.loads(capsys.readouterr().out)
    assert result["risk_band"] in BANDS


def test_cli_exits_with_message_for_invalid_applicant(model_path, applicant, tmp_path):
    applicant["SEX"] = 5
    path = tmp_path / "applicant.json"
    path.write_text(json.dumps(applicant), encoding="utf-8")

    with pytest.raises(SystemExit, match="SEX must be at most 2"):
        main(["--model", str(model_path), "--applicant", str(path)])
