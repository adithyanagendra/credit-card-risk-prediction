import pytest

from app import create_app
from app.form import DEFAULT_APPLICANT


@pytest.fixture
def client(model_path):
    app = create_app({"MODEL_PATH": str(model_path), "TESTING": True})
    return app.test_client()


@pytest.fixture
def untrained_client(tmp_path):
    app = create_app({"MODEL_PATH": str(tmp_path / "missing.joblib"), "TESTING": True})
    return app.test_client()


def test_model_path_can_come_from_environment(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    assert create_app().config["MODEL_PATH"] == str(model_path)


def test_health_reports_loaded_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "model_loaded": True, "model": "hist_gradient_boosting"}


def test_index_renders_form_with_defaults(client):
    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'name="LIMIT_BAL" value="120000"' in html
    assert 'name="PAY_6"' in html
    assert "Assess risk" in html


def test_form_submission_shows_assessment(client):
    form = {field: str(value) for field, value in DEFAULT_APPLICANT.items()}

    response = client.post("/", data=form)
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Probability of default" in html
    assert any(f"{band} risk" in html for band in ("Low", "Medium", "High"))


def test_form_submission_with_invalid_input_lists_errors(client):
    form = {field: str(value) for field, value in DEFAULT_APPLICANT.items()}
    form["AGE"] = "12"

    response = client.post("/", data=form)

    assert response.status_code == 400
    assert "AGE must be at least 18" in response.get_data(as_text=True)


def test_api_predict_returns_assessment(client, applicant):
    response = client.post("/api/predict", json=applicant)
    body = response.get_json()

    assert response.status_code == 200
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["risk_band"] in {"Low", "Medium", "High"}
    assert body["predicted_default"] in {0, 1}


def test_api_predict_rejects_invalid_fields(client, applicant):
    del applicant["AGE"]
    applicant["LIMIT_BAL"] = -5

    response = client.post("/api/predict", json=applicant)

    assert response.status_code == 400
    assert response.get_json()["details"] == ["LIMIT_BAL must be at least 1", "AGE is required"]


def test_api_predict_requires_json_object(client):
    response = client.post("/api/predict", data="LIMIT_BAL=1000", content_type="text/plain")

    assert response.status_code == 400
    assert "JSON object" in response.get_json()["error"]


def test_untrained_app_explains_missing_model(untrained_client, applicant):
    assert untrained_client.get("/health").get_json()["model_loaded"] is False
    assert "Model not trained yet" in untrained_client.get("/").get_data(as_text=True)

    response = untrained_client.post("/api/predict", json=applicant)

    assert response.status_code == 503
    assert "python -m src.train" in response.get_json()["error"]
