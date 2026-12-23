from flask import Blueprint, current_app, jsonify, render_template, request

from app.form import DEFAULT_APPLICANT, MONTH_ROWS, OPTIONS
from src.predict import predict_applicant
from src.validation import InvalidApplicant

bp = Blueprint("main", __name__)

MODEL_MISSING = "Model not trained yet. Run `python -m src.train` to create it."


def _bundle() -> dict | None:
    return current_app.extensions["model_store"].get()


@bp.route("/", methods=["GET", "POST"])
def index():
    bundle = _bundle()
    values, result, errors, status = DEFAULT_APPLICANT, None, [], 200
    if request.method == "POST":
        values = request.form.to_dict()
        if bundle is None:
            status = 503
        else:
            try:
                result = predict_applicant(bundle, values)
            except InvalidApplicant as exc:
                errors, status = exc.errors, 400

    page = render_template(
        "index.html",
        values=values,
        result=result,
        errors=errors,
        model_ready=bundle is not None,
        options=OPTIONS,
        month_rows=MONTH_ROWS,
    )
    return page, status


@bp.post("/api/predict")
def api_predict():
    bundle = _bundle()
    if bundle is None:
        return jsonify(error=MODEL_MISSING), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object with the applicant's fields."), 400
    try:
        return jsonify(predict_applicant(bundle, payload))
    except InvalidApplicant as exc:
        return jsonify(error="Invalid applicant data.", details=exc.errors), 400


@bp.get("/health")
def health():
    bundle = _bundle()
    return jsonify(
        status="ok",
        model_loaded=bundle is not None,
        model=bundle["metadata"]["model"] if bundle else None,
    )
