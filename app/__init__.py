import os
from typing import Any

from flask import Flask

from app.model_store import ModelStore
from app.routes import bp
from src.config import MODEL_PATH


def create_app(config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MODEL_PATH"] = os.environ.get("MODEL_PATH", str(MODEL_PATH))
    if config:
        app.config.update(config)

    app.extensions["model_store"] = ModelStore(app.config["MODEL_PATH"])
    app.register_blueprint(bp)
    return app
