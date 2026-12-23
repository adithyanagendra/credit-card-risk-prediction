from pathlib import Path

from src.predict import load_bundle


class ModelStore:
    """Loads the model bundle lazily so the app can start before a model has been trained."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._bundle: dict | None = None

    def get(self) -> dict | None:
        if self._bundle is None and self.path.exists():
            self._bundle = load_bundle(self.path)
        return self._bundle
