
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db"
)

MLFLOW_ARTIFACT_ROOT = os.getenv(
    "MLFLOW_ARTIFACT_ROOT",
    str(BASE_DIR / "mlartifacts")
)

APP_TITLE = "ModelTrack"
APP_VERSION = "1.0.0"
