import sys
from pathlib import Path

import streamlit as st
import mlflow
import pandas as pd

# Ajouter la racine du projet au chemin Python
BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.config import (
    APP_TITLE,
    APP_VERSION,
    MLFLOW_ARTIFACT_ROOT,
    MLFLOW_TRACKING_URI
)

from pages.experiments import show_experiments

from mlflow.tracking import MlflowClient