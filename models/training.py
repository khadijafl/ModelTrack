
import mlflow
import joblib
import tempfile
import os
import pandas as pd
import yaml

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)


# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "datasets" / "breast_cancer.csv"
DVC_FILE_PATH = BASE_DIR / "datasets" / "breast_cancer.csv.dvc"


def train_model(n_estimators=100, max_depth=5):

    # 1. Vérifier la présence du dataset
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATASET_PATH}"
        )

    # 2. Lire les métadonnées DVC
    if not DVC_FILE_PATH.exists():
        raise FileNotFoundError(
            f"Fichier DVC introuvable : {DVC_FILE_PATH}"
        )

    dvc_metadata = yaml.safe_load(
        DVC_FILE_PATH.read_text(encoding="utf-8")
    )

    outputs = dvc_metadata.get("outs", [])

    if not outputs or "md5" not in outputs[0]:
        raise ValueError(
            "Hash DVC introuvable dans le fichier .dvc"
        )

    dataset_hash = outputs[0]["md5"]

    # 3. Charger le dataset
    data = pd.read_csv(DATASET_PATH)

    X = data.drop(columns=["target"])
    y = data["target"]

    # 4. Séparer les données
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5. Créer le modèle
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )

    # 6. Entraîner le modèle
    model.fit(X_train, y_train)

    # 7. Prédictions
    predictions = model.predict(X_test)

    # 8. Calculer les métriques
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)

    # 9. Enregistrer l'expérience dans MLflow
    with mlflow.start_run(run_name="RandomForest"):

        mlflow.log_param("model", "RandomForest")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        mlflow.log_param("dataset", DATASET_PATH.name)
        mlflow.log_param("dataset_name", DATASET_PATH.name)
        mlflow.log_param("dataset_dvc_hash", dataset_hash)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        # 10. Sauvegarder le modèle
        with tempfile.TemporaryDirectory() as temp_dir:

            model_path = os.path.join(
                temp_dir,
                "random_forest_model.joblib"
            )

            joblib.dump(model, model_path)

            mlflow.log_artifact(
                model_path,
                artifact_path="models"
            )

    return accuracy, precision, recall
