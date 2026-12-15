
import os
import re
import tempfile
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml


from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"

GIT_COMMIT = os.getenv("MODELTRACK_GIT_COMMIT", "unknown")

AVAILABLE_DATASETS = {
    "breast_cancer": "breast_cancer.csv",
    "iris": "iris.csv",
    "wine": "wine.csv",
    "digits": "digits.csv"
}

AVAILABLE_MODELS = {
    "Logistic Regression": LogisticRegression,
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "KNN": KNeighborsClassifier,
    "SVM": SVC,
    "Gradient Boosting": GradientBoostingClassifier
}


# --------------------------------------------------
# HYPERPARAMETERS PAR DEFAUT
# --------------------------------------------------

DEFAULT_PARAMETERS = {
    "Logistic Regression": {
        "C": 1.0,
        "max_iter": 1000
    },
    "Decision Tree": {
        "max_depth": 5
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 5
    },
    "KNN": {
        "n_neighbors": 5
    },
    "SVM": {
        "C": 1.0,
        "kernel": "rbf"
    },
    "Gradient Boosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3
    }
}


# --------------------------------------------------
# CREATION DU MODELE
# --------------------------------------------------

def create_model(model_name, parameters):

    if model_name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Modèle non disponible : {model_name}"
        )

    model_class = AVAILABLE_MODELS[model_name]
    model = model_class(**parameters)

    # Standardisation nécessaire pour ces algorithmes
    if model_name in [
        "Logistic Regression",
        "KNN",
        "SVM"
    ]:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

    return model


# --------------------------------------------------
# ENTRAINEMENT
# --------------------------------------------------

def train_model(
    n_estimators=100,
    max_depth=5,
    dataset_name="breast_cancer",
    model_name="Random Forest",
    hyperparameters=None
):

    # 1. Vérifier le dataset
    if dataset_name not in AVAILABLE_DATASETS:
        raise ValueError(
            f"Dataset non disponible : {dataset_name}"
        )

    dataset_filename = AVAILABLE_DATASETS[dataset_name]

    dataset_path = DATASETS_DIR / dataset_filename
    dvc_file_path = Path(str(dataset_path) + ".dvc")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {dataset_path}"
        )

    if not dvc_file_path.exists():
        raise FileNotFoundError(
            f"Fichier DVC introuvable : {dvc_file_path}"
        )

    # 2. Lire le hash DVC
    dvc_metadata = yaml.safe_load(
        dvc_file_path.read_text(encoding="utf-8")
    )

    outputs = dvc_metadata.get("outs", [])

    if not outputs or "md5" not in outputs[0]:
        raise ValueError("Hash DVC introuvable.")

    dataset_hash = outputs[0]["md5"]

    # 3. Charger les données
    data = pd.read_csv(dataset_path)

    if "target" not in data.columns:
        raise ValueError(
            "La colonne 'target' est absente du dataset."
        )

    X = data.drop(columns=["target"])
    y = data["target"]

    if X.empty or y.nunique() < 2:
        raise ValueError(
            "Le dataset doit contenir des variables "
            "et au moins deux classes."
        )

    if not all(pd.api.types.is_numeric_dtype(X[col]) for col in X.columns):
        raise ValueError(
            "Ce prototype accepte uniquement des variables numériques."
        )

    if X.isnull().any().any() or y.isnull().any():
        raise ValueError(
            "Le dataset contient des valeurs manquantes."
        )

    # 4. Préparer les hyperparamètres
    parameters = DEFAULT_PARAMETERS.get(model_name)

    if parameters is None:
        raise ValueError(
            f"Modèle non disponible : {model_name}"
        )

    parameters = parameters.copy()

    if hyperparameters:
        parameters.update(hyperparameters)

    # Compatibilité avec l'ancienne API
    if model_name == "Random Forest":
        parameters["n_estimators"] = n_estimators
        parameters["max_depth"] = max_depth

    # 5. Séparer les données
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 6. Créer le modèle
    model = create_model(model_name, parameters)

    # 7. Entraîner
    model.fit(X_train, y_train)

    # 8. Prédire
    predictions = model.predict(X_test)

    # 9. Calculer les métriques
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    # 10. Enregistrer dans MLflow
    safe_run_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        f"{model_name}_{dataset_name}"
    )

    with mlflow.start_run(run_name=safe_run_name):

        mlflow.log_param("model", model_name)
        mlflow.log_param("dataset", dataset_filename)
        mlflow.log_param("dataset_name", dataset_name)
        mlflow.log_param("dataset_dvc_hash", dataset_hash)
        mlflow.log_param("git_commit", GIT_COMMIT)

        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("n_classes", int(y.nunique()))

        mlflow.log_params(parameters)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        # 11. Sauvegarder le modèle
        with tempfile.TemporaryDirectory() as temp_dir:

            model_path = os.path.join(
                temp_dir,
                "model.joblib"
            )

            joblib.dump(model, model_path)

            mlflow.log_artifact(
                model_path,
                artifact_path="models"
            )

    return accuracy, precision, recall
