import mlflow
import joblib
import tempfile
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score
)


def train_model(n_estimators=100, max_depth=5):

    # 1. Charger le dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # 2. Séparer les données
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 3. Créer le modèle
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )

    # 4. Entraîner le modèle
    model.fit(X_train, y_train)

    # 5. Faire les prédictions
    predictions = model.predict(X_test)

    # 6. Calculer les métriques
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)

    # 7. Enregistrer l'expérience dans MLflow
    with mlflow.start_run(run_name="RandomForest"):

        mlflow.log_param("model", "RandomForest")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

        # 8. Sauvegarder le modèle avec Joblib
        with tempfile.TemporaryDirectory() as temp_dir:

            model_path = os.path.join(
                temp_dir,
                "random_forest_model.joblib"
            )

            joblib.dump(model, model_path)

            # Enregistrer le fichier comme artefact MLflow
            mlflow.log_artifact(
                model_path,
                artifact_path="models"
            )

    return accuracy, precision, recall
