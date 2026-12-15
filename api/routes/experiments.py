
from typing import Literal

from fastapi import APIRouter, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
import mlflow

from app.config import MLFLOW_TRACKING_URI
from models.training import train_model
from api.config import AVAILABLE_DATASETS, AVAILABLE_MODELS
from pydantic import BaseModel, Field, field_validator

router = APIRouter(
    prefix="/api/experiments",
    tags=["Experiments"]
)

training_router = APIRouter(
    prefix="/api",
    tags=["Training"]
)

client = MlflowClient(
    tracking_uri=MLFLOW_TRACKING_URI
)


# --------------------------------------------------
# MODELE DE REQUETE
# --------------------------------------------------


from api.config import AVAILABLE_DATASETS, AVAILABLE_MODELS


class TrainingRequest(BaseModel):

    dataset_name: str = "breast_cancer"
    model_name: str = "Random Forest"

    n_estimators: int = Field(default=100, ge=1, le=1000)
    max_depth: int = Field(default=5, ge=1, le=100)

    hyperparameters: dict[str, int | float | str] = Field(
        default_factory=dict
    )

    @field_validator("dataset_name")
    @classmethod
    def validate_dataset(cls, value):
        if value not in AVAILABLE_DATASETS:
            raise ValueError(f"Dataset non disponible : {value}")
        return value

    @field_validator("model_name")
    @classmethod
    def validate_model(cls, value):
        if value not in AVAILABLE_MODELS:
            raise ValueError(f"Modèle non disponible : {value}")
        return value


# --------------------------------------------------
# LISTE DES EXPERIENCES
# --------------------------------------------------

@router.get("/")
def get_experiments():

    try:
        experiments = client.search_experiments()

        return [
            {
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "lifecycle_stage": exp.lifecycle_stage
            }
            for exp in experiments
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# RUNS D'UNE EXPERIENCE
# --------------------------------------------------

@router.get("/{experiment_id}/runs")
def get_experiment_runs(experiment_id: str):

    try:
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            order_by=["start_time DESC"]
        )

        return [
            {
                "run_id": run.info.run_id,
                "experiment_id": run.info.experiment_id,
                "status": run.info.status,
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
                "params": run.data.params,
                "metrics": run.data.metrics
            }
            for run in runs
        ]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# DETAILS D'UN RUN
# --------------------------------------------------

@router.get("/runs/{run_id}")
def get_run_details(run_id: str):

    try:
        run = client.get_run(run_id)

        return {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
            "params": run.data.params,
            "metrics": run.data.metrics,
            "tags": run.data.tags,
            "artifacts": [
                artifact.path
                for artifact in client.list_artifacts(run_id)
            ]
        }

    except Exception:
        raise HTTPException(
            status_code=404,
            detail="Run introuvable"
        )


# --------------------------------------------------
# COMPARAISON DES RUNS
# --------------------------------------------------

@router.get("/compare")
def compare_runs(run_ids: str):

    try:
        ids = [
            run_id.strip()
            for run_id in run_ids.split(",")
            if run_id.strip()
        ]

        if len(ids) < 2:
            raise HTTPException(
                status_code=400,
                detail="Au moins deux Run IDs sont nécessaires."
            )

        results = []

        for run_id in ids:
            run = client.get_run(run_id)

            results.append({
                "run_id": run.info.run_id,
                "status": run.info.status,
                "params": run.data.params,
                "metrics": run.data.metrics
            })

        return results

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=404,
            detail="Un ou plusieurs Runs sont introuvables."
        )


# --------------------------------------------------
# LANCEMENT D'UN ENTRAINEMENT
# --------------------------------------------------

@training_router.post("/train")
def start_training(request: TrainingRequest):

    try:

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("ModelTrack Experiments")

        parameters = request.hyperparameters.copy()

        # Compatibilité avec les anciens paramètres Random Forest
        n_estimators = parameters.get(
            "n_estimators",
            request.n_estimators
        )

        max_depth = parameters.get(
            "max_depth",
            request.max_depth
        )

        # Entraînement dynamique
        accuracy, precision, recall = train_model(
            dataset_name=request.dataset_name,
            model_name=request.model_name,
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            hyperparameters=parameters
        )

        # Récupérer le dernier Run enregistré
        experiment = client.get_experiment_by_name(
            "ModelTrack Experiments"
        )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )

        if not runs:
            raise HTTPException(
                status_code=500,
                detail="Aucune exécution MLflow trouvée."
            )

        return {
            "message": "Entraînement terminé avec succès",
            "run_id": runs[0].info.run_id,
            "model": request.model_name,
            "dataset": request.dataset_name,
            "parameters": parameters,
            "metrics": {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall
            }
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
