
from fastapi import APIRouter, HTTPException
from mlflow.tracking import MlflowClient
from app.config import MLFLOW_TRACKING_URI
import mlflow
from pydantic import BaseModel, Field
from models.training import train_model
import mlflow

from pydantic import BaseModel, Field
from models.training import train_model

router = APIRouter(
    prefix="/api/experiments",
    tags=["Experiments"]
)

client = MlflowClient(
    tracking_uri=MLFLOW_TRACKING_URI
)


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
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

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
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    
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

# Route indépendante pour les entraînements
training_router = APIRouter(
    prefix="/api",
    tags=["Training"]
)


class TrainingRequest(BaseModel):
    n_estimators: int = Field(default=100, ge=1, le=1000)
    max_depth: int = Field(default=5, ge=1, le=100)


@training_router.post("/train")
def start_training(request: TrainingRequest):
    try:
        # Utiliser la même base MLflow que Streamlit
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        mlflow.set_experiment("ModelTrack Experiments")

        # Lancer l'entraînement existant
        accuracy, precision, recall = train_model(
            n_estimators=request.n_estimators,
            max_depth=request.max_depth
        )

        # Récupérer le Run créé dans MLflow
        experiment = client.get_experiment_by_name(
            "ModelTrack Experiments"
        )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )

        return {
            "message": "Entraînement terminé avec succès",
            "run_id": runs[0].info.run_id,
            "model": "RandomForest",
            "parameters": {
                "n_estimators": request.n_estimators,
                "max_depth": request.max_depth
            },
            "metrics": {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# Route indépendante pour les entraînements
training_router = APIRouter(
    prefix="/api",
    tags=["Training"]
)


class TrainingRequest(BaseModel):
    n_estimators: int = Field(default=100, ge=1, le=1000)
    max_depth: int = Field(default=5, ge=1, le=100)


@training_router.post("/train")
def start_training(request: TrainingRequest):
    try:
        # Utiliser la même base MLflow que Streamlit
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        mlflow.set_experiment("ModelTrack Experiments")

        # Lancer l'entraînement existant
        accuracy, precision, recall = train_model(
            n_estimators=request.n_estimators,
            max_depth=request.max_depth
        )

        # Récupérer le Run créé dans MLflow
        experiment = client.get_experiment_by_name(
            "ModelTrack Experiments"
        )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )

        return {
            "message": "Entraînement terminé avec succès",
            "run_id": runs[0].info.run_id,
            "model": "RandomForest",
            "parameters": {
                "n_estimators": request.n_estimators,
                "max_depth": request.max_depth
            },
            "metrics": {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )