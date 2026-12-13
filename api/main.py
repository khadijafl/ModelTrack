
from fastapi import FastAPI

from api.routes.experiments import (
    router as experiments_router,
    training_router
)

app = FastAPI(
    title="ModelTrack API",
    description=(
        "API REST pour la gestion des expériences "
        "et la traçabilité des modèles de Machine Learning."
    ),
    version="1.0.0"
)

# Enregistrement des routes
app.include_router(experiments_router)
app.include_router(training_router)


@app.get("/")
def home():
    return {
        "message": "Bienvenue sur ModelTrack API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ModelTrack API"
    }
