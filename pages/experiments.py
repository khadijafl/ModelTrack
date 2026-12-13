
import streamlit as st
import httpx
import os

API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)


def show_experiments():

    st.title("🧪 Expérimentation Machine Learning")

    st.write(
        "Configure et lance un entraînement de modèle "
        "avec suivi automatique par MLflow."
    )

    st.divider()

    n_estimators = st.slider(
        "Nombre d'arbres",
        min_value=10,
        max_value=300,
        value=100
    )

    max_depth = st.slider(
        "Profondeur maximale",
        min_value=1,
        max_value=20,
        value=5
    )

    if st.button("🚀 Lancer l'entraînement"):

        with st.spinner("Entraînement en cours..."):

            try:
                response = httpx.post(
                    f"{API_URL}/api/train",
                    json={
                        "n_estimators": n_estimators,
                        "max_depth": max_depth
                    },
                    timeout=120.0
                )

                response.raise_for_status()

                result = response.json()

                st.success(
                    "Entraînement terminé avec succès !"
                )

                st.write("**Run ID :**", result["run_id"])

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Accuracy",
                    f"{result['metrics']['accuracy']:.2%}"
                )

                col2.metric(
                    "Precision",
                    f"{result['metrics']['precision']:.2%}"
                )

                col3.metric(
                    "Recall",
                    f"{result['metrics']['recall']:.2%}"
                )

            except httpx.ConnectError:
                st.error(
                    "Impossible de contacter FastAPI. "
                    "Vérifie que le serveur fonctionne sur le port 8000."
                )

            except httpx.HTTPStatusError as e:
                st.error(
                    f"Erreur API : {e.response.status_code} - "
                    f"{e.response.text}"
                )

            except httpx.RequestError as e:
                st.error(f"Erreur de communication : {e}")
