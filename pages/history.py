
import streamlit as st
import pandas as pd
import httpx
import os

API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)


def show_history():

    st.title("Historique des expériences")

    st.write(
        "Consulte les entraînements enregistrés "
        "et leurs performances dans MLflow."
    )

    st.divider()

    try:
        # 1. Récupérer les expériences depuis FastAPI
        response = httpx.get(
            f"{API_URL}/api/experiments/",
            timeout=10.0
        )
        response.raise_for_status()

        experiments = response.json()

        experiment = next(
            (
                exp for exp in experiments
                if exp["name"] == "ModelTrack Experiments"
            ),
            None
        )

        if experiment is None:
            st.info("Aucune expérience n'a encore été créée.")
            return

        # 2. Récupérer les Runs de l'expérience
        runs_response = httpx.get(
            f"{API_URL}/api/experiments/"
            f"{experiment['experiment_id']}/runs",
            timeout=30.0
        )
        runs_response.raise_for_status()

        runs = runs_response.json()

        if not runs:
            st.info(
                "Aucun entraînement enregistré pour le moment."
            )
            return

        # 3. Construire le tableau d'historique
        history_data = []

        for run in runs:

            params = run.get("params", {})
            metrics = run.get("metrics", {})

            history_data.append({
                "Run ID": run.get("run_id", "-"),
                "Statut": run.get("status", "-"),
                "Date": run.get("start_time"),
                "Modèle": params.get("model", "-"),
                "Dataset": params.get(
                    "dataset_name",
                    params.get("dataset", "-")
                ),
                "Nombre d'arbres": params.get(
                    "n_estimators", "—"
                ),
                "Profondeur maximale": params.get(
                    "max_depth", "—"
                ),
                "Accuracy": metrics.get("accuracy"),
                "Precision": metrics.get("precision"),
                "Recall": metrics.get("recall")
            })

        history = pd.DataFrame(history_data)

        # 4. Formater les dates
        history["Date"] = pd.to_datetime(
            history["Date"],
            unit="ms",
            errors="coerce"
        ).dt.strftime("%d/%m/%Y %H:%M:%S")

        # 5. Formater les métriques en pourcentage
        for col in ["Accuracy", "Precision", "Recall"]:
            history[col] = history[col].apply(
                lambda x: (
                    f"{float(x):.2%}"
                    if x is not None else "—"
                )
            )

        # 6. Afficher le tableau
        st.subheader("Entraînements enregistrés")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Nombre total d'exécutions",
            len(runs)
        )

        # 7. Consulter les détails d'un Run
        st.subheader("Détails d'une exécution")

        selected_run = st.selectbox(
            "Sélectionner une exécution",
            [run["run_id"] for run in runs]
        )

        if selected_run:

            details_response = httpx.get(
                f"{API_URL}/api/experiments/runs/{selected_run}",
                timeout=15.0
            )
            details_response.raise_for_status()

            run_details = details_response.json()

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Paramètres**")
                st.json(run_details.get("params", {}))

            with col2:
                st.write("**Métriques**")
                st.json(run_details.get("metrics", {}))

            st.caption(
                f"Identifiant : {selected_run}"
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

    except (KeyError, TypeError, ValueError) as e:
        st.error(f"Erreur lors de la lecture des données : {e}")
