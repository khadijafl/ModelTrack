
import streamlit as st
import pandas as pd
import plotly.express as px
import httpx
import os

API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)


def show_comparison():

    st.title("📊 Comparaison des expériences")

    st.write(
        "Compare les performances des modèles "
        "enregistrés dans MLflow."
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
            st.warning("Aucune expérience disponible.")
            return

        # 2. Récupérer les Runs
        runs_response = httpx.get(
            f"{API_URL}/api/experiments/"
            f"{experiment['experiment_id']}/runs",
            timeout=30.0
        )
        runs_response.raise_for_status()

        runs = runs_response.json()

        if len(runs) < 2:
            st.info(
                "Il faut au moins deux entraînements "
                "pour effectuer une comparaison."
            )
            return

        # 3. Préparer les identifiants et les noms des Runs
        run_options = {}

        for run in runs:

            run_id = run["run_id"]
            accuracy = run["metrics"].get("accuracy")

            label = f"RandomForest | {run_id[:8]}"

            if accuracy is not None:
                label += f" | Accuracy: {accuracy:.2%}"

            run_options[label] = run_id

        st.subheader("Sélection des entraînements")

        selected_labels = st.multiselect(
            "Choisir les entraînements à comparer",
            options=list(run_options.keys()),
            default=list(run_options.keys())[:2]
        )

        if len(selected_labels) < 2:
            st.warning(
                "Sélectionne au moins deux entraînements."
            )
            return

        selected_ids = [
            run_options[label]
            for label in selected_labels
        ]

        # 4. Appeler l'endpoint de comparaison FastAPI
        comparison_response = httpx.get(
            f"{API_URL}/api/experiments/compare",
            params={
                "run_ids": ",".join(selected_ids)
            },
            timeout=30.0
        )

        comparison_response.raise_for_status()

        comparison_results = comparison_response.json()

        # 5. Construire le tableau comparatif
        comparison_data = []

        for run in comparison_results:

            run_id = run["run_id"]

            comparison_data.append({
                "Run": f"RandomForest | {run_id[:8]}",
                "ID": run_id[:8],
                "Statut": run["status"],
                "n_estimators": run["params"].get(
                    "n_estimators", "-"
                ),
                "max_depth": run["params"].get(
                    "max_depth", "-"
                ),
                "Accuracy": run["metrics"].get("accuracy"),
                "Precision": run["metrics"].get("precision"),
                "Recall": run["metrics"].get("recall")
            })

        df = pd.DataFrame(comparison_data)

        st.divider()

        st.subheader("Tableau comparatif")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # 6. Visualisation des performances
        st.divider()

        st.subheader("Visualisation des performances")

        metric = st.selectbox(
            "Choisir une métrique",
            ["Accuracy", "Precision", "Recall"]
        )

        fig = px.bar(
            df,
            x="Run",
            y=metric,
            color="Run",
            text=metric,
            title=f"Comparaison des modèles selon {metric}"
        )

        fig.update_layout(
            yaxis_title=metric,
            xaxis_title="Entraînements",
            yaxis_tickformat=".0%"
        )

        fig.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # 7. Identifier le meilleur Run
        valid_runs = df.dropna(subset=[metric])

        if not valid_runs.empty:

            best_run = valid_runs.loc[
                valid_runs[metric].idxmax()
            ]

            st.divider()

            st.subheader("Meilleur entraînement")

            st.success(
                f"{best_run['Run']} : "
                f"{best_run[metric]:.2%} en {metric}"
            )

            st.caption(
                "Le meilleur entraînement est déterminé "
                "selon la métrique sélectionnée."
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
