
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

    st.title("Comparaison des expériences")

    st.caption(
        "Analyse comparative des modèles de Machine Learning "
        "à partir des expériences enregistrées dans MLflow."
    )

    st.divider()

    try:
        # 1. Récupération des expériences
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

        # 2. Récupération des Runs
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

        # 3. Préparation des Runs
        run_options = {}

        for run in runs:

            run_id = run["run_id"]
            params = run.get("params", {})
            metrics = run.get("metrics", {})

            model = params.get("model", "Modèle inconnu")
            dataset = params.get(
                "dataset_name",
                params.get("dataset", "Dataset inconnu")
            )

            accuracy = metrics.get("accuracy")

            label = (
                f"{model} | {dataset} | {run_id[:8]}"
            )

            if accuracy is not None:
                label += f" | Accuracy: {accuracy:.2%}"

            run_options[label] = run_id

        # 4. Sélection des entraînements
        st.subheader("Sélection des entraînements")

        selected_labels = st.multiselect(
            "Choisir les entraînements à comparer",
            options=list(run_options.keys()),
            default=list(run_options.keys())[:2]
        )

        if len(selected_labels) < 2:
            st.info("Sélectionne au moins deux entraînements.")
            return

        selected_ids = [
            run_options[label]
            for label in selected_labels
        ]

        # 5. Comparaison via FastAPI
        comparison_response = httpx.get(
            f"{API_URL}/api/experiments/compare",
            params={
                "run_ids": ",".join(selected_ids)
            },
            timeout=30.0
        )

        comparison_response.raise_for_status()

        comparison_results = comparison_response.json()

        if not comparison_results:
            st.warning("Aucun résultat de comparaison disponible.")
            return

        # 6. Construction du tableau
        comparison_data = []

        for run in comparison_results:

            params = run.get("params", {})
            metrics = run.get("metrics", {})
            run_id = run["run_id"]

            model = params.get("model", "Inconnu")
            dataset = params.get(
                "dataset_name",
                params.get("dataset", "Inconnu")
            )

            comparison_data.append({
                "Modèle": model,
                "Dataset": dataset,
                "Run ID": run_id[:8],
                "Statut": run.get("status", "Inconnu"),
                "Accuracy": metrics.get("accuracy"),
                "Precision": metrics.get("precision"),
                "Recall": metrics.get("recall"),
                "Paramètres": ", ".join(
                    f"{key}={value}"
                    for key, value in params.items()
                    if key not in [
                        "model",
                        "dataset",
                        "dataset_name",
                        "dataset_dvc_hash",
                        "git_commit",
                        "random_state",
                        "test_size",
                        "n_classes"
                    ]
                )
            })

        df = pd.DataFrame(comparison_data)

        st.divider()
        st.subheader("Tableau comparatif")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # 7. Visualisation des performances
        st.divider()
        st.subheader("Visualisation des performances")

        metric_labels = {
            "Accuracy": "accuracy",
            "Precision": "precision",
            "Recall": "recall"
        }

        selected_metric = st.selectbox(
            "Choisir une métrique",
            list(metric_labels.keys())
        )

        metric_column = metric_labels[selected_metric]

        chart_df = df.dropna(
            subset=[selected_metric]
        ).copy()

        if not chart_df.empty:

            chart_df["Entraînement"] = (
                chart_df["Modèle"]
                + " | "
                + chart_df["Dataset"]
                + " | "
                + chart_df["Run ID"]
            )

            fig = px.bar(
                chart_df,
                x="Entraînement",
                y=selected_metric,
                color="Modèle",
                text=selected_metric,
                title=f"Comparaison selon {selected_metric}"
            )

            fig.update_layout(
                yaxis_title=selected_metric,
                xaxis_title="Entraînements",
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1.05],
                showlegend=True
            )

            fig.update_traces(
                texttemplate="%{text:.2%}",
                textposition="outside"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.info("Aucune métrique disponible pour ce graphique.")

        # 8. Meilleur entraînement
        valid_runs = df.dropna(
            subset=[selected_metric]
        )

        if not valid_runs.empty:

            best_run = valid_runs.loc[
                valid_runs[selected_metric].idxmax()
            ]

            st.divider()
            st.subheader("Meilleur entraînement")

            st.success(
                f"{best_run['Modèle']} sur "
                f"{best_run['Dataset']} : "
                f"{best_run[selected_metric]:.2%} "
                f"en {selected_metric}"
            )

            st.caption(
                "Le classement est calculé selon la métrique sélectionnée."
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
        st.error(f"Erreur dans les données de comparaison : {e}")
