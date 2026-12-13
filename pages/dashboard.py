import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st


API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)

EXPERIMENT_NAME = "ModelTrack Experiments"

AVAILABLE_MODELS = 6
AVAILABLE_DATASETS = 4


def load_runs():
    """Récupère les expériences et leurs exécutions depuis MLflow."""

    response = httpx.get(
        f"{API_URL}/api/experiments/",
        timeout=10.0
    )
    response.raise_for_status()

    experiments = response.json()

    experiment = next(
        (
            item for item in experiments
            if item["name"] == EXPERIMENT_NAME
        ),
        None
    )

    if experiment is None:
        return []

    response = httpx.get(
        f"{API_URL}/api/experiments/"
        f"{experiment['experiment_id']}/runs",
        timeout=30.0
    )
    response.raise_for_status()

    return response.json()


def show_dashboard():

    st.markdown("""
    <style>
        .dashboard-header {
            font-size: 30px;
            font-weight: 750;
            color: #17365D;
            margin-bottom: 4px;
        }

        .dashboard-description {
            color: #718096;
            font-size: 14px;
            margin-bottom: 20px;
        }

        div[data-testid="stMetric"] {
            background: white;
            border: 1px solid #E5EAF1;
            border-radius: 12px;
            padding: 18px;
        }

        div[data-testid="stMetricLabel"] {
            color: #64748B;
        }

        div[data-testid="stMetricValue"] {
            color: #17365D;
            font-weight: 700;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="dashboard-header">Vue d’ensemble</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="dashboard-description">'
        'Suivi centralisé des expériences, des modèles et '
        'des performances enregistrées dans MLflow.'
        '</div>',
        unsafe_allow_html=True
    )

    if st.button("Actualiser les données"):
        st.rerun()

    try:
        runs = load_runs()

        if not runs:
            st.info(
                "Aucune expérience disponible. "
                "Lance un premier entraînement pour alimenter "
                "le Dashboard."
            )
            return

        # Préparation des données
        rows = []

        for run in runs:

            params = run.get("params", {})
            metrics = run.get("metrics", {})

            rows.append({
                "Run ID": run.get("run_id", ""),
                "Modèle": params.get("model", "Inconnu"),
                "Dataset": params.get(
                    "dataset_name",
                    params.get("dataset", "Inconnu")
                ),
                "Statut": run.get("status", "Inconnu"),
                "Date": run.get("start_time"),
                "Accuracy": metrics.get("accuracy"),
                "Precision": metrics.get("precision"),
                "Recall": metrics.get("recall")
            })

        df = pd.DataFrame(rows)

        for column in ["Accuracy", "Precision", "Recall"]:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df["Date"] = pd.to_datetime(
            df["Date"],
            unit="ms",
            errors="coerce"
        )

        finished = df[
            df["Statut"].astype(str).str.upper() == "FINISHED"
        ]

        models_used = df["Modèle"].nunique()
        datasets_used = df["Dataset"].nunique()

        best_accuracy = (
            df["Accuracy"].max()
            if df["Accuracy"].notna().any()
            else None
        )

        # Indicateurs principaux
        st.subheader("Indicateurs clés")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(
            "Total des Runs",
            len(df)
        )

        c2.metric(
            "Runs terminés",
            len(finished)
        )

        c3.metric(
            "Algorithmes utilisés",
            models_used,
            help=f"{AVAILABLE_MODELS} algorithmes disponibles"
        )

        c4.metric(
            "Datasets utilisés",
            datasets_used,
            help=f"{AVAILABLE_DATASETS} datasets disponibles"
        )

        c5.metric(
            "Meilleure Accuracy",
            f"{best_accuracy:.2%}"
            if best_accuracy is not None
            else "N/A"
        )

        st.divider()

        # Graphiques
        st.subheader("Analyse des expériences")

        left, right = st.columns(2, gap="large")

        with left:
            st.markdown("#### Répartition par algorithme")

            model_counts = (
                df["Modèle"]
                .value_counts()
                .rename_axis("Modèle")
                .reset_index(name="Nombre de Runs")
            )

            fig_models = px.pie(
                model_counts,
                names="Modèle",
                values="Nombre de Runs",
                hole=0.58
            )

            fig_models.update_layout(
                height=340,
                margin=dict(t=20, b=20, l=10, r=10),
                legend_title_text="Algorithmes"
            )

            st.plotly_chart(
                fig_models,
                use_container_width=True
            )

        with right:
            st.markdown("#### Performances moyennes")

            metric = st.selectbox(
                "Métrique à analyser",
                ["Accuracy", "Precision", "Recall"]
            )

            performance = (
                df.groupby("Modèle")[metric]
                .mean()
                .dropna()
                .reset_index()
            )

            if not performance.empty:

                fig_performance = px.bar(
                    performance,
                    x="Modèle",
                    y=metric,
                    text=metric
                )

                fig_performance.update_traces(
                    texttemplate="%{text:.2%}",
                    textposition="outside"
                )

                fig_performance.update_layout(
                    height=340,
                    yaxis_title=metric,
                    xaxis_title="Algorithme",
                    yaxis_tickformat=".0%",
                    yaxis_range=[0, 1.08],
                    margin=dict(t=20, b=20, l=10, r=10)
                )

                st.plotly_chart(
                    fig_performance,
                    use_container_width=True
                )

            else:
                st.info("Aucune métrique disponible.")

        st.divider()

        # Evolution des entraînements
        st.subheader("Activité des entraînements")

        dated_runs = df.dropna(subset=["Date"]).copy()

        if not dated_runs.empty:

            activity = (
                dated_runs
                .assign(Jour=dated_runs["Date"].dt.date)
                .groupby("Jour")
                .size()
                .reset_index(name="Nombre de Runs")
            )

            fig_activity = px.line(
                activity,
                x="Jour",
                y="Nombre de Runs",
                markers=True
            )

            fig_activity.update_layout(
                height=300,
                xaxis_title="Date",
                yaxis_title="Nombre d'entraînements",
                margin=dict(t=20, b=20, l=10, r=10)
            )

            st.plotly_chart(
                fig_activity,
                use_container_width=True
            )

        st.divider()

        # Meilleure expérience
        st.subheader("Meilleure expérience")

        valid_runs = df.dropna(subset=["Accuracy"])

        if not valid_runs.empty:

            best_run = valid_runs.loc[
                valid_runs["Accuracy"].idxmax()
            ]

            with st.container(border=True):

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Algorithme",
                    best_run["Modèle"]
                )

                col2.metric(
                    "Dataset",
                    best_run["Dataset"]
                )

                col3.metric(
                    "Accuracy",
                    f"{best_run['Accuracy']:.2%}"
                )

                st.caption(
                    f"Run ID : {best_run['Run ID']}"
                )

  

        st.caption(
            "Données récupérées depuis MLflow via l'API ModelTrack."
        )

    except httpx.ConnectError:
        st.error(
            "Impossible de contacter FastAPI. "
            "Vérifie que le service API fonctionne."
        )

    except httpx.HTTPStatusError as error:
        st.error(
            f"Erreur API : {error.response.status_code} - "
            f"{error.response.text}"
        )

    except httpx.RequestError as error:
        st.error(f"Erreur de communication : {error}")

    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Erreur dans les données reçues : {error}")
