
import os

import httpx
import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)

MLFLOW_URL = os.getenv(
    "MLFLOW_TRACKING_URI_UI",
    "http://localhost:5000"
)

EXPERIMENT_NAME = "ModelTrack Experiments"


# ============================================================
# STYLE
# ============================================================

def history_styles():

    st.markdown("""
    <style>

    .history-description {
        color: #64748b;
        font-size: 14px;
        margin-top: -10px;
        margin-bottom: 22px;
    }

    .history-section {
        color: #172b4d;
        font-size: 19px;
        font-weight: 700;
        margin-top: 24px;
        margin-bottom: 5px;
    }

    .history-subtitle {
        color: #8290a5;
        font-size: 13px;
        margin-bottom: 15px;
    }

    .history-run-id {
        color: #64748b;
        font-size: 12px;
        word-break: break-all;
    }

    .history-info {
        background: #f5f8fc;
        border: 1px solid #e2e8f0;
        border-radius: 9px;
        padding: 14px;
        margin-bottom: 12px;
    }

    .history-info-label {
        color: #64748b;
        font-size: 12px;
        margin-bottom: 5px;
    }

    .history-info-value {
        color: #172b4d;
        font-size: 15px;
        font-weight: 600;
        word-break: break-word;
    }

    </style>
    """, unsafe_allow_html=True)


# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

def format_percentage(value):

    try:
        if value is None:
            return "—"

        return f"{float(value):.2%}"

    except (ValueError, TypeError):
        return "—"


def format_date(timestamp):

    if timestamp is None:
        return "—"

    try:
        return pd.to_datetime(
            timestamp,
            unit="ms"
        ).strftime("%d/%m/%Y %H:%M:%S")

    except (ValueError, TypeError, OverflowError):
        return "—"


def get_run_status(run):

    return str(run.get("status", "UNKNOWN")).upper()


def get_model(params):

    return params.get("model", "Non spécifié")


def get_dataset(params):

    return params.get(
        "dataset_name",
        params.get("dataset", "Non spécifié")
    )


def get_accuracy(run):

    try:
        value = run.get("metrics", {}).get("accuracy")

        if value is None:
            return None

        return float(value)

    except (ValueError, TypeError):
        return None


# ============================================================
# RÉCUPÉRATION DES DONNÉES
# ============================================================

def load_history_data():

    response = httpx.get(
        f"{API_URL}/api/experiments/",
        timeout=10.0
    )

    response.raise_for_status()

    experiments = response.json()

    experiment = next(
        (
            exp for exp in experiments
            if exp.get("name") == EXPERIMENT_NAME
        ),
        None
    )

    if experiment is None:
        return None, []

    experiment_id = experiment["experiment_id"]

    runs_response = httpx.get(
        f"{API_URL}/api/experiments/"
        f"{experiment_id}/runs",
        timeout=30.0
    )

    runs_response.raise_for_status()

    runs = runs_response.json()

    return experiment, runs


def load_run_details(run_id):

    response = httpx.get(
        f"{API_URL}/api/experiments/runs/{run_id}",
        timeout=15.0
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# CONSTRUCTION DU TABLEAU
# ============================================================

def build_history_dataframe(runs):

    rows = []

    for run in runs:

        params = run.get("params", {})
        metrics = run.get("metrics", {})

        rows.append({
            "Run ID": run.get("run_id", "—"),
            "Date": format_date(run.get("start_time")),
            "Modèle": get_model(params),
            "Dataset": get_dataset(params),
            "Statut": get_run_status(run),
            "Accuracy": get_accuracy(run),
            "Precision": metrics.get("precision"),
            "Recall": metrics.get("recall")
        })

    history = pd.DataFrame(rows)

    if not history.empty:
        history = history.sort_values(
            by="Date",
            ascending=False
        )

    return history


# ============================================================
# CARTES KPI
# ============================================================

def render_history_kpis(runs):

    total_runs = len(runs)

    successful_runs = sum(
        1 for run in runs
        if get_run_status(run) == "FINISHED"
    )

    success_rate = (
        successful_runs / total_runs * 100
        if total_runs > 0 else 0
    )

    accuracies = [
        get_accuracy(run)
        for run in runs
        if get_accuracy(run) is not None
    ]

    best_accuracy = (
        max(accuracies) if accuracies else None
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="NOMBRE TOTAL D'ENTRAÎNEMENTS",
            value=total_runs,
            help="Nombre total d'exécutions enregistrées dans MLflow."
        )

    with col2:
        st.metric(
            label="TAUX DE RÉUSSITE",
            value=f"{success_rate:.1f}%",
            help="Pourcentage des exécutions terminées avec succès."
        )

    with col3:
        st.metric(
            label="MEILLEURE ACCURACY",
            value=format_percentage(best_accuracy),
            help="Meilleure accuracy parmi les entraînements enregistrés."
        )


# ============================================================
# FILTRES
# ============================================================

def filter_history(history):

    st.markdown(
        '<div class="history-section">Rechercher et filtrer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="history-subtitle">'
        'Retrouvez rapidement une exécution selon ses caractéristiques.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

    with col1:
        search = st.text_input(
            "Recherche",
            placeholder="Rechercher un modèle, dataset ou Run ID..."
        )

    with col2:
        models = ["Tous"] + sorted(
            history["Modèle"].dropna().unique().tolist()
        )

        selected_model = st.selectbox(
            "Modèle",
            models
        )

    with col3:
        datasets = ["Tous"] + sorted(
            history["Dataset"].dropna().unique().tolist()
        )

        selected_dataset = st.selectbox(
            "Dataset",
            datasets
        )

    with col4:
        statuses = ["Tous"] + sorted(
            history["Statut"].dropna().unique().tolist()
        )

        selected_status = st.selectbox(
            "Statut",
            statuses
        )

    filtered = history.copy()

    if search:
        mask = (
            filtered["Run ID"].astype(str).str.contains(
                search, case=False, na=False
            )
            |
            filtered["Modèle"].astype(str).str.contains(
                search, case=False, na=False
            )
            |
            filtered["Dataset"].astype(str).str.contains(
                search, case=False, na=False
            )
        )

        filtered = filtered[mask]

    if selected_model != "Tous":
        filtered = filtered[
            filtered["Modèle"] == selected_model
        ]

    if selected_dataset != "Tous":
        filtered = filtered[
            filtered["Dataset"] == selected_dataset
        ]

    if selected_status != "Tous":
        filtered = filtered[
            filtered["Statut"] == selected_status
        ]

    return filtered


# ============================================================
# TABLEAU HISTORIQUE
# ============================================================

def render_history_table(history):

    st.markdown(
        '<div class="history-section">Entraînements enregistrés</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="history-subtitle">'
        'Consultez les résultats et le statut de chaque exécution.'
        '</div>',
        unsafe_allow_html=True
    )

    if history.empty:
        st.info(
            "Aucun entraînement ne correspond aux filtres sélectionnés."
        )
        return

    display_data = history.copy()

    display_data["Accuracy"] = display_data["Accuracy"].apply(
        format_percentage
    )

    display_data["Precision"] = display_data["Precision"].apply(
        format_percentage
    )

    display_data["Recall"] = display_data["Recall"].apply(
        format_percentage
    )

    # Hauteur dynamique selon le nombre de lignes
    table_height = min(
        max(38 + len(display_data) * 35, 110),
        450
    )

    st.dataframe(
        display_data[
            [
                "Date",
                "Modèle",
                "Dataset",
                "Statut",
                "Accuracy",
                "Precision",
                "Recall"
            ]
        ],
        use_container_width=True,
        hide_index=True,
        height=table_height
    )

    st.caption(
        f"{len(history)} exécution(s) affichée(s)"
    )


# ============================================================
# DÉTAILS D'UNE EXÉCUTION
# ============================================================

def render_run_details(run, experiment_id):

    params = run.get("params", {})
    metrics = run.get("metrics", {})

    st.markdown(
        '<div class="history-section">Détails de l’exécution</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="history-subtitle">'
        'Performances, paramètres et informations de traçabilité.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Accuracy",
            format_percentage(metrics.get("accuracy"))
        )

    with col2:
        st.metric(
            "Precision",
            format_percentage(metrics.get("precision"))
        )

    with col3:
        st.metric(
            "Recall",
            format_percentage(metrics.get("recall"))
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Informations générales**")

        st.write(f"**Modèle :** {get_model(params)}")
        st.write(f"**Dataset :** {get_dataset(params)}")
        st.write(f"**Statut :** {get_run_status(run)}")

        st.write(
            f"**Date :** {format_date(run.get('start_time'))}"
        )

    with col2:

        st.markdown("**Traçabilité et reproductibilité**")

        dvc_hash = params.get(
            "dataset_dvc_hash",
            params.get("dvc_hash", "Non disponible")
        )

        git_commit = params.get(
            "git_commit",
            "Non disponible"
        )

        st.write("**Hash DVC du dataset :**")
        st.code(str(dvc_hash))

        st.write("**Commit Git :**")
        st.code(str(git_commit))

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        with st.expander(
            "Paramètres et hyperparamètres",
            expanded=True
        ):

            excluded_params = {
                "model",
                "dataset",
                "dataset_name",
                "dataset_dvc_hash",
                "dvc_hash",
                "git_commit"
            }

            hyperparameters = {
                key: value
                for key, value in params.items()
                if key not in excluded_params
            }

            if hyperparameters:
                st.json(hyperparameters)
            else:
                st.info(
                    "Aucun hyperparamètre supplémentaire enregistré."
                )

    with col2:

        with st.expander(
            "Toutes les métriques",
            expanded=True
        ):

            if metrics:
                formatted_metrics = {
                    key: format_percentage(value)
                    for key, value in metrics.items()
                }

                st.json(formatted_metrics)

            else:
                st.info("Aucune métrique disponible.")

    run_id = run.get("run_id")

    st.markdown("**Identifiant de l'exécution**")
    st.code(str(run_id))

    mlflow_link = (
        f"{MLFLOW_URL}/#/experiments/"
        f"{experiment_id}/runs/{run_id}"
    )

    st.link_button(
        "Consulter cette exécution dans MLflow",
        mlflow_link,
        use_container_width=False
    )


# ============================================================
# PAGE PRINCIPALE
# ============================================================

def show_history():

    history_styles()

    st.title("Historique des expériences")

    st.markdown(
        '<div class="history-description">'
        'Consultez, recherchez et analysez les entraînements '
        'enregistrés dans MLflow.'
        '</div>',
        unsafe_allow_html=True
    )

    try:

        # Récupération des données
        experiment, runs = load_history_data()

        if experiment is None:
            st.info(
                "Aucune expérience ModelTrack n'a encore été créée."
            )
            return

        if not runs:
            st.info(
                "Aucun entraînement enregistré pour le moment."
            )
            return

        # Indicateurs KPI
        render_history_kpis(runs)

        st.divider()

        # Construction du tableau
        history = build_history_dataframe(runs)

        # Recherche et filtres
        filtered_history = filter_history(history)

        st.divider()

        # Tableau historique
        render_history_table(filtered_history)

        st.divider()

        # Consultation d'une exécution
        st.markdown(
            '<div class="history-section">Consulter une exécution</div>',
            unsafe_allow_html=True
        )

        if filtered_history.empty:
            st.info(
                "Aucune exécution disponible pour afficher ses détails."
            )
            return

        run_options = filtered_history["Run ID"].tolist()

        run_lookup = {
            run.get("run_id"): run
            for run in runs
        }

        selected_run_id = st.selectbox(
            "Sélectionner une exécution",
            run_options,
            format_func=lambda run_id: (
                f"{get_model(run_lookup.get(run_id, {}).get('params', {}))}"
                f" | "
                f"{get_dataset(run_lookup.get(run_id, {}).get('params', {}))}"
                f" | {str(run_id)[:8]}"
            )
        )

        if selected_run_id:

            with st.spinner(
                "Chargement des détails de l'exécution..."
            ):

                run_details = load_run_details(selected_run_id)

            render_run_details(
                run_details,
                experiment["experiment_id"]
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

        st.error(
            f"Erreur lors de la lecture des données : {e}"
        )
