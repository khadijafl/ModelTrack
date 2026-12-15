
import os
import textwrap
import httpx
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)

EXPERIMENT_NAME = "ModelTrack Experiments"


# ============================================================
# STYLE CSS
# ============================================================

def comparison_styles():

    st.markdown(
        """
        <style>

        .comparison-header {
            margin-bottom: 25px;
        }

        .comparison-subtitle {
            color: #64748B;
            font-size: 14px;
            margin-top: -10px;
            margin-bottom: 25px;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 18px;
            margin-bottom: 30px;
        }

        .stat-card {
            background: white;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 20px;
            min-height: 135px;
        }

        .stat-icon {
            color: #64748B;
            font-size: 20px;
            margin-bottom: 12px;
        }

        .stat-icon.teal {
            color: #087E8B;
        }

        .stat-label {
            color: #64748B;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }

        .stat-value {
            color: #14243B;
            font-size: 27px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .stat-description {
            color: #94A3B8;
            font-size: 12px;
        }

        .section-title {
            color: #14243B;
            font-size: 18px;
            font-weight: 700;
            margin-top: 28px;
            margin-bottom: 15px;
        }

        .best-run-card {
            background: #F0FAFA;
            border: 1px solid #B9E2E2;
            border-radius: 12px;
            padding: 22px;
            margin-top: 15px;
        }

        .best-run-title {
            color: #087E8B;
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 10px;
        }

        .best-run-model {
            color: #14243B;
            font-size: 21px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .best-run-dataset {
            color: #64748B;
            font-size: 13px;
            margin-bottom: 15px;
        }

        .best-run-metrics {
            display: flex;
            flex-wrap: wrap;
            gap: 25px;
        }

        .best-run-metric-label {
            color: #64748B;
            font-size: 11px;
        }

        .best-run-metric-value {
            color: #14243B;
            font-size: 18px;
            font-weight: 700;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# RÉCUPÉRATION DES DONNÉES
# ============================================================

def load_experiment():

    response = httpx.get(
        f"{API_URL}/api/experiments/",
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    if isinstance(data, dict):
        experiments = data.get(
            "experiments",
            data.get("data", [])
        )
    else:
        experiments = data

    if not isinstance(experiments, list):
        return None

    for experiment in experiments:

        if experiment.get("name") == EXPERIMENT_NAME:
            return experiment

    return None


def load_runs(experiment_id):

    response = httpx.get(
        f"{API_URL}/api/experiments/{experiment_id}/runs",
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if isinstance(data, dict):
        runs = data.get(
            "runs",
            data.get("data", [])
        )
    else:
        runs = data

    return runs if isinstance(runs, list) else []


# ============================================================
# EXTRACTION DES INFORMATIONS
# ============================================================

def extract_metrics(run):

    return run.get("metrics", {}) or {}


def extract_params(run):

    return run.get("params", {}) or {}


def get_run_id(run):

    return str(run.get("run_id", "Inconnu"))


def get_model_name(run):

    params = extract_params(run)

    return params.get(
        "model",
        params.get("model_name", "Modèle inconnu")
    )


def get_dataset_name(run):

    params = extract_params(run)

    dataset = params.get(
        "dataset_name",
        params.get("dataset", "Dataset inconnu")
    )

    dataset = str(dataset)

    if dataset.lower().endswith(".csv"):
        dataset = dataset[:-4]

    return dataset


def get_status(run):

    return str(run.get("status", "UNKNOWN")).upper()


def get_metric_value(run, metric_name):

    metrics = extract_metrics(run)

    value = metrics.get(metric_name, 0)

    try:
        value = float(value)

        if value <= 1:
            value *= 100

        return round(value, 2)

    except (ValueError, TypeError):
        return 0.0


def get_run_label(run):

    return (
        f"{get_model_name(run)} | "
        f"{get_dataset_name(run)} | "
        f"{get_run_id(run)[:8]}"
    )


# ============================================================
# CONSTRUCTION DU TABLEAU COMPARATIF
# ============================================================

def build_comparison_dataframe(runs):

    rows = []

    for run in runs:

        params = extract_params(run)

        hyperparameters = {
            key: value
            for key, value in params.items()
            if key not in [
                "model",
                "model_name",
                "dataset",
                "dataset_name",
                "dataset_dvc_hash",
                "git_commit"
            ]
        }

        rows.append({
            "Modèle": get_model_name(run),
            "Dataset": get_dataset_name(run),
            "Accuracy (%)": get_metric_value(
                run, "accuracy"
            ),
            "Precision (%)": get_metric_value(
                run, "precision"
            ),
            "Recall (%)": get_metric_value(
                run, "recall"
            ),
            "Statut": get_status(run),
            "Run ID": get_run_id(run),
            "Hyperparamètres": ", ".join(
                f"{key}={value}"
                for key, value in hyperparameters.items()
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# CARTES STATISTIQUES
# ============================================================

def render_stat_card(
    label,
    value,
    description,
    icon,
    teal=False
):

    icon_class = (
        "stat-icon teal"
        if teal
        else "stat-icon"
    )

    html = f"""
    <div class="stat-card">
        <div class="{icon_class}">{icon}</div>
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
        <div class="stat-description">{description}</div>
    </div>
    """

    st.markdown(
        html,
        unsafe_allow_html=True
    )


# ============================================================
# TABLEAU COMPARATIF
# ============================================================

def render_comparison_table(df):

    st.markdown(
        '<div class="section-title">Tableau comparatif</div>',
        unsafe_allow_html=True
    )

    if df.empty:
        st.info("Aucune donnée disponible.")
        return

    display_df = df.drop(
        columns=["Hyperparamètres"],
        errors="ignore"
    ).copy()

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# GRAPHIQUE DES PERFORMANCES
# ============================================================

def render_performance_chart(df):

    st.markdown(
        '<div class="section-title">Visualisation des performances</div>',
        unsafe_allow_html=True
    )

    if df.empty:
        st.info("Aucune donnée disponible.")
        return

    metric_options = {
        "Accuracy": "Accuracy (%)",
        "Precision": "Precision (%)",
        "Recall": "Recall (%)"
    }

    selected_metric = st.selectbox(
        "Métrique à comparer",
        list(metric_options.keys()),
        key="comparison_metric"
    )

    metric_column = metric_options[selected_metric]

    chart_df = df.copy()

    chart_df["Entraînement"] = (
        chart_df["Modèle"].astype(str)
        + " - "
        + chart_df["Dataset"].astype(str)
        + " - "
        + chart_df["Run ID"].astype(str).str[:8]
    )

    fig = px.bar(
        chart_df,
        x="Entraînement",
        y=metric_column,
        text=metric_column,
        color=metric_column,
        color_continuous_scale=[
            "#B9E2E2",
            "#087E8B",
            "#14243B"
        ]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        height=430,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(
            color="#14243B",
            family="Arial"
        ),
        xaxis_title="Entraînements",
        yaxis_title=f"{selected_metric} (%)",
        yaxis=dict(
            range=[0, 110]
        ),
        showlegend=False,
        coloraxis_showscale=False,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=100
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# MEILLEUR ENTRAÎNEMENT
# ============================================================


def render_best_run(df):

    st.markdown("### Meilleur entraînement")

    if df.empty:
        st.info("Aucun entraînement disponible.")
        return

    best_run = df.loc[
        df["Accuracy (%)"].idxmax()
    ]

    with st.container(border=True):

        st.caption("MEILLEURE PERFORMANCE")

        st.subheader(
            str(best_run["Modèle"])
        )

        st.write(
            f"Dataset : **{best_run['Dataset']}**"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Accuracy",
                f"{best_run['Accuracy (%)']:.2f}%"
            )

        with col2:
            st.metric(
                "Precision",
                f"{best_run['Precision (%)']:.2f}%"
            )

        with col3:
            st.metric(
                "Recall",
                f"{best_run['Recall (%)']:.2f}%"
            )

        st.divider()

        st.caption(
            f"Run ID : {best_run['Run ID']}"
        )


# ============================================================
# DÉTAILS DES ENTRAÎNEMENTS
# ============================================================

def render_run_details(selected_runs):

    with st.expander(
        "Consulter les détails des entraînements"
    ):

        for run in selected_runs:

            st.markdown(
                f"**{get_model_name(run)} — "
                f"{get_dataset_name(run)}**"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.write("**Run ID :**")
                st.code(get_run_id(run))

                st.write("**Statut :**")
                st.write(get_status(run))

            with col2:
                st.write("**Accuracy :**")
                st.write(
                    f"{get_metric_value(run, 'accuracy'):.2f}%"
                )

                st.write("**Precision :**")
                st.write(
                    f"{get_metric_value(run, 'precision'):.2f}%"
                )

                st.write("**Recall :**")
                st.write(
                    f"{get_metric_value(run, 'recall'):.2f}%"
                )

            st.write("**Paramètres :**")
            st.json(extract_params(run))

            st.divider()


# ============================================================
# PAGE PRINCIPALE
# ============================================================

def show_comparison():

    comparison_styles()

    st.title("Comparaison des expériences")

    st.markdown(
        """
        <div class="comparison-subtitle">
            Comparez les performances de vos modèles de
            Machine Learning à partir des expériences
            enregistrées dans MLflow.
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # RÉCUPÉRATION DE L'EXPÉRIENCE
    # --------------------------------------------------------

    try:

        experiment = load_experiment()

        if not experiment:

            st.warning(
                "L'expérience ModelTrack Experiments "
                "n'a pas été trouvée."
            )
            return

        experiment_id = experiment.get("experiment_id")

        if experiment_id is None:
            experiment_id = experiment.get("id")

        if experiment_id is None:

            st.error(
                "Impossible de récupérer l'identifiant "
                "de l'expérience."
            )
            return

        runs = load_runs(experiment_id)

    except httpx.HTTPError as error:

        st.error(
            f"Erreur lors de la communication avec l'API : {error}"
        )
        return

    except Exception as error:

        st.error(
            f"Une erreur est survenue : {error}"
        )
        return

    # --------------------------------------------------------
    # FILTRAGE DES ENTRAÎNEMENTS TERMINÉS
    # --------------------------------------------------------

    completed_runs = [
        run
        for run in runs
        if get_status(run) == "FINISHED"
    ]

    if not completed_runs:

        st.info(
            "Aucun entraînement terminé n'est disponible "
            "pour la comparaison."
        )
        return

    # --------------------------------------------------------
    # INDICATEURS GÉNÉRAUX
    # --------------------------------------------------------

    all_df = build_comparison_dataframe(
        completed_runs
    )

    total_runs = len(completed_runs)

    average_accuracy = all_df[
        "Accuracy (%)"
    ].mean()

    best_accuracy = all_df[
        "Accuracy (%)"
    ].max()

    st.markdown(
        '<div class="stats-grid">',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        render_stat_card(
            "ENTRAÎNEMENTS DISPONIBLES",
            total_runs,
            "Exécutions terminées",
            "▦"
        )

    with col2:
        render_stat_card(
            "ACCURACY MOYENNE",
            f"{average_accuracy:.2f}%",
            "Performance moyenne des modèles",
            "◉",
            teal=True
        )

    with col3:
        render_stat_card(
            "MEILLEURE ACCURACY",
            f"{best_accuracy:.2f}%",
            "Meilleure performance enregistrée",
            "↗"
        )

    # --------------------------------------------------------
    # SÉLECTION DES ENTRAÎNEMENTS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">Sélection des entraînements</div>',
        unsafe_allow_html=True
    )

    run_labels = {
        get_run_label(run): run
        for run in completed_runs
    }

    selected_labels = st.multiselect(
        "Choisissez les entraînements à comparer",
        options=list(run_labels.keys()),
        default=list(run_labels.keys())[:4],
        key="comparison_runs"
    )

    if not selected_labels:

        st.info(
            "Sélectionnez au moins un entraînement "
            "pour afficher la comparaison."
        )
        return

    selected_runs = [
        run_labels[label]
        for label in selected_labels
    ]

    comparison_df = build_comparison_dataframe(
        selected_runs
    )

    # --------------------------------------------------------
    # TABLEAU ET GRAPHIQUE
    # --------------------------------------------------------

    render_comparison_table(
        comparison_df
    )

    render_performance_chart(
        comparison_df
    )

    # --------------------------------------------------------
    # MEILLEUR ENTRAÎNEMENT
    # --------------------------------------------------------

    render_best_run(
        comparison_df
    )

    # --------------------------------------------------------
    # DÉTAILS
    # --------------------------------------------------------

    render_run_details(
        selected_runs
    )
