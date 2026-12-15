
import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)

EXPERIMENT_NAME = "ModelTrack Experiments"


# ============================================================
# RÉCUPÉRATION DES DONNÉES
# ============================================================

def load_runs():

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


# ============================================================
# DESIGN
# ============================================================

def dashboard_styles():

    st.markdown("""
    <style>

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .dash-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 20px;
        margin-bottom: 25px;
    }

    .dash-title {
        color: #14243B;
        font-size: 32px;
        font-weight: 750;
        letter-spacing: -1px;
        margin-bottom: 5px;
    }

    .dash-subtitle {
        color: #8491A5;
        font-size: 14px;
    }

    .system-status {
        display: flex;
        align-items: center;
        gap: 9px;
        background: #E9F7F2;
        color: #16815E;
        border: 1px solid #D1EFE3;
        border-radius: 30px;
        padding: 9px 15px;
        font-size: 12px;
        font-weight: 650;
        white-space: nowrap;
        margin-top: 8px;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        background: #20B77A;
        border-radius: 50%;
        display: inline-block;
    }

    .service-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 25px;
    }

    .service-chip {
        background: #FFFFFF;
        border: 1px solid #E7ECF3;
        border-radius: 8px;
        padding: 8px 13px;
        color: #53647B;
        font-size: 12px;
        font-weight: 600;
    }

    .section-heading {
        color: #14243B;
        font-size: 17px;
        font-weight: 700;
        margin: 25px 0 13px 0;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E8EDF4;
        border-radius: 14px;
        padding: 19px;
        min-height: 135px;
        box-shadow: 0 3px 12px rgba(20, 36, 59, 0.035);
    }

    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 17px;
    }

    .kpi-label {
        color: #77869A;
        font-size: 12px;
        font-weight: 600;
    }

    .kpi-icon {
        width: 34px;
        height: 34px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 750;
    }

    .icon-blue {
        color: #3478D4;
        background: #EAF2FF;
    }

    .icon-teal {
        color: #078B8B;
        background: #E5F6F5;
    }

    .icon-purple {
        color: #8062C8;
        background: #F0EBFC;
    }

    .icon-green {
        color: #19966C;
        background: #E6F6EF;
    }

    .kpi-value {
        color: #14243B;
        font-size: 29px;
        line-height: 1.2;
        font-weight: 750;
        letter-spacing: -0.7px;
    }

    .kpi-description {
        color: #9AA5B4;
        font-size: 11px;
        margin-top: 7px;
    }

    .panel {
        background: #FFFFFF;
        border: 1px solid #E8EDF4;
        border-radius: 14px;
        padding: 19px;
        box-shadow: 0 3px 12px rgba(20, 36, 59, 0.035);
        height: 100%;
    }

    .panel-title {
        color: #14243B;
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .panel-subtitle {
        color: #9AA5B4;
        font-size: 11px;
        margin-bottom: 15px;
    }

    .technology-item {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 11px 0;
        border-bottom: 1px solid #F0F2F6;
    }

    .technology-item:last-child {
        border-bottom: none;
    }

    .technology-symbol {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #F0F5FA;
        color: #087E8B;
        font-size: 12px;
        font-weight: 750;
        flex-shrink: 0;
    }

    .technology-name {
        color: #263950;
        font-size: 12px;
        font-weight: 650;
    }

    .technology-type {
        color: #A0AAB8;
        font-size: 10px;
        margin-top: 2px;
    }

    .empty-panel {
        background: #FFFFFF;
        border: 1px dashed #D8E1EC;
        border-radius: 14px;
        padding: 35px 20px;
        text-align: center;
        color: #8491A5;
        font-size: 13px;
    }

    </style>
    """, unsafe_allow_html=True)


# ============================================================
# CARTES KPI
# ============================================================

def render_kpi(label, value, symbol, icon_class, description):

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon {icon_class}">{symbol}</span>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# PRÉPARATION DES DONNÉES
# ============================================================

def prepare_dataframe(runs):

    rows = []

    for run in runs:

        params = run.get("params", {})
        metrics = run.get("metrics", {})

        dataset = params.get(
            "dataset_name",
            params.get("dataset", "Inconnu")
        )

        dataset = str(dataset).strip().lower()

        if dataset.endswith(".csv"):
            dataset = dataset[:-4]

        model = params.get("model", "Inconnu")

        rows.append({
            "Run ID": run.get("run_id", ""),
            "Modèle": model,
            "Dataset": dataset,
            "Statut": run.get("status", "Inconnu"),
            "Date": run.get("start_time"),
            "Accuracy": metrics.get("accuracy"),
            "Precision": metrics.get("precision"),
            "Recall": metrics.get("recall")
        })

    df = pd.DataFrame(rows)

    if df.empty:
        return df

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

    return df


# ============================================================
# GRAPHIQUE DES PERFORMANCES
# ============================================================

def render_performance_chart(df):

    chart_df = df.dropna(subset=["Date"]).copy()
    chart_df = chart_df.sort_values("Date")

    if chart_df.empty:
        st.info("Aucune donnée temporelle disponible.")
        return

    fig = go.Figure()

    series = [
        ("Accuracy", "#087E8B"),
        ("Precision", "#4C79D8"),
        ("Recall", "#8B70C9")
    ]

    for metric, color in series:

        metric_df = chart_df.dropna(subset=[metric])

        if metric_df.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=metric_df["Date"],
                y=metric_df[metric],
                name=metric,
                mode="lines+markers",
                line=dict(
                    color=color,
                    width=2.5,
                    shape="spline"
                ),
                marker=dict(size=6),
                hovertemplate=(
                    "<b>%{fullData.name}</b><br>"
                    "%{x|%d/%m/%Y %H:%M}<br>"
                    "%{y:.2%}<extra></extra>"
                )
            )
        )

    fig.update_layout(
        height=330,
        margin=dict(l=5, r=10, t=15, b=5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, sans-serif",
            color="#8491A5",
            size=11
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0,
            title_text=""
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            title=None
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#EDF1F6",
            zeroline=False,
            tickformat=".0%",
            range=[0, 1.08],
            title=None
        ),
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# ============================================================
# TECHNOLOGIES
# ============================================================

def render_technologies():

    technologies = [
        ("PY", "Python", "Langage de programmation"),
        ("ST", "Streamlit", "Interface utilisateur"),
        ("FA", "FastAPI", "API backend"),
        ("ML", "MLflow", "Suivi des expériences"),
        ("DV", "DVC", "Versionnement des données"),
        ("DK", "Docker", "Conteneurisation")
    ]

    items_html = ""

    for symbol, name, description in technologies:

        items_html += f"""
        <div class="technology-item">
            <div class="technology-symbol">{symbol}</div>
            <div>
                <div class="technology-name">{name}</div>
                <div class="technology-type">{description}</div>
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div class="panel">
            <div class="panel-title">Technologies</div>
            <div class="panel-subtitle">
                Environnement technique de ModelTrack
            </div>
            {items_html}
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# DASHBOARD PRINCIPAL
# ============================================================

def show_dashboard():

    dashboard_styles()

    # En-tête
    st.markdown(
    """
    <div class="dash-header">
        <div>
            <div class="dash-title">Dashboard</div>
            <div class="dash-subtitle">
                Vue d'ensemble de votre plateforme MLOps
            </div>
        </div>
    </div>

    <div class="service-strip">
        <span class="service-chip">MLflow · Tracking</span>
        <span class="service-chip">FastAPI · Backend</span>
        <span class="service-chip">DVC · Data Versioning</span>
        <span class="service-chip">Docker · Containers</span>
    </div>
    """,
    unsafe_allow_html=True
)
    

    if st.button(
        "Actualiser les données",
        key="refresh_dashboard"
    ):
        st.rerun()

    try:

        runs = load_runs()
        df = prepare_dataframe(runs)

        if df.empty:

            st.markdown(
                """
                <div class="empty-panel">
                    <div style="
                        font-size:16px;
                        font-weight:700;
                        color:#14243B;
                        margin-bottom:8px;
                    ">
                        Bienvenue sur ModelTrack
                    </div>
                    Aucune expérience n'est encore disponible.
                    Lancez votre premier entraînement pour commencer.
                </div>
                """,
                unsafe_allow_html=True
            )

            render_technologies()
            return

        # Indicateurs

        total_runs = len(df)

        finished = df[
            df["Statut"].astype(str).str.upper() == "FINISHED"
        ]

        success_rate = (
            len(finished) / total_runs * 100
            if total_runs > 0
            else 0
        )

        models_used = df[
            df["Modèle"] != "Inconnu"
        ]["Modèle"].nunique()

        datasets_used = df[
            df["Dataset"] != "inconnu"
        ]["Dataset"].nunique()

        # Cartes KPI

        st.markdown(
            '<div class="section-heading">Vue générale</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3, c4 = st.columns(4, gap="medium")

        with c1:
            render_kpi(
                "Expériences totales",
                total_runs,
                "EX",
                "icon-blue",
                "Nombre total d'entraînements"
            )

        with c2:
            render_kpi(
                "Algorithmes utilisés",
                models_used,
                "ML",
                "icon-purple",
                "Sur les 6 algorithmes disponibles"
            )

        with c3:
            render_kpi(
                "Datasets utilisés",
                datasets_used,
                "DS",
                "icon-teal",
                "Sur les 4 datasets disponibles"
            )

        with c4:
            render_kpi(
                "Taux de réussite",
                f"{success_rate:.1f}%",
                "OK",
                "icon-green",
                "Runs terminés avec succès"
            )

        # Graphiques et technologies

        st.markdown(
            '<div class="section-heading">'
            'Analyse des performances'
            '</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(
            [2.1, 1],
            gap="large"
        )

        with left:

            st.markdown(
                """
                <div class="panel">
                    <div class="panel-title">
                        Performances récentes
                    </div>
                    <div class="panel-subtitle">
                        Évolution des métriques enregistrées pendant
                        les entraînements
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            render_performance_chart(df)

        with right:
            render_technologies()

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

        st.error(
            f"Erreur de communication : {error}"
        )

    except (KeyError, TypeError, ValueError) as error:

        st.error(
            f"Erreur dans les données reçues : {error}"
        )
