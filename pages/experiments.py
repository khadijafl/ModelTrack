
import os

import httpx
import streamlit as st


API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)


# ============================================================
# CONFIGURATION
# ============================================================

MODELS = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "SVM",
    "Gradient Boosting"
]

DATASETS = {
    "Breast Cancer Wisconsin": "breast_cancer",
    "Iris": "iris",
    "Wine": "wine",
    "Digits": "digits"
}


# ============================================================
# DESIGN
# ============================================================

def experiment_styles():

    st.markdown("""
    <style>

    /* PAGE */

    .main .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* HEADER */

    .exp-header {
        display: flex;
        align-items: center;
        gap: 20px;
        margin-bottom: 30px;
    }

    .exp-header-icon {
        width: 72px;
        height: 72px;
        min-width: 72px;
        background: linear-gradient(145deg, #E4F2FF, #D7F0F1);
        border: 1px solid #D5E8F4;
        border-radius: 19px;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    .exp-title {
        color: #14243B;
        font-size: 34px;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin: 0;
        line-height: 1.2;
    }

    .exp-subtitle {
        color: #64748B;
        font-size: 14px;
        line-height: 1.7;
        margin-top: 9px;
    }

    /* STATUS */

    .system-status {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 9px 13px;
        background: #E7F8F2;
        border: 1px solid #C9EBDD;
        border-radius: 9px;
        color: #087E62;
        font-size: 12px;
        font-weight: 700;
        white-space: nowrap;
    }

    .status-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #16A078;
    }

    /* TOP STATISTICS */

    .stat-card {
        display: flex;
        align-items: center;
        gap: 17px;
        min-height: 125px;
        padding: 20px;
        background: #FFFFFF;
        border: 1px solid #DCE6F1;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(20, 36, 59, 0.045);
    }

    .stat-icon {
        width: 68px;
        height: 68px;
        min-width: 68px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #E8F3FF;
        border-radius: 50%;
    }

    .stat-icon.teal {
        background: #DDF5F3;
    }

    .stat-label {
        color: #475569;
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 0.3px;
        margin-bottom: 6px;
    }

    .stat-value {
        color: #14243B;
        font-size: 29px;
        font-weight: 800;
        line-height: 1.1;
    }

    .stat-description {
        color: #8491A5;
        font-size: 11px;
        margin-top: 5px;
        line-height: 1.4;
    }

    /* SECTION TITLES */

    .section-heading {
        color: #14243B;
        font-size: 25px;
        font-weight: 800;
        letter-spacing: -0.7px;
        margin: 0 0 5px 0;
    }

    .section-description {
        color: #8491A5;
        font-size: 13px;
        margin-bottom: 20px;
    }

    /* SUBSECTIONS */

    .subsection {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 15px 17px;
        background: linear-gradient(100deg, #EAF3FD, #F0F7FC);
        border-radius: 11px;
        margin-bottom: 20px;
    }

    .subsection-icon {
        color: #1761B7;
        display: flex;
        align-items: center;
    }

    .subsection-title {
        color: #14243B;
        font-size: 15px;
        font-weight: 750;
    }

    .subsection-description {
        color: #64748B;
        font-size: 11px;
        margin-top: 4px;
    }

    /* CONFIGURATION PANEL */

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #DCE6F1 !important;
        border-radius: 16px !important;
        background: #FFFFFF;
        box-shadow: 0 4px 16px rgba(20, 36, 59, 0.035);
    }

    /* WIDGETS */

    div[data-testid="stSelectbox"] label,
    div[data-testid="stSlider"] label {
        color: #26364D !important;
        font-weight: 650 !important;
        font-size: 13px !important;
    }

    div[data-baseweb="select"] > div {
        border-radius: 9px !important;
        border-color: #D7E1EC !important;
        min-height: 43px;
    }

    /* BUTTON */

    .stButton > button {
        min-height: 48px;
        border-radius: 9px;
        font-weight: 700;
        background: linear-gradient(110deg, #2865C5, #174DA7);
        border: 1px solid #174DA7;
        color: white;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(110deg, #174DA7, #103D89);
        border-color: #103D89;
        color: white;
        box-shadow: 0 5px 13px rgba(30, 82, 164, 0.2);
    }

    /* SUMMARY CARDS */

    .summary-card {
        border: 1px solid #DFE9F2;
        border-radius: 11px;
        overflow: hidden;
        margin-bottom: 15px;
        background: #FFFFFF;
    }

    .summary-card-header {
        display: flex;
        align-items: center;
        gap: 9px;
        padding: 11px 14px;
        background: linear-gradient(90deg, #DDF3F3, #E8F7F8);
        color: #14506D;
        font-size: 12px;
        font-weight: 800;
    }

    .summary-card-body {
        padding: 16px;
    }

    .summary-label {
        color: #64748B;
        font-size: 10px;
        font-weight: 750;
        margin-bottom: 6px;
    }

    .summary-value {
        color: #14243B;
        font-size: 16px;
        font-weight: 750;
        overflow-wrap: anywhere;
    }

    .summary-description {
        color: #64748B;
        font-size: 11px;
        margin-top: 5px;
        line-height: 1.5;
    }

    .summary-icon {
        color: #087E8B;
        float: right;
        margin-left: 8px;
    }

    /* HYPERPARAMETERS */

    .hyper-note {
        background: #EEF5FC;
        border-radius: 9px;
        padding: 13px 15px;
        color: #526780;
        font-size: 12px;
        line-height: 1.6;
        border: 1px solid #DFEAF5;
    }

    /* RESULTS */

    .result-heading {
        color: #14243B;
        font-size: 22px;
        font-weight: 800;
        margin-top: 25px;
        margin-bottom: 5px;
    }

    .success-banner {
        background: #E8F7F1;
        border: 1px solid #CDEBDD;
        border-radius: 10px;
        padding: 13px 16px;
        color: #087E62;
        font-size: 13px;
        font-weight: 650;
        margin: 15px 0 20px 0;
    }

    .result-card {
        background: #FFFFFF;
        border: 1px solid #DFE8F1;
        border-radius: 13px;
        padding: 20px;
        box-shadow: 0 3px 12px rgba(20, 36, 59, 0.035);
    }

    .result-label {
        color: #8491A5;
        font-size: 12px;
        font-weight: 650;
    }

    .result-value {
        color: #14243B;
        font-size: 29px;
        font-weight: 800;
        margin-top: 9px;
    }

    .result-accent {
        width: 34px;
        height: 3px;
        background: #087E8B;
        border-radius: 5px;
        margin-top: 12px;
    }

    .run-label {
        color: #64748B;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    </style>
    """, unsafe_allow_html=True)


# ============================================================
# CARTES STATISTIQUES
# ============================================================

def render_stat_card(label, value, description, icon, teal=False):

    icon_class = "stat-icon teal" if teal else "stat-icon"

    st.markdown(
        f"""
        <div class="stat-card">
            <div class="{icon_class}">
                {icon}
            </div>
            <div>
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-description">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# CARTES DU RÉSUMÉ
# ============================================================

def render_summary_card(title, label, value, description, icon):

    st.markdown(
        f"""
        <div class="summary-card">
            <div class="summary-card-header">
                {icon}
                {title}
            </div>
            <div class="summary-card-body">
                <div class="summary-label">{label}</div>
                <div class="summary-value">{value}</div>
                <div class="summary-description">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# CARTES DES RÉSULTATS
# ============================================================

def render_result_card(label, value):

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">{label}</div>
            <div class="result-value">{value}</div>
            <div class="result-accent"></div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# AFFICHAGE DES RÉSULTATS
# ============================================================

def render_training_results(result):

    metrics = result.get("metrics", {})

    st.divider()

    st.markdown(
        '<div class="result-heading">Résultats de l’expérience</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Évaluation des performances du modèle sur les données de test."
    )

    st.markdown(
        """
        <div class="success-banner">
            Entraînement terminé avec succès.
            Les résultats ont été enregistrés dans MLflow.
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    for col, label, key in [
        (col1, "Accuracy", "accuracy"),
        (col2, "Precision", "precision"),
        (col3, "Recall", "recall")
    ]:
        with col:
            value = metrics.get(key)

            if value is not None:
                render_result_card(label, f"{float(value):.2%}")
            else:
                render_result_card(label, "N/A")

    st.markdown("### Traçabilité de l'exécution")

    st.caption(
        "Identifiant unique permettant de retrouver cette expérience."
    )

    run_id = result.get("run_id")

    if run_id:
        with st.container(border=True):
            st.markdown(
                '<div class="run-label">MLflow Run ID</div>',
                unsafe_allow_html=True
            )

            st.code(run_id, language=None)

            st.caption(
                "Cette exécution est consultable dans les modules "
                "Historique et Comparaison."
            )


# ============================================================
# PAGE EXPÉRIMENTATION
# ============================================================

def show_experiments():

    experiment_styles()

    # --------------------------------------------------------
    # EN-TÊTE
    # --------------------------------------------------------

    header_left, header_right = st.columns(
        [5, 1.3],
        vertical_alignment="center"
    )

    with header_left:

        st.markdown(
            """
            <div class="exp-header">
                <div class="exp-header-icon">
                    <svg width="43" height="43" viewBox="0 0 48 48"
                         fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M18 5H30M21 5V18L9 38C7 41 9 44 13 44H35C39 44 41 41 39 38L27 18V5"
                              stroke="#173F70" stroke-width="3.5"
                              stroke-linecap="round" stroke-linejoin="round"/>
                        <path d="M15 34L21 25H27L34 37H14L15 34Z"
                              fill="#087E8B"/>
                    </svg>
                </div>
                <div>
                    <div class="exp-title">
                        Expérimentation Machine Learning
                    </div>
                    <div class="exp-subtitle">
                        Configurez vos modèles, sélectionnez vos datasets
                        et lancez vos entraînements avec une traçabilité
                        automatique via MLflow.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with header_right:
        st.markdown(
            """
            <div class="system-status">
                <span class="status-dot"></span>
                Système opérationnel
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------------
    # STATISTIQUES
    # --------------------------------------------------------

    top1, top2, top3 = st.columns(3, gap="medium")

    with top1:
        render_stat_card(
            "ALGORITHMES DISPONIBLES",
            "06",
            "Modèles de classification supervisée",
            '<svg width="35" height="35" viewBox="0 0 40 40" fill="none"><path d="M20 3L36 12V29L20 38L4 29V12L20 3Z" fill="#2865C5"/><path d="M4 12L20 21L36 12M20 21V38" stroke="white" stroke-width="1.8"/></svg>'
        )

    with top2:
        render_stat_card(
            "DATASETS DISPONIBLES",
            "04",
            "Jeux de données intégrés à la plateforme",
            '<svg width="35" height="35" viewBox="0 0 40 40" fill="none"><ellipse cx="20" cy="9" rx="15" ry="6" fill="#087E8B"/><path d="M5 9V29C5 32.5 11.7 36 20 36C28.3 36 35 32.5 35 29V9" fill="#087E8B"/><path d="M5 19C5 22.5 11.7 26 20 26C28.3 26 35 22.5 35 19M5 9C5 12.5 11.7 16 20 16C28.3 16 35 12.5 35 9" stroke="white" stroke-width="1.5"/></svg>',
            teal=True
        )

    with top3:
        render_stat_card(
            "SUIVI DES EXPÉRIENCES",
            "MLflow",
            "Enregistrement des paramètres et métriques",
            '<svg width="35" height="35" viewBox="0 0 40 40" fill="none"><rect x="4" y="22" width="7" height="14" rx="2" fill="#087E8B"/><rect x="16" y="13" width="7" height="23" rx="2" fill="#087E8B"/><rect x="28" y="4" width="7" height="32" rx="2" fill="#087E8B"/></svg>',
            teal=True
        )

    st.write("")

    # --------------------------------------------------------
    # TITRE CONFIGURATION
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-heading">Configuration de l’expérience</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Définissez les caractéristiques de votre prochain entraînement.'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # DEUX COLONNES
    # --------------------------------------------------------

    col1, col2 = st.columns(
        [1.65, 1],
        gap="medium"
    )

    # --------------------------------------------------------
    # CONFIGURATION DU MODÈLE
    # --------------------------------------------------------

    with col1:

        with st.container(border=True):

            st.markdown(
                """
                <div class="subsection">
                    <div class="subsection-icon">
                        <svg width="28" height="28" viewBox="0 0 32 32"
                             fill="none">
                            <path d="M16 3L28 10V23L16 30L4 23V10L16 3Z"
                                  stroke="#1761B7" stroke-width="2.5"/>
                            <path d="M4 10L16 17L28 10M16 17V30"
                                  stroke="#1761B7" stroke-width="2"/>
                        </svg>
                    </div>
                    <div>
                        <div class="subsection-title">
                            Paramètres du modèle
                        </div>
                        <div class="subsection-description">
                            Sélectionnez un algorithme et un jeu de données.
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Choix du modèle et du dataset

            model_name = st.selectbox(
                "Choisir un algorithme",
                MODELS,
                key="experiment_model"
            )

            selected_dataset = st.selectbox(
                "Choisir un dataset",
                list(DATASETS.keys()),
                key="experiment_dataset"
            )

            dataset_name = DATASETS[selected_dataset]

            st.write("")

            # Hyperparamètres

            st.markdown(
                """
                <div class="subsection">
                    <div class="subsection-icon">
                        <svg width="28" height="28" viewBox="0 0 32 32"
                             fill="none">
                            <path d="M5 8H27M5 16H27M5 24H27"
                                  stroke="#1761B7" stroke-width="2.5"
                                  stroke-linecap="round"/>
                            <circle cx="12" cy="8" r="3" fill="#1761B7"/>
                            <circle cx="22" cy="16" r="3" fill="#1761B7"/>
                            <circle cx="14" cy="24" r="3" fill="#1761B7"/>
                        </svg>
                    </div>
                    <div>
                        <div class="subsection-title">
                            Hyperparamètres
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            n_estimators = 100
            max_depth = 5

            if model_name == "Random Forest":

                st.caption(
                    "Personnalisez les paramètres de l'algorithme."
                )

                n_estimators = st.slider(
                    "Nombre d'arbres",
                    min_value=10,
                    max_value=300,
                    value=100,
                    step=10,
                    key="experiment_n_estimators"
                )

                max_depth = st.slider(
                    "Profondeur maximale",
                    min_value=1,
                    max_value=20,
                    value=5,
                    key="experiment_max_depth"
                )

            else:

                st.markdown(
                    """
                    <div class="hyper-note">
                        Les hyperparamètres par défaut de l'algorithme
                        sélectionné seront utilisés.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.write("")

            # Lancement

            submitted = st.button(
                "Lancer l'entraînement",
                use_container_width=True,
                type="primary"
            )

    # --------------------------------------------------------
    # RÉSUMÉ DE CONFIGURATION
    # --------------------------------------------------------

    with col2:

        with st.container(border=True):

            st.markdown(
                '<div class="section-heading" '
                'style="font-size:21px;">'
                'Résumé de configuration</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-description">'
                'Aperçu de votre expérience.'
                '</div>',
                unsafe_allow_html=True
            )

            render_summary_card(
                "MODEL",
                "ALGORITHME SÉLECTIONNÉ",
                model_name,
                "Modèle de classification supervisée",
                "◆"
            )

            render_summary_card(
                "DATASET",
                "DATASET SÉLECTIONNÉ",
                selected_dataset,
                f"Identifiant technique : {dataset_name}",
                "▤"
            )

            render_summary_card(
                "TRACKING",
                "SYSTÈME DE SUIVI",
                "MLflow Tracking",
                "Paramètres, métriques et artefacts enregistrés",
                "▥"
            )

    # --------------------------------------------------------
    # LANCEMENT DE L'ENTRAÎNEMENT
    # --------------------------------------------------------

    if submitted:

        with st.spinner("Entraînement du modèle en cours..."):

            try:

                response = httpx.post(
                    f"{API_URL}/api/train",
                    json={
                        "dataset_name": dataset_name,
                        "model_name": model_name,
                        "n_estimators": n_estimators,
                        "max_depth": max_depth
                    },
                    timeout=120.0
                )

                response.raise_for_status()

                result = response.json()

                st.session_state["last_training_result"] = result

                st.success("Entraînement terminé avec succès.")

            except httpx.ConnectError:

                st.error(
                    "Impossible de contacter FastAPI. "
                    "Vérifiez que le service API fonctionne."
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
                    f"Erreur lors de la lecture des résultats : {error}"
                )

    # --------------------------------------------------------
    # RÉSULTATS
    # --------------------------------------------------------

    result = st.session_state.get("last_training_result")

    if result:
        render_training_results(result)
