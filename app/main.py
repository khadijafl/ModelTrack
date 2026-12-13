
import streamlit as st
import mlflow

from config import APP_TITLE, APP_VERSION, MLFLOW_ARTIFACT_ROOT, MLFLOW_TRACKING_URI
from pages.experiments import show_experiments

# Configuration MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

EXPERIMENT_NAME = "ModelTrack Experiments"

experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    mlflow.create_experiment(
        name=EXPERIMENT_NAME,
        artifact_location=MLFLOW_ARTIFACT_ROOT
    )

mlflow.set_experiment(EXPERIMENT_NAME)

# Configuration Streamlit
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📊",
    layout="wide"
)

# Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choisir un module",
    ["Accueil", "Expérimentation","Historique", "Comparaison"]
)

# Affichage conditionnel des pages
if page == "Accueil":

    st.title("📊 ModelTrack")

    st.subheader(
        "Plateforme MLOps pour la traçabilité "
        "et la reproductibilité des modèles d'IA"
    )

    st.write(
        "Bienvenue sur ModelTrack ! Cette plateforme permet "
        "de suivre les expériences de Machine Learning, "
        "comparer les modèles et assurer leur reproductibilité."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Expériences", "0")
    col2.metric("Exécutions", "0")
    col3.metric("Modèles", "0")

    st.divider()

    st.header("Modules de la plateforme")

    st.markdown("""
    - **Expérimentation :** lancer et suivre les entraînements.
    - **Traçabilité :** conserver les paramètres, métriques et versions.
    - **Comparaison :** comparer les performances des modèles.
    - **Gestion des modèles :** consulter les versions enregistrées.
    - **Reproductibilité :** retrouver et relancer une expérience.
    - **Dashboard :** visualiser les résultats.
    """)

    st.caption(f"Version {APP_VERSION}")

elif page == "Expérimentation":
    show_experiments()
elif page == "Historique":
    from pages.history import show_history
    show_history()
elif page == "Comparaison":
    from pages.comparison import show_comparison
    show_comparison()