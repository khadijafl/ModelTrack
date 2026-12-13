
import streamlit as st

from app.config import APP_TITLE, APP_VERSION
from pages.experiments import show_experiments
from pages.comparison import show_comparison
from pages.history import show_history
from pages.dashboard import show_dashboard

# Configuration générale
st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded"
)


# Style général
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #101D35;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    .main-title {
        color: #142B4A;
        font-size: 30px;
        font-weight: 700;
        margin-bottom: 4px;
    }

    .main-subtitle {
        color: #718096;
        font-size: 14px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #E5EAF1;
        padding: 18px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# Navigation latérale
with st.sidebar:
    st.markdown(
        "<h2 style='color:white;'>MODELTRACK</h2>",
        unsafe_allow_html=True
    )
    st.caption(f"Plateforme MLOps · Version {APP_VERSION}")
    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Expérimentation",
            "Comparaison",
            "Historique"
        ],
        label_visibility="visible"
    )

    st.divider()
    st.caption("Machine Learning Operations")


# Affichage des pages

if selected_page == "Dashboard":
    show_dashboard()
    
if selected_page == "Expérimentation":
    show_experiments()

elif selected_page == "Comparaison":
    show_comparison()

elif selected_page == "Historique":
    show_history()
