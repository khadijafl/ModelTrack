
import streamlit as st

from app.config import APP_TITLE, APP_VERSION
from pages.experiments import show_experiments
from pages.history import show_history
from pages.dashboard import show_dashboard
from pages.comparison import show_comparison

# =========================================================
# CONFIGURATION GENERALE
# =========================================================

st.set_page_config(
    page_title=f"{APP_TITLE} | MLOps Workspace",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# DESIGN SYSTEM - MODELTRACK
# =========================================================

st.markdown("""
<style>

/* ---------- GLOBAL ---------- */

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #14243B;
    --navy-light: #1D3554;
    --teal: #087E8B;
    --teal-light: #E6F4F5;
    --background: #F4F7FB;
    --white: #FFFFFF;
    --text: #1C2B3A;
    --muted: #718096;
    --border: #E5EAF1;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

/* ---------- MAIN CONTAINER ---------- */

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* ---------- HIDE STREAMLIT HEADER ---------- */

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: 1px solid #263B55;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 1rem;
}

[data-testid="stSidebar"] * {
    color: #E8EEF6;
}

/* Brand */

.brand-container {
    padding: 12px 10px 24px 10px;
}

.brand-name {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #FFFFFF;
    margin-bottom: 5px;
}

.brand-name span {
    color: #27C2C7;
}

.brand-subtitle {
    color: #A7B8CB;
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.brand-version {
    display: inline-block;
    margin-top: 13px;
    padding: 5px 10px;
    background: #233B57;
    border: 1px solid #35516E;
    border-radius: 6px;
    color: #C9D8E8;
    font-size: 11px;
}

/* Sidebar divider */

[data-testid="stSidebar"] hr {
    border-color: #30445E;
    margin: 15px 0;
}

/* Navigation label */

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #91A6BD;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

/* Navigation options */

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 8px;
    padding: 10px 12px;
    border: 1px solid transparent;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #203650;
    border-color: #35516E;
}

[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 13px;
    font-weight: 500;
    color: #D8E2ED;
}

/* Hide radio circles */

[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none;
}

/* Footer sidebar */

.sidebar-footer {
    padding: 12px 10px;
    margin-top: 25px;
    border-top: 1px solid #30445E;
    color: #91A6BD;
    font-size: 11px;
    line-height: 1.7;
}

/* ---------- TITLES ---------- */

h1 {
    color: var(--navy) !important;
    font-size: 30px !important;
    font-weight: 800 !important;
    letter-spacing: -0.8px !important;
}

h2 {
    color: var(--navy) !important;
    font-size: 23px !important;
    font-weight: 700 !important;
}

h3 {
    color: var(--navy) !important;
    font-size: 17px !important;
    font-weight: 700 !important;
}

/* ---------- TEXT ---------- */

p {
    color: #526276;
}

small {
    color: var(--muted);
}

/* ---------- METRIC CARDS ---------- */

div[data-testid="stMetric"] {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 19px 20px;
    box-shadow: 0 2px 8px rgba(20, 36, 59, 0.035);
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: var(--navy);
    font-size: 27px;
    font-weight: 800;
}

/* ---------- BUTTONS ---------- */

.stButton > button {
    background: var(--teal);
    color: white;
    border: 1px solid var(--teal);
    border-radius: 8px;
    padding: 9px 20px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #066873;
    border-color: #066873;
    color: white;
    box-shadow: 0 4px 12px rgba(8, 126, 139, 0.18);
}

.stButton > button:focus {
    color: white;
    border-color: var(--teal);
}

/* ---------- INPUTS ---------- */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    border-radius: 8px;
}

.stTextInput input:focus,
.stNumberInput input:focus {
    border-color: var(--teal);
    box-shadow: 0 0 0 1px var(--teal);
}

/* ---------- DATAFRAMES ---------- */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}

/* ---------- ALERTS ---------- */

[data-testid="stAlert"] {
    border-radius: 9px;
}

/* ---------- CARDS ---------- */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-color: var(--border);
    border-radius: 12px;
}

/* ---------- TABS ---------- */

button[data-baseweb="tab"] {
    font-weight: 600;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--teal);
}

/* ---------- DIVIDERS ---------- */

hr {
    border-color: var(--border);
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR - BRANDING & NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(f"""
    <div class="brand-container">
        <div class="brand-name">MODEL<span>TRACK</span></div>
        <div class="brand-subtitle">MLOps Workspace</div>
        <div class="brand-version">VERSION {APP_VERSION}</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.radio(
        "WORKSPACE NAVIGATION",
        [
            "Dashboard",
            "Expérimentation",
            "Comparaison",
            "Historique"
        ],
        key="selected_page",
        label_visibility="visible"
    )

    st.markdown(f"""
    <div class="sidebar-footer">
        <strong>MODELTRACK</strong><br>
        Machine Learning Operations<br>
        Experiment Tracking & Reproducibility
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# PAGE ROUTING
# =========================================================

selected_page = st.session_state.selected_page

if selected_page == "Dashboard":
    show_dashboard()

elif selected_page == "Expérimentation":
    show_experiments()

elif selected_page == "Comparaison":
    show_comparison()

elif selected_page == "Historique":
    show_history()
