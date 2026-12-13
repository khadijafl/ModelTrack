
import streamlit as st
import httpx
import os

API_URL = os.getenv(
    "MODELTRACK_API_URL",
    "http://localhost:8000"
)


def show_experiments():
    

    # En-tête
    st.title("🧪 Expérimentation Machine Learning")
    st.caption(
        "Configure, lance et analyse tes entraînements "
        "de Machine Learning avec un suivi automatique par MLflow."
    )

    st.divider()

    # Présentation du modèle
    st.subheader("Configuration de l'expérience")

    col1, col2 = st.columns([1.3, 0.7], gap="large")

    with col1:
        with st.container(border=True):

            st.markdown("#### Configuration du modèle")

            model_name = st.selectbox(
                "Choisir un algorithme",
                [
                    "Logistic Regression",
                    "Decision Tree",
                    "Random Forest",
                    "KNN",
                    "SVM",
                    "Gradient Boosting"
                ]
            )

            datasets = {
                "Breast Cancer Wisconsin": "breast_cancer",
                "Iris": "iris",
                "Wine": "wine",
                "Digits": "digits"
            }

            selected_dataset = st.selectbox(
                "Choisir un dataset",
                list(datasets.keys())
            )

            dataset_name = datasets[selected_dataset]


            st.markdown("#### ⚙️ Paramètres d'entraînement")
            st.write(
                "Ajuste les paramètres du modèle avant de lancer "
                "une nouvelle expérience."
            )

           
            with st.form("training_form"):

                n_estimators = 100
                max_depth = 5

                if model_name == "Random Forest":
                    n_estimators = st.slider(
                        "Nombre d'arbres",
                        min_value=10,
                        max_value=300,
                        value=100,
                        step=10
                    )

                    max_depth = st.slider(
                        "Profondeur maximale",
                        min_value=1,
                        max_value=20,
                        value=5
                    )
                else:
                    st.info(
                        "Les paramètres par défaut de cet "
                        "algorithme seront utilisés."
                    )

                st.divider()

                submitted = st.form_submit_button(
                    "Lancer l'entraînement",
                    use_container_width=True,
                    type="primary"
                )


    with col2:
        with st.container(border=True):

            st.markdown("#### 🤖 Modèle utilisé")

            st.markdown(f"**{model_name}**")
            st.caption("Algorithme de classification supervisée")

            st.divider()

            st.markdown("#### 📁 Dataset")
            st.markdown(f"**{selected_dataset}**")
            st.caption(f"Identifiant : {dataset_name}")

            st.divider()

            st.markdown("#### 📊 Suivi")
            st.markdown("**MLflow Tracking**")
            st.caption(
                "Enregistrement automatique des paramètres "
                "et des métriques."
            )

    # Lancement de l'entraînement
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

                st.success("Entraînement terminé avec succès !")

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
                st.error(f"Erreur lors de la lecture des résultats : {e}")

    # Affichage des résultats
    result = st.session_state.get("last_training_result")

    if result:

        st.divider()
        st.subheader("📈 Résultats de l'expérience")

        metrics = result["metrics"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

        col2.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        col3.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        st.divider()

        with st.container(border=True):

            st.markdown("#### 🔍 Informations sur l'exécution")

            st.markdown("**Run ID**")
            st.code(result["run_id"], language=None)

            st.caption(
                "Cette exécution est enregistrée dans MLflow. "
                "Tu peux la retrouver dans le module Historique."
            )
