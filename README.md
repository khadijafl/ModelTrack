# ModelTrack – Plateforme MLOps pour la traçabilité et la reproductibilité des modèles d'IA

## 1. Présentation du projet

ModelTrack est une plateforme MLOps développée dans le cadre d'un projet académique. Elle vise à faciliter la gestion, le suivi et la reproductibilité des expériences de Machine Learning.

La plateforme permet aux utilisateurs de sélectionner un dataset, de choisir un algorithme de Machine Learning, de lancer un entraînement et de suivre les performances obtenues. Elle centralise également les informations relatives aux expériences afin de faciliter leur comparaison et leur analyse.

## 2. Objectifs

- Centraliser les expériences de Machine Learning.
- Automatiser l'entraînement et l'évaluation des modèles.
- Assurer la traçabilité des expériences avec MLflow.
- Suivre les versions des datasets avec DVC.
- Comparer les performances des différents modèles.
- Faciliter la reproductibilité des expériences.
- Visualiser les résultats à travers un tableau de bord.

## 3. Fonctionnalités principales

### Expérimentation
- Sélection d'un dataset.
- Choix d'un algorithme de Machine Learning.
- Configuration des paramètres.
- Entraînement et évaluation des modèles.
- Calcul des métriques de performance.

### Comparaison
- Comparaison des expériences enregistrées.
- Analyse des métriques Accuracy, Precision et Recall.
- Identification des meilleures performances.

### Historique
- Consultation des expériences précédentes.
- Accès aux paramètres et aux métriques enregistrés.

### Dashboard
- Visualisation des statistiques globales.
- Suivi des expériences réalisées.
- Présentation des performances des modèles.

## 4. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Langage de développement |
| Streamlit | Interface utilisateur |
| FastAPI | API backend |
| Scikit-learn | Entraînement des modèles ML |
| Pandas et NumPy | Manipulation des données |
| Plotly | Visualisation des résultats |
| MLflow | Suivi et traçabilité des expériences |
| DVC | Versionnement des datasets |
| Git et GitHub | Gestion du code source |
| Docker | Conteneurisation et déploiement local |

## 5. Datasets disponibles

La plateforme intègre quatre datasets :

- Breast Cancer Wisconsin
- Digits
- Iris
- Wine

Les datasets sont stockés dans le dossier `datasets/` et suivis par DVC.

## 6. Algorithmes de Machine Learning

Les algorithmes disponibles sont :

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. Gradient Boosting

## 7. Métriques d'évaluation

Les modèles sont évalués à l'aide des métriques suivantes :

- **Accuracy** : proportion de prédictions correctes.
- **Precision** : proportion de prédictions positives correctes parmi les prédictions positives.
- **Recall** : proportion de cas positifs correctement identifiés.

Les métriques sont calculées lors de chaque entraînement à partir des prédictions du modèle.

## 8. Architecture du projet

La plateforme repose sur une architecture composée de plusieurs éléments :

- **Frontend :** interface développée avec Streamlit.
- **Backend :** API développée avec FastAPI.
- **Machine Learning :** entraînement et évaluation avec Scikit-learn.
- **Experiment Tracking :** suivi des expériences avec MLflow.
- **Data Versioning :** suivi des versions des datasets avec DVC.
- **Conteneurisation :** Docker et Docker Compose.

## 9. Installation et configuration

### Prérequis

- Python 3.11
- Git
- Docker Desktop
- Docker Compose

### Cloner le projet

```bash
git clone https://github.com/khadijafl/ModelTrack.git
cd ModelTrack
```

### Installer les dépendances

```bash
python -m venv venv
```

Sous Windows :

```powershell
.\venv\Scripts\Activate.ps1
```

Puis :

```bash
pip install -r requirements.txt
```

## 10. Lancement avec Docker Compose

Depuis la racine du projet, exécuter :

```bash
docker compose up -d --build
```

Pour vérifier les conteneurs :

```bash
docker compose ps
```

### Accès aux services

| Service | Adresse |
|---|---|
| Application Streamlit | http://localhost:8501 |
| API FastAPI (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

Pour arrêter les services :

```bash
docker compose down
```

## 11. Structure du projet

```text
ModelTrack/
│
├── app/                  # Application Streamlit
├── api/                  # API FastAPI
├── models/               # Entraînement des modèles ML
├── pages/                # Pages de l'interface
├── datasets/              # Datasets et fichiers DVC
├── data/                  # Données applicatives, si utilisées
├── mlartifacts/           # Artefacts MLflow, selon configuration
│
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
├── README.md
└── .gitignore
```

## 12. Résultats attendus

ModelTrack permet de centraliser les expériences de Machine Learning, de suivre leurs performances, de comparer les algorithmes et de conserver une trace des entraînements réalisés.

La plateforme contribue ainsi à améliorer la traçabilité et la reproductibilité des projets de Machine Learning.

## 13. Dépôt GitHub

Code source et ressources du projet :

https://github.com/khadijafl/ModelTrack

---

**Projet académique – ModelTrack**  
*Plateforme MLOps pour la traçabilité et la reproductibilité des modèles d'IA.*