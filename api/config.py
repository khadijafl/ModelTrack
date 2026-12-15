
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# ==================================================
# DATASETS DISPONIBLES
# ==================================================

AVAILABLE_DATASETS = {
    "breast_cancer": "breast_cancer.csv",
    "iris": "iris.csv",
    "wine": "wine.csv",
    "digits": "digits.csv"
}


# ==================================================
# MODELES DISPONIBLES
# ==================================================

AVAILABLE_MODELS = {
    "Logistic Regression": LogisticRegression,
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "KNN": KNeighborsClassifier,
    "SVM": SVC,
    "Gradient Boosting": GradientBoostingClassifier
}


# ==================================================
# HYPERPARAMETRES PAR DEFAUT
# ==================================================

DEFAULT_PARAMETERS = {
    "Logistic Regression": {
        "C": 1.0,
        "max_iter": 1000
    },
    "Decision Tree": {
        "max_depth": 5
    },
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 5
    },
    "KNN": {
        "n_neighbors": 5
    },
    "SVM": {
        "C": 1.0,
        "kernel": "rbf"
    },
    "Gradient Boosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3
    }
}
