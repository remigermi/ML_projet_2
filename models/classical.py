# models/classical.py

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve
)


def get_models(random_state=42):
    """Construit les modèles classiques à comparer."""

    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=random_state
            ))
        ]),

        "SVM_linear": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="linear",
                class_weight="balanced",
                probability=True,
                random_state=random_state
            ))
        ]),

        "SVM_RBF": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=random_state
            ))
        ]),

        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state
            ))
        ]),

        "ExtraTrees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(
                n_estimators=300,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state
            ))
        ])
    }

    return models


def find_best_threshold(y_true, probabilities):
    """Choisit le seuil qui maximise le F1 sur la validation."""

    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    return float(thresholds[np.argmax(f1)])


def evaluate_probabilities(y_true, probabilities, threshold):
    """Calcule les métriques à partir des probabilités prédites."""

    predictions = (probabilities >= threshold).astype(int)

    return {
        "F1": f1_score(y_true, predictions, zero_division=0),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "PR_AUC": average_precision_score(y_true, probabilities),
        "Threshold": threshold,
        "Confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist()
    }


def train_one_model(model, X_train, y_train, X_val, y_val):
    """Entraîne un modèle et choisit son seuil sur la validation."""

    model.fit(X_train, y_train)

    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold = find_best_threshold(y_val, val_probabilities)

    val_metrics = evaluate_probabilities(
        y_val, val_probabilities, threshold
    )

    return model, threshold, val_probabilities, val_metrics


def predict_probabilities(model, X):
    """Retourne la probabilité de la classe solo."""

    return model.predict_proba(X)[:, 1]