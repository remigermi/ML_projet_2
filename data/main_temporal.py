# experiments/main_temporal.py

import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from data.dataset import (
    create_window_labels,
    create_data_split,
    create_sequences
)

from models.temporal import (
    BiGRU,
    TCN,
    train_temporal_model,
    predict_temporal_model,
    evaluate_probabilities
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

FEATURES_PATH = Path("data/features.csv")
SOLOS_PATH = Path("data/MJF_Solo_cleaned.csv")
SPLIT_PATH = Path("data/split.json")

RESULTS_DIR = Path("results/temporal")

FEATURE_COLUMNS = [
    "mfcc_1",
    "mfcc_2",
    "spectral_centroid",
    "spectral_flux",
    "zcr"
]

SEQUENCE_LENGTH = 20
SEQUENCE_STRIDE = 1

MODELS_TO_RUN = ["BiGRU", "TCN"]


# ============================================================
# 2. CHARGEMENT ET LABELS
# ============================================================

features_df = pd.read_csv(FEATURES_PATH)
solos_df = pd.read_csv(SOLOS_PATH)

features_df[FEATURE_COLUMNS] = (
    features_df[FEATURE_COLUMNS]
    .replace([np.inf, -np.inf], np.nan)
)

df = create_window_labels(features_df, solos_df)

print("Répartition des labels :")
print(df["label"].value_counts())


# ============================================================
# 3. SPLIT
# ============================================================

if SPLIT_PATH.exists():

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split = json.load(f)

else:

    split = create_data_split(
        df,
        output_path=str(SPLIT_PATH),
        test_size=0.15,
        val_size=0.15,
        random_state=42
    )


# ============================================================
# 4. CREATION DES SEQUENCES
# ============================================================

data = create_sequences(
    df,
    split,
    FEATURE_COLUMNS,
    sequence_length=SEQUENCE_LENGTH,
    stride=SEQUENCE_STRIDE
)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("\nDimensions des séquences :")
print("Train :", X_train.shape, y_train.shape)
print("Validation :", X_val.shape, y_val.shape)
print("Test :", X_test.shape, y_test.shape)

if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
    raise ValueError(
        "Un des ensembles ne contient aucune séquence. "
        "Vérifie la longueur des morceaux et sequence_length."
    )


# ============================================================
# 5. IMPUTATION ET STANDARDISATION
# ============================================================

n_features = X_train.shape[2]

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

# On ajuste les transformations uniquement sur le train
X_train_2d = X_train.reshape(-1, n_features)

X_train_2d = imputer.fit_transform(X_train_2d)
X_train_2d = scaler.fit_transform(X_train_2d)

X_train = X_train_2d.reshape(
    X_train.shape[0], X_train.shape[1], n_features
)

# Application à validation et test
def transform_sequences(X, imputer, scaler):

    original_shape = X.shape

    X_2d = X.reshape(-1, original_shape[2])
    X_2d = imputer.transform(X_2d)
    X_2d = scaler.transform(X_2d)

    return X_2d.reshape(original_shape)


X_val = transform_sequences(X_val, imputer, scaler)
X_test = transform_sequences(X_test, imputer, scaler)


# ============================================================
# 6. ENTRAINEMENT
# ============================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for model_name in MODELS_TO_RUN:

    print(f"\n{'=' * 50}")
    print(f"Entraînement : {model_name}")
    print(f"{'=' * 50}")

    if model_name == "BiGRU":
        model = BiGRU(input_size=n_features)

    elif model_name == "TCN":
        model = TCN(input_size=n_features)

    else:
        raise ValueError(f"Modèle inconnu : {model_name}")

    model, threshold, val_probabilities, val_metrics, device = (
        train_temporal_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            epochs=40,
            batch_size=32,
            learning_rate=1e-3,
            patience=7
        )
    )

    # Evaluation sur le test
    test_probabilities = predict_temporal_model(
        model, X_test, device
    )

    test_metrics = evaluate_probabilities(
        y_test,
        test_probabilities,
        threshold
    )

    model_dir = RESULTS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    # Sauvegarder les poids du réseau
    torch.save(
        model.state_dict(),
        model_dir / "model.pth"
    )

    # Sauvegarder les transformations
    joblib.dump(
        {"imputer": imputer, "scaler": scaler},
        model_dir / "preprocessing.joblib"
    )

    # Sauvegarder les prédictions
    def save_sequence_predictions(
        probabilities,
        labels,
        metadata_sequences,
        output_path,
        threshold
    ):
        rows = []

        for i, metadata in enumerate(metadata_sequences):

            current = metadata.copy().reset_index(drop=True)

            current["y_true"] = labels[i]
            current["probability"] = probabilities[i]
            current["y_pred"] = (
                probabilities[i] >= threshold
            ).astype(int)

            rows.append(current)

        if rows:
            # Les séquences se chevauchent : une fenêtre peut apparaître
            # plusieurs fois. On garde une seule prédiction par fenêtre.
            result = pd.concat(rows, ignore_index=True)

            result = (
                result.groupby(
                    ["recording_key", "start_s", "end_s"],
                    as_index=False
                )
                .agg({
                    "y_true": "first",
                    "probability": "mean",
                    "y_pred": "first"
                })
            )

            result.to_csv(output_path, index=False)

    save_sequence_predictions(
        val_probabilities,
        y_val,
        data["meta_val"],
        model_dir / "validation_predictions.csv",
        threshold
    )

    save_sequence_predictions(
        test_probabilities,
        y_test,
        data["meta_test"],
        model_dir / "test_predictions.csv",
        threshold
    )

    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": model_name,
            "threshold": threshold,
            "sequence_length": SEQUENCE_LENGTH,
            "validation": val_metrics,
            "test": test_metrics
        }, f, indent=4)

    print("Validation F1 :", round(val_metrics["F1"], 3))
    print("Test F1 :", round(test_metrics["F1"], 3))