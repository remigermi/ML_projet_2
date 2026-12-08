
# models/classical.py

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve
)


def get_models(random_state=0):
    """
    Retourne les modèles classiques à comparer.
    """

    models = {

        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=random_state
            ))
        ]),

        "SVM_linear": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="linear",
                class_weight="balanced",
                probability=True,
                random_state=random_state
            ))
        ]),

        "SVM_RBF": Pipeline([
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

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state
        ),

        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state
        )
    }

    return models


def find_best_threshold(y_true, probabilities):
    """
    Cherche le seuil maximisant le F1-score sur la validation.
    """

    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_idx = np.argmax(f1)

    return float(thresholds[best_idx])


def evaluate_model(model, X, y, threshold=0.5):
    """
    Évalue un modèle sur un dataset.
    """

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    return {
        "F1": f1_score(y, predictions, zero_division=0),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "PR_AUC": average_precision_score(y, probabilities),
        "threshold": threshold,
        "confusion_matrix": confusion_matrix(y, predictions)
    }


def train_classical_models(X_train, y_train, X_val, y_val):
    """
    Entraîne tous les modèles classiques.
    Le seuil est sélectionné sur la validation.
    """

    models = get_models()
    results = {}
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining: {name}")

        model.fit(X_train, y_train)

        val_probabilities = model.predict_proba(X_val)[:, 1]

        threshold = find_best_threshold(
            y_val,
            val_probabilities
        )

        metrics = evaluate_model(
            model,
            X_val,
            y_val,
            threshold
        )

        trained_models[name] = model
        results[name] = metrics

        print(f"F1: {metrics['F1']:.3f}")
        print(f"Precision: {metrics['Precision']:.3f}")
        print(f"Recall: {metrics['Recall']:.3f}")
        print(f"PR-AUC: {metrics['PR_AUC']:.3f}")
        print(f"Threshold: {threshold:.3f}")

    return trained_models, results





# models/temporal.py

import torch
import torch.nn as nn


class BiGRU(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.3
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.classifier = nn.Linear(
            hidden_size * 2,
            1
        )

    def forward(self, x):

        # x : (batch, sequence_length, features)

        output, _ = self.gru(x)

        # Une prédiction par fenêtre
        logits = self.classifier(output).squeeze(-1)

        return logits



class Chomp1d(nn.Module):
    """Supprime le padding ajouté à droite."""

    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dilation,
        dropout
    ):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.network = nn.Sequential(

            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation
            ),

            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation
            ),

            Chomp1d(padding),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

        self.activation = nn.ReLU()

    def forward(self, x):

        out = self.network(x)
        res = self.residual(x)

        return self.activation(out + res)


class TCN(nn.Module):

    def __init__(
        self,
        input_size,
        channels=(64, 64, 128),
        kernel_size=3,
        dropout=0.2
    ):
        super().__init__()

        layers = []

        in_channels = input_size

        for i, out_channels in enumerate(channels):

            dilation = 2 ** i

            layers.append(
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    dilation,
                    dropout
                )
            )

            in_channels = out_channels

        self.tcn = nn.Sequential(*layers)
        self.classifier = nn.Conv1d(in_channels, 1, 1)

    def forward(self, x):

        # (batch, time, features)
        # Conv1d attend (batch, features, time)

        x = x.transpose(1, 2)

        output = self.tcn(x)

        logits = self.classifier(output)

        return logits.squeeze(1)



from torch.utils.data import DataLoader, TensorDataset
import copy


def train_temporal_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=40,
    batch_size=32,
    learning_rate=1e-3,
    device=None
):
    """
    X : (n_sequences, sequence_length, n_features)
    y : (n_sequences, sequence_length)
    """

    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    y_train = torch.as_tensor(y_train, dtype=torch.float32)

    X_val = torch.as_tensor(X_val, dtype=torch.float32)
    y_val = torch.as_tensor(y_val, dtype=torch.float32)

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Pondération pour gérer le déséquilibre des classes
    n_positive = y_train.sum()
    n_negative = y_train.numel() - n_positive

    if n_positive == 0:
        raise ValueError("Aucune fenêtre positive dans le train.")

    pos_weight = n_negative / n_positive

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(device)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):

        model.train()
        train_loss = 0

        for xb, yb in train_loader:

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            logits = model(xb)

            loss = criterion(logits, yb)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()

        with torch.no_grad():

            logits = model(X_val.to(device))

            val_loss = criterion(
                logits,
                y_val.to(device)
            ).item()

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 5 == 0:

            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train loss: {train_loss / len(train_loader):.4f} | "
                f"Val loss: {val_loss:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model
