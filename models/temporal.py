# models/temporal.py

import copy
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix
)


# ============================================================
# 1. BiGRU
# ============================================================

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

        self.classifier = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        # x : (batch, sequence_length, features)
        output, _ = self.gru(x)

        # Une prédiction par fenêtre
        logits = self.classifier(output).squeeze(-1)

        return logits


# ============================================================
# 2. TCN
# ============================================================

class Chomp1d(nn.Module):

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
        return self.activation(
            self.network(x) + self.residual(x)
        )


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
        # (batch, time, features) -> (batch, features, time)
        x = x.transpose(1, 2)

        output = self.tcn(x)
        logits = self.classifier(output)

        return logits.squeeze(1)


# ============================================================
# 3. SEUIL ET METRIQUES
# ============================================================

def find_best_threshold(y_true, probabilities):

    y_true = np.asarray(y_true).ravel()
    probabilities = np.asarray(probabilities).ravel()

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

    y_true = np.asarray(y_true).ravel()
    probabilities = np.asarray(probabilities).ravel()

    predictions = (probabilities >= threshold).astype(int)

    return {
        "F1": f1_score(y_true, predictions, zero_division=0),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "PR_AUC": average_precision_score(y_true, probabilities),
        "Threshold": threshold,
        "Confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist()
    }


# ============================================================
# 4. ENTRAINEMENT
# ============================================================

def train_temporal_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=40,
    batch_size=32,
    learning_rate=1e-3,
    patience=7,
    device=None
):
    """
    Entraîne un BiGRU ou un TCN.

    X : (nombre_sequences, longueur_sequence, nombre_features)
    y : (nombre_sequences, longueur_sequence)
    """

    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    y_train = torch.as_tensor(y_train, dtype=torch.float32)

    X_val = torch.as_tensor(X_val, dtype=torch.float32)
    y_val = torch.as_tensor(y_val, dtype=torch.float32)

    # Gestion du déséquilibre entre les classes
    n_positive = y_train.sum()
    n_negative = y_train.numel() - n_positive

    if n_positive == 0 or n_negative == 0:
        raise ValueError(
            "Le train doit contenir des fenêtres positives et négatives."
        )

    pos_weight = (n_negative / n_positive).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    train_dataset = TensorDataset(X_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(epochs):

        model.train()
        train_loss = 0.0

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
            val_logits = model(X_val.to(device))
            val_loss = criterion(
                val_logits,
                y_val.to(device)
            ).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train loss: {train_loss / len(train_loader):.4f} | "
                f"Val loss: {val_loss:.4f}"
            )

        # Arrêt anticipé si la validation ne s'améliore plus
        if epochs_without_improvement >= patience:
            print("Early stopping.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Probabilités de validation avec le meilleur modèle
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val.to(device))
        val_probabilities = torch.sigmoid(val_logits).cpu().numpy()

    threshold = find_best_threshold(y_val.numpy(), val_probabilities)

    val_metrics = evaluate_probabilities(
        y_val.numpy(),
        val_probabilities,
        threshold
    )

    return model, threshold, val_probabilities, val_metrics, device


def predict_temporal_model(model, X, device):
    """Calcule les probabilités pour les séquences fournies."""

    model.eval()

    X = torch.as_tensor(X, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.sigmoid(logits)

    return probabilities.cpu().numpy()