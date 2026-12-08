


import numpy as np
import pandas as pd




import torch
#prediction

def predict_classical(model, X):
    """
    Récupère les probabilités prédites par un modèle sklearn.
    """

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)

        # Transformation des scores en valeurs entre 0 et 1
        return 1 / (1 + np.exp(-scores))

    raise ValueError("Le modèle ne fournit pas de prédictions utilisables.")


def predict_temporal(model, X, batch_size=32, device=None):
    """
    Récupère les probabilités d'un modèle PyTorch.

    X : (n_sequences, sequence_length, n_features)

    Retour :
    (n_sequences, sequence_length)
    """

    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)
    model.eval()

    X = torch.as_tensor(X, dtype=torch.float32)

    all_probabilities = []

    with torch.no_grad():

        for i in range(0, len(X), batch_size):

            xb = X[i:i + batch_size].to(device)

            logits = model(xb)

            probabilities = torch.sigmoid(logits)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    if not all_probabilities:
        return np.empty((0, X.shape[1]))

    return np.concatenate(all_probabilities, axis=0)


# models/postprocessing.py


def probabilities_to_intervals(
    probabilities,
    window_starts,
    window_ends,
    threshold=0.5
):
    """
    Transforme les probabilités de chaque fenêtre en intervalles positifs.

    Retourne une liste de tuples (start, end).
    """

    probabilities = np.asarray(probabilities)
    window_starts = np.asarray(window_starts)
    window_ends = np.asarray(window_ends)

    if not (
        len(probabilities) == len(window_starts) == len(window_ends)
    ):
        raise ValueError("Les tableaux doivent avoir la même longueur.")

    if np.any(window_ends < window_starts):
        raise ValueError("Une fenêtre possède une fin avant son début.")

    positive = probabilities >= threshold

    intervals = []

    for i, is_positive in enumerate(positive):

        if not is_positive:
            continue

        intervals.append((
            float(window_starts[i]),
            float(window_ends[i])
        ))

    return intervals


def merge_intervals(intervals, max_gap=0.5):
    """
    Fusionne les intervalles séparés par un écart inférieur à max_gap.
    """

    if len(intervals) == 0:
        return []

    intervals = sorted(intervals, key=lambda x: x[0])

    merged = [list(intervals[0])]

    for start, end in intervals[1:]:

        previous = merged[-1]

        gap = start - previous[1]

        if gap <= max_gap:
            previous[1] = max(previous[1], end)

        else:
            merged.append([start, end])

    return [tuple(interval) for interval in merged]


def remove_short_intervals(intervals, min_duration=2.0):
    """
    Supprime les intervalles plus courts que min_duration.
    """

    return [
        (start, end)
        for start, end in intervals
        if end - start >= min_duration
    ]


def postprocess_predictions(
    probabilities,
    window_starts,
    window_ends,
    threshold=0.5,
    max_gap=0.5,
    min_duration=2.0
):
    """
    Pipeline complet de post-processing.

    Retourne un DataFrame contenant :
    start_s, end_s, duration_s
    """

    intervals = probabilities_to_intervals(
        probabilities,
        window_starts,
        window_ends,
        threshold
    )

    intervals = merge_intervals(
        intervals,
        max_gap=max_gap
    )

    intervals = remove_short_intervals(
        intervals,
        min_duration=min_duration
    )

    results = pd.DataFrame(
        intervals,
        columns=["start_s", "end_s"]
    )

    if len(results) > 0:
        results["duration_s"] = (
            results["end_s"] - results["start_s"]
        )

    else:
        results["duration_s"] = pd.Series(dtype=float)

    return results
