"""Train scikit-learn solo classifiers on CPU or CUDA via the Array API.

Run from the repository root with::

    python -m training.train_sklearn_gpu --device cuda

scikit-learn's Array API support is experimental. The GPU path requires
scikit-learn >= 1.10 and a CUDA-enabled PyTorch installation.
"""

from __future__ import annotations

import os

# Must be set before importing scipy or scikit-learn.
os.environ["SCIPY_ARRAY_API"] = "1"

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn import config_context
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.utils._array_api import move_estimator_to

from training.temporal import smooth_predictions


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["track", "window_id", "start_time", "end_time"]
META = set(KEYS + ["label"])
FEATURE_SETS = ("classical", "mert", "combined")
MODEL_NAMES = ("logistic", "ridge", "gaussian_nb")


def parse_names(value: str, allowed: tuple[str, ...]) -> list[str]:
    names = [item.strip() for item in value.split(",") if item.strip()]
    invalid = set(names) - set(allowed)
    if not names or invalid:
        raise ValueError(f"Choose comma-separated values from {allowed}; invalid: {sorted(invalid)}")
    return list(dict.fromkeys(names))


def load_frame(path: Path) -> pd.DataFrame:
    columns = pd.read_csv(path, nrows=0).columns
    required = META
    if not required.issubset(columns):
        raise ValueError(f"Missing columns in {path}: {sorted(required - set(columns))}")
    dtypes = {name: np.float32 for name in columns if name not in META}
    dtypes["label"] = np.int8
    frame = pd.read_csv(path, dtype=dtypes)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate window identifiers")
    if set(frame["label"].unique()) != {0, 1}:
        raise ValueError("Labels must contain both 0 and 1")
    return frame


def split_indices(frame: pd.DataFrame, path: Path, sample_rows: int | None) -> dict[str, np.ndarray]:
    split = json.loads(path.read_text(encoding="utf-8"))
    track_sets = {name: set(split[name]) for name in ("train", "val", "test")}
    if any(track_sets[a] & track_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Track leakage between train, validation, and test")
    if set(frame["track"]) != set().union(*track_sets.values()):
        raise ValueError("Split tracks do not match feature tracks")

    labels = frame["label"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(42)
    indices = {}
    for name, tracks in track_sets.items():
        rows = np.flatnonzero(frame["track"].isin(tracks).to_numpy())
        if sample_rows is not None:
            selected = []
            for label in (0, 1):
                choices = rows[labels[rows] == label]
                selected.extend(rng.choice(choices, size=min(sample_rows // 2, len(choices)), replace=False))
            rows = np.sort(np.asarray(selected, dtype=np.int64))
        if set(labels[rows]) != {0, 1}:
            raise ValueError(f"{name} must contain both labels")
        indices[name] = rows
    return indices


def build_model(name: str, parameter: float):
    if name == "logistic":
        return LogisticRegression(alpha=parameter, solver="lbfgs", class_weight="balanced", max_iter=500)
    if name == "ridge":
        # scikit-learn's class_weight path converts y with NumPy and therefore
        # fails when y is a CUDA tensor. Ridge itself supports Array API CUDA.
        return RidgeClassifier(alpha=parameter, solver="cholesky")
    if name == "gaussian_nb":
        return GaussianNB(var_smoothing=parameter)
    raise ValueError(name)


def model_grid(name: str) -> list[float]:
    return {
        "logistic": [100.0, 10.0, 1.0],
        "ridge": [1.0, 10.0, 100.0],
        "gaussian_nb": [1e-9],
    }[name]


def scores(model, features: torch.Tensor) -> np.ndarray:
    with config_context(array_api_dispatch=True):
        if hasattr(model, "predict_proba"):
            result = model.predict_proba(features)[:, 1]
        else:
            result = model.decision_function(features)
    return result.detach().cpu().numpy().ravel()


def choose_threshold(labels: np.ndarray, values: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, values)
    if not len(thresholds):
        raise ValueError("No validation thresholds available")
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def choose_smoothing(
    labels: np.ndarray,
    values: np.ndarray,
    metadata: pd.DataFrame,
    threshold: float,
) -> tuple[dict, pd.DataFrame]:
    """Select a small smoothing grid by validation F1 at the fixed threshold."""
    raw = (values >= threshold).astype(np.int8)
    candidates = []
    best = None
    for max_gap in (0, 1, 2):
        for min_run in (1, 2, 3):
            predicted = smooth_predictions(raw, metadata, max_gap, min_run)
            result = {
                "max_gap_windows": max_gap,
                "min_run_windows": min_run,
                "validation_f1": float(f1_score(labels, predicted)),
                "validation_precision": float(precision_score(labels, predicted, zero_division=0)),
                "validation_recall": float(recall_score(labels, predicted, zero_division=0)),
            }
            candidates.append(result)
            # The grid starts with no smoothing. Keep the simpler setting on a tie.
            if best is None or result["validation_f1"] > best["validation_f1"] + 1e-12:
                best = result
    assert best is not None
    return best, pd.DataFrame(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/all_features.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data/split.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/sklearn_gpu")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--feature-sets", default=",".join(FEATURE_SETS))
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--sample-rows-per-split", type=int, default=None, help="Small balanced smoke test")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab.")
    if args.sample_rows_per_split is not None and args.sample_rows_per_split < 4:
        parser.error("--sample-rows-per-split must be at least 4")
    feature_sets = parse_names(args.feature_sets, FEATURE_SETS)
    model_names = parse_names(args.models, MODEL_NAMES)
    frame = load_frame(args.data)
    indices = split_indices(frame, args.split, args.sample_rows_per_split)
    y = frame["label"].to_numpy(dtype=np.int64)
    for name, rows in indices.items():
        print(f"{name}: {len(rows)} windows, {int(y[rows].sum())} solos", flush=True)
    print(f"scikit-learn {sklearn.__version__}, PyTorch {torch.__version__}, device {args.device}", flush=True)

    classical = [name for name in frame.columns if name not in META and not name.startswith("mert_")]
    mert = [name for name in frame.columns if name.startswith("mert_")]
    if not classical or not mert:
        raise ValueError("Both classical and MERT feature columns are required")
    columns_by_set = {"classical": classical, "mert": mert, "combined": classical + mert}

    results = []
    best = None
    device = torch.device(args.device)
    for feature_set in feature_sets:
        columns = columns_by_set[feature_set]
        print(f"Feature set {feature_set}: {len(columns)} columns", flush=True)
        train = frame.iloc[indices["train"]][columns].to_numpy(dtype=np.float32)
        val = frame.iloc[indices["val"]][columns].to_numpy(dtype=np.float32)
        train[~np.isfinite(train)] = np.nan
        val[~np.isfinite(val)] = np.nan
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        train = imputer.fit_transform(train)
        val = imputer.transform(val)
        scaler = StandardScaler()
        train = scaler.fit_transform(train)
        val = scaler.transform(val)
        x_train = torch.as_tensor(np.ascontiguousarray(train), dtype=torch.float32, device=device)
        x_val = torch.as_tensor(np.ascontiguousarray(val), dtype=torch.float32, device=device)
        y_train = torch.as_tensor(y[indices["train"]], dtype=torch.int64, device=device)

        for model_name in model_names:
            for parameter in model_grid(model_name):
                model = build_model(model_name, parameter)
                started = time.perf_counter()
                with config_context(array_api_dispatch=True):
                    model.fit(x_train, y_train)
                fitted_array = model.coef_ if hasattr(model, "coef_") else model.theta_
                if not isinstance(fitted_array, torch.Tensor) or fitted_array.device.type != args.device:
                    raise RuntimeError(f"{model_name} did not train on the requested {args.device} device")
                values = scores(model, x_val)
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite validation scores from {model_name}")
                ap = float(average_precision_score(y[indices["val"]], values))
                elapsed = time.perf_counter() - started
                parameter_name = "var_smoothing" if model_name == "gaussian_nb" else "alpha"
                result = {"feature_set": feature_set, "model": model_name,
                          "parameter_name": parameter_name, "parameter": parameter,
                          "val_average_precision": ap, "fit_and_score_seconds": round(elapsed, 2)}
                results.append(result)
                print(f"  {model_name} {parameter:g}: val AP={ap:.4f} ({elapsed:.1f}s)", flush=True)
                if best is None or ap > best["val_average_precision"]:
                    best = dict(result, estimator=model, imputer=imputer, scaler=scaler,
                                columns=columns, val_scores=values)

        del x_train, x_val, y_train
        if args.device == "cuda":
            torch.cuda.empty_cache()

    assert best is not None
    val_labels = y[indices["val"]]
    threshold = choose_threshold(val_labels, best["val_scores"])
    val_metadata = frame.iloc[indices["val"]][KEYS]
    smoothing, smoothing_trials = choose_smoothing(
        val_labels, best["val_scores"], val_metadata, threshold
    )
    test = frame.iloc[indices["test"]][best["columns"]].to_numpy(dtype=np.float32)
    test[~np.isfinite(test)] = np.nan
    test = best["scaler"].transform(best["imputer"].transform(test))
    x_test = torch.as_tensor(np.ascontiguousarray(test), dtype=torch.float32, device=device)
    test_scores = scores(best["estimator"], x_test)
    test_labels = y[indices["test"]]
    test_metadata = frame.iloc[indices["test"]][KEYS]
    test_raw_predictions = (test_scores >= threshold).astype(np.int8)
    test_predictions = smooth_predictions(
        test_raw_predictions, test_metadata,
        smoothing["max_gap_windows"], smoothing["min_run_windows"],
    )
    metrics = {
        "selected_feature_set": best["feature_set"], "selected_model": best["model"],
        "selected_parameter": best["parameter"], "validation_average_precision": best["val_average_precision"],
        "validation_raw_f1": float(f1_score(val_labels, best["val_scores"] >= threshold)),
        "validation_f1": smoothing["validation_f1"],
        "smoothing": {"max_gap_windows": smoothing["max_gap_windows"],
                      "min_run_windows": smoothing["min_run_windows"]},
        "threshold": threshold, "test_average_precision": float(average_precision_score(test_labels, test_scores)),
        "test_raw_f1": float(f1_score(test_labels, test_raw_predictions)),
        "test_raw_precision": float(precision_score(test_labels, test_raw_predictions, zero_division=0)),
        "test_raw_recall": float(recall_score(test_labels, test_raw_predictions, zero_division=0)),
        "test_raw_confusion_matrix": confusion_matrix(test_labels, test_raw_predictions, labels=[0, 1]).tolist(),
        "test_f1": float(f1_score(test_labels, test_predictions)),
        "test_precision": float(precision_score(test_labels, test_predictions, zero_division=0)),
        "test_recall": float(recall_score(test_labels, test_predictions, zero_division=0)),
        "test_confusion_matrix": confusion_matrix(test_labels, test_predictions, labels=[0, 1]).tolist(),
        "test_prevalence": float(test_labels.mean()),
        "n_test_windows": len(test_labels), "n_features": len(best["columns"]),
        "sklearn_version": sklearn.__version__, "torch_version": torch.__version__, "training_device": args.device,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).sort_values("val_average_precision", ascending=False).to_csv(
        args.output_dir / "validation_results.csv", index=False)
    smoothing_trials.to_csv(args.output_dir / "smoothing_validation.csv", index=False)
    predictions = frame.iloc[indices["test"]][KEYS].copy()
    predictions["label"] = test_labels
    predictions["score"] = test_scores
    predictions["raw_prediction"] = test_raw_predictions
    predictions["prediction"] = test_predictions
    predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    with config_context(array_api_dispatch=True):
        estimator_cpu = move_estimator_to(best["estimator"], np, device="cpu")
    joblib.dump({"model": estimator_cpu, "imputer": best["imputer"], "scaler": best["scaler"],
                 "feature_columns": best["columns"], "threshold": threshold,
                 "feature_set": best["feature_set"], "smoothing": metrics["smoothing"]},
                args.output_dir / "model.joblib")
    print("Selected:", best["feature_set"], best["model"], best["parameter"], flush=True)
    print("Smoothing:", metrics["smoothing"], "validation F1:",
          round(metrics["validation_raw_f1"], 4), "->", round(metrics["validation_f1"], 4), flush=True)
    print("Test AP:", round(metrics["test_average_precision"], 4),
          "F1:", round(metrics["test_raw_f1"], 4), "->", round(metrics["test_f1"], 4), flush=True)
    print("Saved results to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available

    refresh_report_if_available()
