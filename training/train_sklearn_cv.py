"""Five-fold, track-grouped cross-validation for solo classification.

The 70 train and 15 validation tracks in data/split.json form the development
set. The 15 test tracks remain outside every fold. Run from the repo root::

    .venv/Scripts/python -m training.train_sklearn_cv
"""

from __future__ import annotations

import os

# Required before importing scipy or scikit-learn through the shared module.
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
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils._array_api import move_estimator_to

from training.temporal import smooth_predictions
from training.train_sklearn_gpu import (
    FEATURE_SETS,
    KEYS,
    META,
    MODEL_NAMES as LINEAR_MODEL_NAMES,
    ROOT,
    build_model,
    choose_smoothing,
    choose_threshold,
    load_frame,
    model_grid,
    parse_names,
    scores,
)


BOOSTING_MODEL_NAMES = ("xgboost", "lightgbm")
MODEL_NAMES = LINEAR_MODEL_NAMES + BOOSTING_MODEL_NAMES


def cv_model_grid(name: str) -> list[float]:
    # Compare two tree complexities while keeping the number of trees fixed.
    if name == "xgboost":
        return [3.0, 5.0]  # max_depth
    if name == "lightgbm":
        return [7.0, 15.0]  # num_leaves
    return model_grid(name)


def build_cv_model(name: str, parameter: float, threads: int):
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install xgboost: python -m pip install xgboost") from exc
        return XGBClassifier(
            n_estimators=160, learning_rate=0.05, max_depth=int(parameter),
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=5.0, tree_method="hist", eval_metric="logloss",
            n_jobs=threads, random_state=42,
        )
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("Install lightgbm: python -m pip install lightgbm") from exc
        return LGBMClassifier(
            n_estimators=160, learning_rate=0.05, num_leaves=int(parameter),
            min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=5.0, verbosity=-1,
            n_jobs=threads, random_state=42,
        )
    return build_model(name, parameter)


def split_development_test(frame: pd.DataFrame, split_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_tracks, val_tracks, test_tracks = (set(split[name]) for name in ("train", "val", "test"))
    if train_tracks & val_tracks or train_tracks & test_tracks or val_tracks & test_tracks:
        raise ValueError("Track leakage in split.json")
    if set(frame["track"]) != train_tracks | val_tracks | test_tracks:
        raise ValueError("Split tracks do not match data tracks")
    development = frame[frame["track"].isin(train_tracks | val_tracks)].reset_index(drop=True)
    test = frame[frame["track"].isin(test_tracks)].reset_index(drop=True)
    return development, test


def preprocess_fold(
    train: np.ndarray, validation: np.ndarray
) -> tuple[np.ndarray, np.ndarray, SimpleImputer, StandardScaler]:
    train = train.copy()
    validation = validation.copy()
    train[~np.isfinite(train)] = np.nan
    validation[~np.isfinite(validation)] = np.nan
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train = imputer.fit_transform(train)
    validation = imputer.transform(validation)
    scaler = StandardScaler()
    return scaler.fit_transform(train), scaler.transform(validation), imputer, scaler


def fit_and_score(
    model_name: str,
    parameter: float,
    train: np.ndarray,
    y_train: np.ndarray,
    validation: np.ndarray,
    threads: int = 4,
) -> tuple[object, np.ndarray, float]:
    model = build_cv_model(model_name, parameter, threads)
    if model_name in BOOSTING_MODEL_NAMES:
        started = time.perf_counter()
        model.fit(train, y_train)
        values = np.asarray(model.predict_proba(validation)[:, 1])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite scores from {model_name}")
        return model, values, time.perf_counter() - started
    x_train = torch.as_tensor(np.ascontiguousarray(train), dtype=torch.float32, device="cpu")
    x_val = torch.as_tensor(np.ascontiguousarray(validation), dtype=torch.float32, device="cpu")
    y_tensor = torch.as_tensor(y_train, dtype=torch.int64, device="cpu")
    started = time.perf_counter()
    with config_context(array_api_dispatch=True):
        model.fit(x_train, y_tensor)
    fitted_array = model.coef_ if hasattr(model, "coef_") else model.theta_
    if not isinstance(fitted_array, torch.Tensor) or fitted_array.device.type != "cpu":
        raise RuntimeError(f"{model_name} did not train with Array API tensors")
    values = scores(model, x_val)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite scores from {model_name}")
    return model, values, time.perf_counter() - started


def evaluation_metrics(labels: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "f1": float(f1_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/all_features.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data/split.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/cv_results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--feature-sets", default=",".join(FEATURE_SETS))
    parser.add_argument("--models", default=",".join(LINEAR_MODEL_NAMES),
                        help="Comma-separated models; boosting choices: xgboost,lightgbm")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads per boosting fit")
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    feature_sets = parse_names(args.feature_sets, FEATURE_SETS)
    model_names = parse_names(args.models, MODEL_NAMES)

    frame = load_frame(args.data)
    development, test = split_development_test(frame, args.split)
    y_dev = development["label"].to_numpy(dtype=np.int64)
    y_test = test["label"].to_numpy(dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    folds = list(splitter.split(development, y_dev, groups=development["track"]))
    fold_ids = np.full(len(development), -1, dtype=np.int16)
    for fold, (train_rows, val_rows) in enumerate(folds):
        if set(y_dev[train_rows]) != {0, 1} or set(y_dev[val_rows]) != {0, 1}:
            raise ValueError(f"Fold {fold + 1} does not contain both classes")
        if set(development.iloc[train_rows]["track"]) & set(development.iloc[val_rows]["track"]):
            raise ValueError(f"Track leakage in fold {fold + 1}")
        if (fold_ids[val_rows] >= 0).any():
            raise ValueError(f"Development windows appear in multiple folds at fold {fold + 1}")
        fold_ids[val_rows] = fold + 1
        print(f"Fold {fold + 1}: {len(train_rows)} train, {len(val_rows)} validation windows, "
              f"{development.iloc[val_rows]['track'].nunique()} validation tracks", flush=True)
    if (fold_ids < 0).any():
        raise ValueError("Some development windows received no out-of-fold prediction")
    print(f"Development: {development.track.nunique()} tracks, {len(development)} windows; "
          f"test: {test.track.nunique()} tracks, {len(test)} windows", flush=True)

    classical = [name for name in development.columns if name not in META and not name.startswith("mert_")]
    mert = [name for name in development.columns if name.startswith("mert_")]
    if not classical or not mert:
        raise ValueError("Both classical and MERT feature columns are required")
    columns_by_set = {"classical": classical, "mert": mert, "combined": classical + mert}
    candidate_specs = [(model_name, parameter) for model_name in model_names for parameter in cv_model_grid(model_name)]
    candidate_results = []
    fold_results = []
    best = None

    for feature_set in feature_sets:
        columns = columns_by_set[feature_set]
        features = development[columns].to_numpy(dtype=np.float32)
        oof = {spec: np.full(len(development), np.nan, dtype=np.float32) for spec in candidate_specs}
        ap_by_spec = {spec: [] for spec in candidate_specs}
        print(f"Feature set {feature_set}: {len(columns)} columns", flush=True)

        for fold, (train_rows, val_rows) in enumerate(folds, start=1):
            x_train, x_val, _, _ = preprocess_fold(features[train_rows], features[val_rows])
            for model_name, parameter in candidate_specs:
                _, values, seconds = fit_and_score(model_name, parameter, x_train, y_dev[train_rows], x_val,
                                                   args.threads)
                spec = (model_name, parameter)
                oof[spec][val_rows] = values
                ap = float(average_precision_score(y_dev[val_rows], values))
                ap_by_spec[spec].append(ap)
                fold_results.append({"feature_set": feature_set, "model": model_name,
                                     "parameter": parameter, "fold": fold,
                                     "val_average_precision": ap, "fit_and_score_seconds": round(seconds, 2),
                                     "val_tracks": development.iloc[val_rows]["track"].nunique(),
                                     "val_windows": len(val_rows),
                                     "val_prevalence": float(y_dev[val_rows].mean())})
            print(f"  fold {fold}/{args.folds} complete", flush=True)

        for model_name, parameter in candidate_specs:
            spec = (model_name, parameter)
            values = oof[spec]
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete out-of-fold predictions for {feature_set} {spec}")
            mean_ap = float(np.mean(ap_by_spec[spec]))
            result = {"feature_set": feature_set, "model": model_name,
                      "parameter_name": {"gaussian_nb": "var_smoothing", "xgboost": "max_depth",
                                         "lightgbm": "num_leaves"}.get(model_name, "alpha"),
                      "parameter": parameter, "mean_fold_average_precision": mean_ap,
                      "std_fold_average_precision": float(np.std(ap_by_spec[spec])),
                      "pooled_oof_average_precision": float(average_precision_score(y_dev, values))}
            candidate_results.append(result)
            print(f"  {model_name} {parameter:g}: mean fold AP={mean_ap:.4f}, "
                  f"OOF AP={result['pooled_oof_average_precision']:.4f}", flush=True)
            if best is None or mean_ap > best["mean_fold_average_precision"]:
                best = dict(result, columns=columns, oof_scores=values.copy())

    assert best is not None
    threshold = choose_threshold(y_dev, best["oof_scores"])
    smoothing, smoothing_grid = choose_smoothing(
        y_dev, best["oof_scores"], development[KEYS], threshold
    )
    raw_oof = (best["oof_scores"] >= threshold).astype(np.int8)
    smoothed_oof = smooth_predictions(raw_oof, development[KEYS], **{
        "max_gap_windows": smoothing["max_gap_windows"],
        "min_run_windows": smoothing["min_run_windows"],
    })

    columns = best["columns"]
    full_train, test_features, imputer, scaler = preprocess_fold(
        development[columns].to_numpy(dtype=np.float32),
        test[columns].to_numpy(dtype=np.float32),
    )
    model, test_scores, final_fit_seconds = fit_and_score(
        best["model"], best["parameter"], full_train, y_dev, test_features, args.threads
    )
    raw_test = (test_scores >= threshold).astype(np.int8)
    smoothed_test = smooth_predictions(raw_test, test[KEYS], **{
        "max_gap_windows": smoothing["max_gap_windows"],
        "min_run_windows": smoothing["min_run_windows"],
    })

    metrics = {
        "cv_folds": args.folds, "development_tracks": development.track.nunique(),
        "test_tracks": test.track.nunique(), "development_windows": len(development),
        "test_windows": len(test), "selected_feature_set": best["feature_set"],
        "selected_model": best["model"], "selected_parameter": best["parameter"],
        "selection_metric": "mean_fold_average_precision",
        "cv_mean_average_precision": best["mean_fold_average_precision"],
        "cv_std_average_precision": best["std_fold_average_precision"],
        "cv_pooled_oof_average_precision": best["pooled_oof_average_precision"],
        "cv_raw": evaluation_metrics(y_dev, raw_oof),
        "cv_smoothed": evaluation_metrics(y_dev, smoothed_oof),
        "threshold": threshold,
        "smoothing": {"max_gap_windows": smoothing["max_gap_windows"],
                      "min_run_windows": smoothing["min_run_windows"]},
        "test_average_precision": float(average_precision_score(y_test, test_scores)),
        "test_raw": evaluation_metrics(y_test, raw_test),
        "test_smoothed": evaluation_metrics(y_test, smoothed_test),
        "test_prevalence": float(y_test.mean()),
        "final_fit_seconds": round(final_fit_seconds, 2),
        "sklearn_version": sklearn.__version__, "torch_version": torch.__version__,
        "xgboost_version": __import__("xgboost").__version__ if "xgboost" in model_names else None,
        "lightgbm_version": __import__("lightgbm").__version__ if "lightgbm" in model_names else None,
        "training_device": "cpu",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidate_results).sort_values("mean_fold_average_precision", ascending=False).to_csv(
        args.output_dir / "cv_results.csv", index=False
    )
    pd.DataFrame(fold_results).to_csv(args.output_dir / "cv_fold_results.csv", index=False)
    smoothing_grid.to_csv(args.output_dir / "smoothing_cv.csv", index=False)
    oof_frame = development[KEYS + ["label"]].copy()
    oof_frame["fold"] = fold_ids
    oof_frame["score"] = best["oof_scores"]
    oof_frame["raw_prediction"] = raw_oof
    oof_frame["prediction"] = smoothed_oof
    oof_frame.to_csv(args.output_dir / "oof_predictions.csv", index=False, float_format="%.17g")
    test_frame = test[KEYS + ["label"]].copy()
    test_frame["score"] = test_scores
    test_frame["raw_prediction"] = raw_test
    test_frame["prediction"] = smoothed_test
    test_frame.to_csv(args.output_dir / "test_predictions.csv", index=False, float_format="%.17g")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)
    if best["model"] in BOOSTING_MODEL_NAMES:
        estimator_cpu = model
    else:
        with config_context(array_api_dispatch=True):
            estimator_cpu = move_estimator_to(model, np, device="cpu")
    joblib.dump({"model": estimator_cpu, "imputer": imputer, "scaler": scaler,
                 "feature_columns": columns, "threshold": threshold,
                 "feature_set": best["feature_set"], "smoothing": metrics["smoothing"]},
                args.output_dir / "model.joblib")
    print(f"Selected: {best['feature_set']} {best['model']} {best['parameter']:g}; "
          f"mean CV AP={best['mean_fold_average_precision']:.4f}", flush=True)
    print(f"CV F1: {metrics['cv_raw']['f1']:.4f} -> {metrics['cv_smoothed']['f1']:.4f}; "
          f"smoothing={metrics['smoothing']}", flush=True)
    print(f"Test AP={metrics['test_average_precision']:.4f}; "
          f"F1: {metrics['test_raw']['f1']:.4f} -> {metrics['test_smoothed']['f1']:.4f}", flush=True)
    print(f"Saved {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available

    refresh_report_if_available()
