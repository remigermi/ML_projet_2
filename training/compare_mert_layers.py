"""Compare MERT layers 1-12 with grouped CV, then test the CV winner once.

The input is a directory of per-track NPZ shards from
``feature.extract_mert_layers``. Each layer uses the same five track-grouped
folds and the same model grid. Run from the repository root::

    python -m training.compare_mert_layers --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from training.temporal import smooth_predictions
from training.train_neural_cv import fit_model, predict_scores
from training.train_sklearn_cv import evaluation_metrics, preprocess_fold, split_development_test
from training.train_sklearn_gpu import KEYS, ROOT, choose_smoothing, choose_threshold, parse_names


MODEL_NAMES = ("logistic", "mlp", "temporal_cnn", "bigru")
DEFAULT_MODEL_NAMES = ("logistic", "mlp", "temporal_cnn")
LAYERS = 12
WIDTH = 1536


def load_parts(directory: Path, labels_path: Path) -> tuple[list[np.ndarray], pd.DataFrame, str]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No NPZ shards in {directory}")
    parts = []
    metadata = []
    tracks = set()
    feature_hash = hashlib.sha256()
    for path in paths:
        with np.load(path, allow_pickle=False) as part:
            track = str(part["track"])
            features = part["features"]
            window_id = part["window_id"]
            start = part["start_time"]
            end = part["end_time"]
            if track in tracks or features.ndim != 3 or features.shape[0] != LAYERS:
                raise ValueError(f"Duplicate track or invalid layers in {path}")
            if features.shape[2] != WIDTH or features.shape[1] != len(window_id):
                raise ValueError(f"Invalid feature shape in {path}: {features.shape}")
            if not (len(start) == len(end) == len(window_id)):
                raise ValueError(f"Invalid metadata length in {path}")
            if not np.array_equal(window_id, np.arange(len(window_id))):
                raise ValueError(f"Invalid window IDs in {path}")
            if not np.isfinite(features).all():
                raise ValueError(f"Non-finite MERT values in {path}")
            tracks.add(track)
            parts.append(features.copy())
            feature_hash.update(track.encode("utf-8"))
            feature_hash.update(features.tobytes())
            metadata.append(pd.DataFrame({"track": track, "window_id": window_id,
                                          "start_time": start, "end_time": end}))
    frame = pd.concat(metadata, ignore_index=True)
    labels = pd.read_csv(labels_path)
    if labels.duplicated(KEYS).any():
        raise ValueError("Duplicate label keys")
    frame = frame.merge(labels[KEYS + ["label"]], on=KEYS, how="left",
                        validate="one_to_one", sort=False)
    if frame["label"].isna().any() or len(frame) != len(labels):
        raise ValueError("Layer shards do not match all solo labels")
    if set(frame["label"].unique()) != {0, 1}:
        raise ValueError("Labels must contain both classes")
    return parts, frame, feature_hash.hexdigest()


def layer_matrix(parts: list[np.ndarray], layer: int) -> np.ndarray:
    return np.concatenate([part[layer - 1] for part in parts], axis=0).astype(np.float32)


def candidate_specs(names: list[str]) -> list[tuple[str, float | None]]:
    specs = []
    for name in names:
        if name == "logistic":
            specs.extend((name, alpha) for alpha in (1.0, 10.0, 100.0))
        else:
            specs.append((name, None))
    return specs


def fit_and_predict(name: str, parameter: float | None, train: np.ndarray,
                    y_train: np.ndarray, train_frame: pd.DataFrame,
                    validation: np.ndarray, val_frame: pd.DataFrame,
                    args: argparse.Namespace, device: torch.device):
    if name == "logistic":
        model = LogisticRegression(alpha=parameter, solver="lbfgs",
                                   class_weight="balanced", max_iter=500)
        started = time.perf_counter()
        model.fit(train, y_train)
        seconds = time.perf_counter() - started
        scores = model.predict_proba(validation)[:, 1].astype(np.float32)
    else:
        model, seconds = fit_model(name, train, y_train, train_frame,
                                   epochs=args.epochs, device=device,
                                   batch_windows=args.batch_windows,
                                   batch_tracks=args.batch_tracks, seed=42)
        scores = predict_scores(name, model, validation, val_frame, device,
                                args.batch_windows)
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores from {name}")
    return model, scores, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, default=ROOT / "data/mert_layer_parts")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/solo_labels.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data/split.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/layer_cv_results")
    parser.add_argument("--models", default=",".join(DEFAULT_MODEL_NAMES))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-windows", type=int, default=512)
    parser.add_argument("--batch-tracks", type=int, default=8)
    args = parser.parse_args()
    if args.folds < 2 or args.epochs < 1 or args.threads < 1:
        parser.error("--folds >= 2, --epochs >= 1, --threads >= 1 are required")
    names = parse_names(args.models, MODEL_NAMES)
    specs = candidate_specs(names)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    parts, frame, feature_digest = load_parts(args.parts_dir, args.labels)
    development, test = split_development_test(frame, args.split)
    # The split is a stable row partition; positions are needed to slice each layer.
    dev_rows = np.flatnonzero(frame["track"].isin(set(development["track"])).to_numpy())
    test_rows = np.flatnonzero(frame["track"].isin(set(test["track"])).to_numpy())
    y_dev = development["label"].to_numpy(dtype=np.int64)
    y_test = test["label"].to_numpy(dtype=np.int64)
    folds = list(StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42).split(
        development, y_dev, groups=development["track"]
    ))
    fold_ids = np.full(len(development), -1, dtype=np.int16)
    for fold, (train_rows, val_rows) in enumerate(folds, 1):
        if set(y_dev[train_rows]) != {0, 1} or set(y_dev[val_rows]) != {0, 1}:
            raise ValueError(f"Fold {fold} is missing a class")
        if set(development.iloc[train_rows].track) & set(development.iloc[val_rows].track):
            raise ValueError(f"Track leakage in fold {fold}")
        fold_ids[val_rows] = fold
    if (fold_ids < 0).any():
        raise ValueError("Incomplete fold assignment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "layer_cache"
    cache_dir.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(frame[KEYS + ["label"]],
                                                            index=False).values.tobytes()).hexdigest()
    signature = {"models": specs, "folds": args.folds, "epochs": args.epochs,
                 "device": device_name, "fingerprint": fingerprint,
                 "feature_digest": feature_digest}
    print(f"{len(parts)} tracks, {len(frame)} windows, {len(specs)} candidates/layer, "
          f"device={device_name}", flush=True)
    all_results = []
    all_fold_results = []
    best = None
    for layer in range(1, LAYERS + 1):
        cache = cache_dir / f"layer_{layer:02d}.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                if json.loads(str(saved["signature"])) != json.loads(json.dumps(signature)):
                    raise ValueError(f"Cache settings changed: {cache}; use a new output directory")
                oof = saved["oof"]
                aps = saved["aps"]
                seconds = saved["seconds"]
            if oof.shape != (len(specs), len(development)) or aps.shape != (len(specs), len(folds)):
                raise ValueError(f"Invalid cached results in {cache}")
            print(f"Layer {layer}/12: resumed", flush=True)
        else:
            matrix = layer_matrix(parts, layer)[dev_rows]
            oof = np.full((len(specs), len(development)), np.nan, dtype=np.float32)
            aps = np.empty((len(specs), len(folds)), dtype=np.float64)
            seconds = np.empty_like(aps)
            for fold_index, (train_rows, val_rows) in enumerate(folds):
                fold_cache = cache_dir / f"layer_{layer:02d}_fold_{fold_index + 1:02d}.npz"
                if fold_cache.exists():
                    with np.load(fold_cache, allow_pickle=False) as saved:
                        if (json.loads(str(saved["signature"])) != json.loads(json.dumps(signature))
                                or not np.array_equal(saved["rows"], val_rows)):
                            raise ValueError(f"Stale fold cache: {fold_cache}")
                        fold_scores = saved["scores"]
                        fold_aps = saved["aps"]
                        fold_seconds = saved["seconds"]
                    if fold_scores.shape != (len(specs), len(val_rows)):
                        raise ValueError(f"Invalid fold scores: {fold_cache}")
                else:
                    train, validation, _, _ = preprocess_fold(matrix[train_rows], matrix[val_rows])
                    train = np.ascontiguousarray(train, dtype=np.float32)
                    validation = np.ascontiguousarray(validation, dtype=np.float32)
                    train_frame = development.iloc[train_rows].reset_index(drop=True)
                    val_frame = development.iloc[val_rows].reset_index(drop=True)
                    fold_scores = np.empty((len(specs), len(val_rows)), dtype=np.float32)
                    fold_aps = np.empty(len(specs), dtype=np.float64)
                    fold_seconds = np.empty(len(specs), dtype=np.float64)
                    for index, (name, parameter) in enumerate(specs):
                        _, values, duration = fit_and_predict(
                            name, parameter, train, y_dev[train_rows], train_frame,
                            validation, val_frame, args, device,
                        )
                        fold_scores[index] = values
                        fold_aps[index] = average_precision_score(y_dev[val_rows], values)
                        fold_seconds[index] = duration
                    temporary_fold = fold_cache.with_suffix(".npz.tmp")
                    with temporary_fold.open("wb") as file:
                        np.savez_compressed(file, signature=json.dumps(signature), rows=val_rows,
                                            scores=fold_scores, aps=fold_aps, seconds=fold_seconds)
                    os.replace(temporary_fold, fold_cache)
                oof[:, val_rows] = fold_scores
                aps[:, fold_index] = fold_aps
                seconds[:, fold_index] = fold_seconds
                print(f"Layer {layer}/12, fold {fold_index + 1}/{args.folds}: "
                      f"AP={fold_aps.max():.4f}", flush=True)
            if not np.isfinite(oof).all():
                raise ValueError(f"Incomplete OOF scores for layer {layer}")
            temporary = cache.with_suffix(".npz.tmp")
            with temporary.open("wb") as file:
                np.savez_compressed(file, signature=json.dumps(signature), oof=oof,
                                    aps=aps, seconds=seconds)
            os.replace(temporary, cache)
            del matrix
        for index, (name, parameter) in enumerate(specs):
            result = {"layer": layer, "model": name, "parameter": parameter,
                      "mean_fold_average_precision": float(aps[index].mean()),
                      "std_fold_average_precision": float(aps[index].std()),
                      "pooled_oof_average_precision": float(average_precision_score(y_dev, oof[index]))}
            all_results.append(result)
            for fold in range(args.folds):
                all_fold_results.append({"layer": layer, "model": name,
                                         "parameter": parameter, "fold": fold + 1,
                                         "val_average_precision": float(aps[index, fold]),
                                         "fit_seconds": round(float(seconds[index, fold]), 2),
                                         "val_tracks": development.iloc[folds[fold][1]].track.nunique()})
            if best is None or result["mean_fold_average_precision"] > best["mean_fold_average_precision"]:
                best = dict(result, oof=oof[index].copy())
        pd.DataFrame(all_results).sort_values("mean_fold_average_precision", ascending=False).to_csv(
            args.output_dir / "layer_cv_results.csv", index=False)
        pd.DataFrame(all_fold_results).to_csv(args.output_dir / "layer_fold_results.csv", index=False)
    assert best is not None
    results = pd.DataFrame(all_results)
    summary = results.loc[results.groupby("layer")["mean_fold_average_precision"].idxmax()].sort_values("layer")
    summary.to_csv(args.output_dir / "layer_summary.csv", index=False)
    threshold = choose_threshold(y_dev, best["oof"])
    smoothing, smoothing_grid = choose_smoothing(y_dev, best["oof"], development[KEYS], threshold)
    smooth_args = {key: smoothing[key] for key in ("max_gap_windows", "min_run_windows")}
    raw_oof = (best["oof"] >= threshold).astype(np.int8)
    smooth_oof = smooth_predictions(raw_oof, development[KEYS], **smooth_args)
    matrix = layer_matrix(parts, best["layer"])
    full_train, heldout, imputer, scaler = preprocess_fold(matrix[dev_rows], matrix[test_rows])
    full_train = np.ascontiguousarray(full_train, dtype=np.float32)
    heldout = np.ascontiguousarray(heldout, dtype=np.float32)
    model, test_scores, final_seconds = fit_and_predict(
        best["model"], best["parameter"], full_train, y_dev, development,
        heldout, test, args, device,
    )
    raw_test = (test_scores >= threshold).astype(np.int8)
    smooth_test = smooth_predictions(raw_test, test[KEYS], **smooth_args)
    metrics = {"cv_folds": args.folds, "epochs": args.epochs, "device": device_name,
               "development_tracks": development.track.nunique(), "test_tracks": test.track.nunique(),
               "development_windows": len(development), "test_windows": len(test),
               "selected_layer": best["layer"], "selected_model": best["model"],
               "selected_parameter": best["parameter"],
               "selection_metric": "mean_fold_average_precision",
               "cv_mean_average_precision": best["mean_fold_average_precision"],
               "cv_std_average_precision": best["std_fold_average_precision"],
               "cv_pooled_oof_average_precision": best["pooled_oof_average_precision"],
               "threshold": threshold, "smoothing": smooth_args,
               "cv_raw": evaluation_metrics(y_dev, raw_oof),
               "cv_smoothed": evaluation_metrics(y_dev, smooth_oof),
               "test_average_precision": float(average_precision_score(y_test, test_scores)),
               "test_raw": evaluation_metrics(y_test, raw_test),
               "test_smoothed": evaluation_metrics(y_test, smooth_test),
               "final_fit_seconds": round(final_seconds, 2)}
    smoothing_grid.to_csv(args.output_dir / "smoothing_cv.csv", index=False)
    oof_frame = development[KEYS + ["label"]].copy()
    oof_frame["fold"] = fold_ids
    oof_frame["score"] = best["oof"]
    oof_frame["raw_prediction"] = raw_oof
    oof_frame["prediction"] = smooth_oof
    oof_frame.to_csv(args.output_dir / "oof_predictions.csv", index=False, float_format="%.17g")
    test_frame = test[KEYS + ["label"]].copy()
    test_frame["score"] = test_scores
    test_frame["raw_prediction"] = raw_test
    test_frame["prediction"] = smooth_test
    test_frame.to_csv(args.output_dir / "test_predictions.csv", index=False, float_format="%.17g")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    artifact = {"model_name": best["model"], "layer": best["layer"],
                "parameter": best["parameter"], "imputer": imputer, "scaler": scaler,
                "threshold": threshold, "smoothing": smooth_args}
    if best["model"] == "logistic":
        artifact["model"] = model
    else:
        artifact["model_state"] = {key: value.detach().cpu().numpy().copy()
                                   for key, value in model.state_dict().items()}
    joblib.dump(artifact, args.output_dir / "model.joblib")
    print(f"Selected layer {best['layer']} {best['model']} {best['parameter']}: "
          f"CV AP={best['mean_fold_average_precision']:.4f}; "
          f"test AP={metrics['test_average_precision']:.4f}", flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available

    refresh_report_if_available()
