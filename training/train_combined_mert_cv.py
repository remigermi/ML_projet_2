"""Compare seven solo classifiers on all 12 MERT layers with grouped CV.

The combined dataset index is built by ``python -m data.build_combined_mert``.
Each candidate/fold is cached so long runs can resume after interruption.
Only the CV winner is fitted on the full development set and scored on test.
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
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils._array_api import move_estimator_to

from training.temporal import smooth_predictions
from training.train_neural_cv import fit_model, predict_scores
from training.train_sklearn_cv import (
    BOOSTING_MODEL_NAMES, cv_model_grid, evaluation_metrics, fit_and_score,
    preprocess_fold, split_development_test,
)
from training.train_sklearn_gpu import KEYS, ROOT, choose_smoothing, choose_threshold, parse_names


SKLEARN_NAMES = ("logistic", "ridge", "gaussian_nb", "xgboost", "lightgbm")
NEURAL_NAMES = ("mlp", "temporal_cnn", "bigru")
MODEL_NAMES = SKLEARN_NAMES + NEURAL_NAMES
DEFAULT_MODEL_NAMES = SKLEARN_NAMES + ("mlp", "temporal_cnn")


def parse_layers(value: str) -> list[int]:
    layers = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not layers or any(layer < 1 or layer > 12 for layer in layers):
        raise ValueError("--layers must be a comma-separated subset of 1..12")
    return list(dict.fromkeys(layers))


def load_index(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tracks = pd.read_csv(directory / "tracks.csv")
    frame = pd.read_csv(directory / "labels.csv", dtype={"label": np.int8})
    required = set(KEYS + ["source", "source_track", "group_id", "label"])
    if not required.issubset(frame) or frame.duplicated(KEYS).any():
        raise ValueError("Invalid combined label index")
    if set(frame.label) != {0, 1}:
        raise ValueError("Training labels must contain both classes")
    if tracks.track.duplicated().any() or set(frame.track) != set(tracks.loc[tracks.labeled_windows > 0, "track"]):
        raise ValueError("Track index does not match labeled tracks")
    return tracks, frame


def load_layer(tracks: pd.DataFrame, frame: pd.DataFrame, layer: int) -> np.ndarray:
    """Read one layer at a time; rows match labels.csv exactly."""
    by_track = {name: group for name, group in frame.groupby("track", sort=False)}
    pieces = []
    ordered_tracks = []
    for row in tracks.itertuples(index=False):
        group = by_track.get(row.track)
        if group is None:
            continue
        path = ROOT / row.path
        with np.load(path, allow_pickle=False) as part:
            if str(part["track"]) != row.source_track:
                raise ValueError(f"Source track mismatch in {path}")
            features = part["features"]
            if features.shape != (12, row.windows, 1536):
                raise ValueError(f"Invalid MERT array in {path}")
            ids = group.window_id.to_numpy(dtype=np.int64)
            if (ids < 0).any() or (ids >= row.windows).any():
                raise ValueError(f"Invalid label window IDs for {row.track}")
            piece = features[layer - 1, ids].astype(np.float32)
            if not np.isfinite(piece).all():
                raise ValueError(f"Non-finite MERT values in {path}")
            pieces.append(piece)
            ordered_tracks.extend([row.track] * len(group))
    if ordered_tracks != frame.track.tolist():
        raise ValueError("Track table order differs from label index")
    return np.concatenate(pieces)


def dataset_signature(directory: Path, tracks: pd.DataFrame, settings: dict) -> str:
    digest = hashlib.sha256()
    for name in ("manifest.json", "tracks.csv", "labels.csv", "split.json"):
        digest.update((directory / name).read_bytes())
    for path in tracks.path:
        digest.update(path.encode("utf-8"))
        with (ROOT / path).open("rb") as file:
            for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
    digest.update(json.dumps(settings, sort_keys=True).encode())
    return digest.hexdigest()


def fit_predict(name: str, parameter: float | None, train: np.ndarray,
                labels: np.ndarray, train_frame: pd.DataFrame,
                validation: np.ndarray, val_frame: pd.DataFrame,
                args: argparse.Namespace, device: torch.device):
    if name in NEURAL_NAMES:
        model, seconds = fit_model(name, train, labels, train_frame,
                                   epochs=args.epochs, device=device,
                                   batch_windows=args.batch_windows,
                                   batch_tracks=args.batch_tracks, seed=args.seed)
        values = predict_scores(name, model, validation, val_frame, device, args.batch_windows)
    else:
        model, values, seconds = fit_and_score(name, float(parameter), train, labels,
                                               validation, args.threads)
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (len(validation),) or not np.isfinite(values).all():
        raise ValueError(f"Invalid scores from {name}")
    return model, values, seconds


def save_cache(path: Path, signature: str, rows: np.ndarray,
               values: np.ndarray, ap: float, seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, signature=signature, rows=rows,
                            scores=values, ap=ap, seconds=seconds)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/combined_mert")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/combined_mert_cv_results")
    parser.add_argument("--models", default=",".join(DEFAULT_MODEL_NAMES))
    parser.add_argument("--layers", default=",".join(str(i) for i in range(1, 13)))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-windows", type=int, default=512)
    parser.add_argument("--batch-tracks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-layer6-cache", type=Path, default=None,
                        help="Reuse the exact layer-6 BiGRU folds from a prior CNN/BiGRU run")
    args = parser.parse_args()
    if args.folds < 2 or args.epochs < 1 or args.threads < 1 or args.batch_windows < 1 or args.batch_tracks < 1:
        parser.error("Folds, epochs, threads and batch sizes must be positive; folds >= 2")
    names = parse_names(args.models, MODEL_NAMES)
    layers = parse_layers(args.layers)
    specs = [(name, parameter) for name in names
             for parameter in (cv_model_grid(name) if name in SKLEARN_NAMES else [None])]
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    tracks, frame = load_index(args.dataset_dir)
    development, test = split_development_test(frame, args.dataset_dir / "split.json")
    dev_rows = np.flatnonzero(frame.track.isin(set(development.track)).to_numpy())
    test_rows = np.flatnonzero(frame.track.isin(set(test.track)).to_numpy())
    y_dev = development.label.to_numpy(dtype=np.int64)
    y_test = test.label.to_numpy(dtype=np.int64)
    folds = list(StratifiedGroupKFold(n_splits=args.folds, shuffle=True,
                                     random_state=args.seed).split(
        development, y_dev, groups=development.group_id))
    fold_ids = np.full(len(development), -1, dtype=np.int16)
    for fold_number, (train_rows, val_rows) in enumerate(folds, 1):
        if set(y_dev[train_rows]) != {0, 1} or set(y_dev[val_rows]) != {0, 1}:
            raise ValueError(f"Fold {fold_number} is missing a class")
        if set(development.iloc[train_rows].group_id) & set(development.iloc[val_rows].group_id):
            raise ValueError(f"Group leakage in fold {fold_number}")
        fold_ids[val_rows] = fold_number
    if (fold_ids < 0).any():
        raise ValueError("Incomplete CV fold assignment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"models": specs, "layers": layers, "folds": args.folds,
                "epochs": args.epochs, "seed": args.seed, "device": device_name,
                "threads": args.threads, "batch_windows": args.batch_windows,
                "batch_tracks": args.batch_tracks}
    signature = dataset_signature(args.dataset_dir, tracks, settings)
    if args.reuse_layer6_cache is not None:
        expected = {"models": [("temporal_cnn", None), ("bigru", None)], "layers": [6],
                    "folds": 5, "epochs": 20, "seed": 42, "device": "cpu",
                    "threads": 4, "batch_windows": 512, "batch_tracks": 8}
        if names != ["bigru"] or 6 not in layers or any(
                settings[key] != expected[key] for key in expected if key not in ("models", "layers")):
            parser.error("Layer-6 reuse requires only bigru, layer 6, 5 folds, 20 epochs, "
                         "seed 42, CPU, 4 threads, batch-windows 512, batch-tracks 8")
        reference_signature = dataset_signature(args.dataset_dir, tracks, expected)
        for fold_index, (_, val_rows) in enumerate(folds, 1):
            source = (args.reuse_layer6_cache / "cache" / "layer_06" /
                      f"fold_{fold_index:02d}_candidate_01.npz")
            destination = (args.output_dir / "cache" / "layer_06" /
                           f"fold_{fold_index:02d}_candidate_00.npz")
            with np.load(source, allow_pickle=False) as saved:
                if str(saved["signature"]) != reference_signature or not np.array_equal(saved["rows"], val_rows):
                    raise ValueError(f"Reference layer-6 cache differs from this dataset or CV: {source}")
                values, ap, seconds = saved["scores"], float(saved["ap"]), float(saved["seconds"])
            if destination.exists():
                with np.load(destination, allow_pickle=False) as saved:
                    if str(saved["signature"]) != signature or not np.array_equal(saved["rows"], val_rows):
                        raise ValueError(f"Stale cache: {destination}")
            else:
                save_cache(destination, signature, val_rows, values, ap, seconds)
        print("Reused five verified layer-6 BiGRU folds", flush=True)
    print(f"{len(tracks)} indexed tracks, {len(frame)} labeled windows, "
          f"{len(specs)} candidates x {len(layers)} layers x {args.folds} folds; "
          f"neural device={device_name}", flush=True)
    results, fold_results = [], []
    best = None
    for layer in layers:
        matrix = load_layer(tracks, frame, layer)
        development_features = matrix[dev_rows]
        oof = np.full((len(specs), len(development)), np.nan, dtype=np.float32)
        aps = np.full((len(specs), args.folds), np.nan, dtype=np.float64)
        durations = np.full_like(aps, np.nan)
        for fold_index, (train_rows, val_rows) in enumerate(folds):
            cache_paths = [args.output_dir / "cache" / f"layer_{layer:02d}" /
                           f"fold_{fold_index + 1:02d}_candidate_{index:02d}.npz"
                           for index in range(len(specs))]
            missing = [index for index, path in enumerate(cache_paths) if not path.exists()]
            if missing:
                train, validation, _, _ = preprocess_fold(
                    development_features[train_rows], development_features[val_rows])
                train = np.ascontiguousarray(train, dtype=np.float32)
                validation = np.ascontiguousarray(validation, dtype=np.float32)
                train_frame = development.iloc[train_rows].reset_index(drop=True)
                val_frame = development.iloc[val_rows].reset_index(drop=True)
            for index, (name, parameter) in enumerate(specs):
                cache = cache_paths[index]
                if cache.exists():
                    with np.load(cache, allow_pickle=False) as saved:
                        if str(saved["signature"]) != signature or not np.array_equal(saved["rows"], val_rows):
                            raise ValueError(f"Stale CV cache: {cache}; use a new output directory")
                        values = saved["scores"]
                        ap = float(saved["ap"])
                        seconds = float(saved["seconds"])
                else:
                    _, values, seconds = fit_predict(
                        name, parameter, train, y_dev[train_rows], train_frame,
                        validation, val_frame, args, device)
                    ap = float(average_precision_score(y_dev[val_rows], values))
                    save_cache(cache, signature, val_rows, values, ap, seconds)
                if values.shape != (len(val_rows),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid cached scores in {cache}")
                oof[index, val_rows] = values
                aps[index, fold_index] = ap
                durations[index, fold_index] = seconds
                print(f"Layer {layer}/12, fold {fold_index + 1}/{args.folds}, "
                      f"{name} {parameter}: AP={ap:.4f}", flush=True)
        if not np.isfinite(oof).all():
            raise ValueError(f"Incomplete OOF scores for layer {layer}")
        for index, (name, parameter) in enumerate(specs):
            result = {"layer": layer, "model": name, "parameter": parameter,
                      "mean_fold_average_precision": float(aps[index].mean()),
                      "std_fold_average_precision": float(aps[index].std()),
                      "pooled_oof_average_precision": float(average_precision_score(y_dev, oof[index]))}
            results.append(result)
            for fold_index in range(args.folds):
                fold_results.append({"layer": layer, "model": name,
                                     "parameter": parameter, "fold": fold_index + 1,
                                     "val_average_precision": float(aps[index, fold_index]),
                                     "fit_seconds": round(float(durations[index, fold_index]), 2),
                                     "val_tracks": development.iloc[folds[fold_index][1]].track.nunique()})
            if best is None or result["mean_fold_average_precision"] > best["mean_fold_average_precision"]:
                best = dict(result, oof=oof[index].copy())
        pd.DataFrame(results).sort_values("mean_fold_average_precision", ascending=False).to_csv(
            args.output_dir / "cv_results.csv", index=False)
        pd.DataFrame(fold_results).to_csv(args.output_dir / "cv_fold_results.csv", index=False)
        del development_features, matrix
    assert best is not None
    summary = pd.DataFrame(results)
    summary.loc[summary.groupby("layer")["mean_fold_average_precision"].idxmax()].sort_values(
        "layer").to_csv(args.output_dir / "layer_summary.csv", index=False)
    threshold = choose_threshold(y_dev, best["oof"])
    smoothing, smoothing_grid = choose_smoothing(y_dev, best["oof"], development[KEYS], threshold)
    smooth_args = {key: smoothing[key] for key in ("max_gap_windows", "min_run_windows")}
    raw_oof = (best["oof"] >= threshold).astype(np.int8)
    smooth_oof = smooth_predictions(raw_oof, development[KEYS], **smooth_args)
    matrix = load_layer(tracks, frame, best["layer"])
    full_train, heldout, imputer, scaler = preprocess_fold(matrix[dev_rows], matrix[test_rows])
    full_train = np.ascontiguousarray(full_train, dtype=np.float32)
    heldout = np.ascontiguousarray(heldout, dtype=np.float32)
    model, test_scores, final_seconds = fit_predict(best["model"], best["parameter"],
                                                     full_train, y_dev, development,
                                                     heldout, test, args, device)
    raw_test = (test_scores >= threshold).astype(np.int8)
    smooth_test = smooth_predictions(raw_test, test[KEYS], **smooth_args)
    metrics = {"cv_folds": args.folds, "epochs": args.epochs, "neural_device": device_name,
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
               "test_prevalence": float(y_test.mean()),
               "final_fit_seconds": round(final_seconds, 2)}
    metrics["test_by_source"] = {}
    for source in sorted(test.source.unique()):
        rows = np.flatnonzero((test.source == source).to_numpy())
        metrics["test_by_source"][source] = {
            "tracks": int(test.iloc[rows].track.nunique()), "windows": len(rows),
            "prevalence": float(y_test[rows].mean()),
            "average_precision": float(average_precision_score(y_test[rows], test_scores[rows])),
            "raw": evaluation_metrics(y_test[rows], raw_test[rows]),
            "smoothed": evaluation_metrics(y_test[rows], smooth_test[rows]),
        }
    smoothing_grid.to_csv(args.output_dir / "smoothing_cv.csv", index=False)
    oof_frame = development[KEYS + ["source", "label"]].copy()
    oof_frame["fold"] = fold_ids
    oof_frame["score"] = best["oof"]
    oof_frame["raw_prediction"] = raw_oof
    oof_frame["prediction"] = smooth_oof
    oof_frame.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    test_frame = test[KEYS + ["source", "label"]].copy()
    test_frame["score"] = test_scores
    test_frame["raw_prediction"] = raw_test
    test_frame["prediction"] = smooth_test
    test_frame.to_csv(args.output_dir / "test_predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    artifact = {"model_name": best["model"], "layer": best["layer"],
                "parameter": best["parameter"], "imputer": imputer, "scaler": scaler,
                "feature_columns": [f"mert_{index:04d}" for index in range(1536)],
                "threshold": threshold, "smoothing": smooth_args}
    if best["model"] in NEURAL_NAMES:
        artifact["model_state"] = {key: value.detach().cpu().numpy().copy()
                                   for key, value in model.state_dict().items()}
    elif best["model"] in BOOSTING_MODEL_NAMES:
        artifact["model"] = model
    else:
        artifact["model"] = move_estimator_to(model, np, device="cpu")
    joblib.dump(artifact, args.output_dir / "model.joblib")
    print(f"Selected layer {best['layer']} {best['model']} {best['parameter']}: "
          f"CV AP={best['mean_fold_average_precision']:.4f}; "
          f"test AP={metrics['test_average_precision']:.4f}", flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available

    refresh_report_if_available()
