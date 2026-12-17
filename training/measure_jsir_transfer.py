"""Paired MJF-only versus MJF+JSIR CV on the same MJF validation tracks.

Requires the completed layer-6 CNN/BiGRU combined run in
training/bigru_layer6_cv_results. Run with python -m training.measure_jsir_transfer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from training.train_combined_mert_cv import load_index, load_layer
from training.train_neural_cv import fit_model, predict_scores
from training.train_sklearn_cv import preprocess_fold, split_development_test
from training.train_sklearn_gpu import KEYS, ROOT

MODELS = {"temporal_cnn": 0, "bigru": 1}


def reference_scores(folder: Path, development: pd.DataFrame, folds) -> dict[str, np.ndarray]:
    result = {name: np.full(len(development), np.nan, dtype=np.float32) for name in MODELS}
    for fold, (_, val_rows) in enumerate(folds, 1):
        for name, index in MODELS.items():
            path = folder / "cache" / "layer_06" / f"fold_{fold:02d}_candidate_{index:02d}.npz"
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["rows"], val_rows):
                    raise ValueError(f"Combined CV fold mismatch: {path}")
                values = saved["scores"]
                if len(values) != len(val_rows) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid combined predictions: {path}")
                result[name][val_rows] = values
    return result


def bootstrap_test_delta(frame: pd.DataFrame, repeats: int = 2000) -> dict:
    """Resample complete test tracks to describe uncertainty in the AP difference."""
    groups = [positions.to_numpy() for _, positions in frame.groupby("track", sort=False).groups.items()]
    rng = np.random.default_rng(42)
    labels = frame.label.to_numpy()
    alone = frame.mjf_only_bigru_score.to_numpy()
    combined = frame.combined_bigru_score.to_numpy()
    differences = []
    for _ in range(repeats):
        rows = np.concatenate([groups[index] for index in rng.integers(0, len(groups), len(groups))])
        if labels[rows].min() == labels[rows].max():
            continue
        differences.append(average_precision_score(labels[rows], combined[rows]) -
                           average_precision_score(labels[rows], alone[rows]))
    return {"method": "track bootstrap", "seed": 42, "draws": len(differences),
            "tracks": len(groups), "delta_ap_95_percent_interval":
                np.quantile(differences, [0.025, 0.975]).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/combined_mert")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "training/bigru_layer6_cv_results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/jsir_transfer_ablation")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-tracks", type=int, default=8)
    parser.add_argument("--test", action="store_true", help="Also fit MJF-only BiGRU and inspect held-out MJF test")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.batch_tracks < 1:
        parser.error("Epochs, threads, and batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tracks, frame = load_index(args.dataset_dir)
    development, test = split_development_test(frame, args.dataset_dir / "split.json")
    all_dev_rows = np.flatnonzero(frame.track.isin(set(development.track)).to_numpy())
    all_test_rows = np.flatnonzero(frame.track.isin(set(test.track)).to_numpy())
    y = development.label.to_numpy(dtype=np.int64)
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        development, y, groups=development.group_id))
    mjf_mask = development.source.eq("mjf").to_numpy()
    mjf_rows = np.flatnonzero(mjf_mask)
    reference = reference_scores(args.reference_dir, development, folds)
    layer = load_layer(tracks, frame, 6)
    x_dev = layer[all_dev_rows]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"epochs": args.epochs, "device": args.device, "threads": args.threads,
                "batch_tracks": args.batch_tracks, "folds": 5, "seed": 42, "layer": 6}
    digest = hashlib.sha256()
    for name in ("labels.csv", "split.json"):
        digest.update((args.dataset_dir / name).read_bytes())
    digest.update(json.dumps(settings, sort_keys=True).encode())
    signature = digest.hexdigest()
    mjf_scores = {name: np.full(len(development), np.nan, dtype=np.float32) for name in MODELS}
    fold_ids = np.zeros(len(development), dtype=np.int8)
    fold_results = []
    for fold, (all_train_rows, all_val_rows) in enumerate(folds, 1):
        train_rows = all_train_rows[mjf_mask[all_train_rows]]
        val_rows = all_val_rows[mjf_mask[all_val_rows]]
        if not len(val_rows) or not len(train_rows):
            raise ValueError(f"No MJF rows in fold {fold}")
        fold_ids[val_rows] = fold
        train_x, val_x, _, _ = preprocess_fold(x_dev[train_rows], x_dev[val_rows])
        train_x = np.ascontiguousarray(train_x, dtype=np.float32)
        val_x = np.ascontiguousarray(val_x, dtype=np.float32)
        train_frame = development.iloc[train_rows].reset_index(drop=True)
        val_frame = development.iloc[val_rows].reset_index(drop=True)
        for name in MODELS:
            cache = args.output_dir / "cache" / f"fold_{fold:02d}_{name}.npz"
            if cache.is_file():
                with np.load(cache, allow_pickle=False) as saved:
                    if str(saved["signature"]) != signature or not np.array_equal(saved["rows"], val_rows):
                        raise ValueError(f"Stale ablation cache: {cache}")
                    values = saved["scores"]
                    seconds = float(saved["seconds"])
            else:
                model, seconds = fit_model(name, train_x, y[train_rows], train_frame,
                                           epochs=args.epochs, device=device,
                                           batch_windows=512, batch_tracks=args.batch_tracks, seed=42)
                values = predict_scores(name, model, val_x, val_frame, device, 512)
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, signature=signature, rows=val_rows,
                                        scores=values, seconds=seconds)
                os.replace(temporary, cache)
                del model
            if len(values) != len(val_rows) or not np.isfinite(values).all():
                raise ValueError(f"Invalid ablation scores for {name}, fold {fold}")
            mjf_scores[name][val_rows] = values
            old_ap = average_precision_score(y[val_rows], values)
            combined_ap = average_precision_score(y[val_rows], reference[name][val_rows])
            fold_results.append({"model": name, "fold": fold, "val_tracks": val_frame.track.nunique(),
                                 "val_windows": len(val_rows), "mjf_only_ap": old_ap,
                                 "combined_ap": combined_ap, "delta_ap": combined_ap - old_ap,
                                 "fit_seconds": seconds})
            print(f"Fold {fold}/5 {name}: MJF-only AP={old_ap:.4f}, "
                  f"MJF+JSIR AP={combined_ap:.4f}, delta={combined_ap-old_ap:+.4f}", flush=True)
        pd.DataFrame(fold_results).to_csv(args.output_dir / "fold_results.csv", index=False)
    if (fold_ids[mjf_rows] == 0).any():
        raise ValueError("Incomplete MJF folds")
    oof = development.iloc[mjf_rows][KEYS + ["label"]].copy()
    oof["fold"] = fold_ids[mjf_rows]
    summary = []
    for name in MODELS:
        oof[f"mjf_only_{name}_score"] = mjf_scores[name][mjf_rows]
        oof[f"combined_{name}_score"] = reference[name][mjf_rows]
        model_folds = pd.DataFrame(fold_results).query("model == @name")
        summary.append({"model": name, "mjf_only_mean_fold_ap": model_folds.mjf_only_ap.mean(),
                        "combined_mean_fold_ap": model_folds.combined_ap.mean(),
                        "delta_mean_fold_ap": model_folds.delta_ap.mean(),
                        "mjf_only_pooled_ap": average_precision_score(y[mjf_rows], mjf_scores[name][mjf_rows]),
                        "combined_pooled_ap": average_precision_score(y[mjf_rows], reference[name][mjf_rows])})
    pd.DataFrame(summary).to_csv(args.output_dir / "summary.csv", index=False)
    oof.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    if args.test:
        train_rows = mjf_rows
        test_rows = np.flatnonzero(test.source.eq("mjf").to_numpy())
        train_x, test_x, _, _ = preprocess_fold(x_dev[train_rows], layer[all_test_rows][test_rows])
        train_x = np.ascontiguousarray(train_x, dtype=np.float32)
        test_x = np.ascontiguousarray(test_x, dtype=np.float32)
        train_frame = development.iloc[train_rows].reset_index(drop=True)
        test_frame = test.iloc[test_rows].reset_index(drop=True)
        model, seconds = fit_model("bigru", train_x, y[train_rows], train_frame,
                                   epochs=args.epochs, device=device, batch_windows=512,
                                   batch_tracks=args.batch_tracks, seed=42)
        alone_scores = predict_scores("bigru", model, test_x, test_frame, device, 512)
        combined_test = pd.read_csv(args.reference_dir / "test_predictions.csv")
        combined_test = combined_test.loc[combined_test.source.eq("mjf")].reset_index(drop=True)
        if len(combined_test) != len(test_frame) or not all(
                np.array_equal(combined_test[column].to_numpy(), test_frame[column].to_numpy())
                for column in KEYS + ["label"]):
            raise ValueError("Combined BiGRU MJF test predictions do not align")
        test_frame = test_frame[KEYS + ["label"]].copy()
        test_frame["mjf_only_bigru_score"] = alone_scores
        test_frame["combined_bigru_score"] = combined_test.score.to_numpy()
        test_frame.to_csv(args.output_dir / "test_predictions.csv", index=False)
        test_summary = {"model": "bigru", "mjf_only_test_ap": float(average_precision_score(
                            test_frame.label, alone_scores)),
                        "combined_test_ap": float(average_precision_score(
                            test_frame.label, combined_test.score)),
                        "fit_seconds": round(seconds, 2)}
        test_summary["delta_test_ap"] = test_summary["combined_test_ap"] - test_summary["mjf_only_test_ap"]
        pd.DataFrame([test_summary]).to_csv(args.output_dir / "test_summary.csv", index=False)
        (args.output_dir / "test_bootstrap.json").write_text(
            json.dumps(bootstrap_test_delta(test_frame), indent=2), encoding="utf-8")
        print("MJF held-out test (exploratory):", test_summary, flush=True)
    (args.output_dir / "run.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
