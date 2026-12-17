"""Grouped five-fold CV for a small MLP and a temporal CNN on MERT features.

Run from the repository root::

    python -m training.train_neural_cv --device cpu

The original test tracks are evaluated only after CV model selection. Epochs
and architecture are fixed before CV; validation folds never stop training.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, TensorDataset

from training.temporal import contiguous_track_positions, smooth_predictions
from training.train_sklearn_cv import evaluation_metrics, preprocess_fold, split_development_test
from training.train_sklearn_gpu import (
    KEYS, META, ROOT, choose_smoothing, choose_threshold, load_frame, parse_names,
)


MODEL_NAMES = ("mlp", "temporal_cnn", "bigru")
DEFAULT_MODEL_NAMES = ("mlp", "temporal_cnn")


class WindowMLP(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(features, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


class TemporalCNN(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(features, 64, kernel_size=1), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(64, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: tracks x windows x features; output: tracks x windows.
        return self.layers(x.transpose(1, 2)).squeeze(1)


class BidirectionalGRU(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(features, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
        )
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def encode(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        projected = self.projection(x)
        if lengths is None:
            encoded, _ = self.gru(projected)
        else:
            packed = pack_padded_sequence(projected, lengths.cpu(), batch_first=True,
                                          enforce_sorted=False)
            encoded, _ = self.gru(packed)
            encoded, _ = pad_packed_sequence(encoded, batch_first=True,
                                             total_length=x.shape[1])
        return encoded

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode(x, lengths)).squeeze(-1)


def make_model(name: str, features: int) -> nn.Module:
    if name == "mlp":
        return WindowMLP(features)
    if name == "temporal_cnn":
        return TemporalCNN(features)
    if name == "bigru":
        return BidirectionalGRU(features)
    raise ValueError(name)


def load_model_artifact(path: Path, device: str = "cpu") -> dict:
    """Load preprocessing and reconstruct the network in a fresh process."""
    artifact = joblib.load(path)
    model = make_model(artifact["model_name"], len(artifact["feature_columns"]))
    model.load_state_dict({name: torch.from_numpy(value) for name, value
                           in artifact["model_state"].items()})
    artifact["model"] = model.to(device).eval()
    return artifact


def track_sequences(x: np.ndarray, labels: np.ndarray, frame: pd.DataFrame):
    """Keep windows ordered within tracks and retain original row positions."""
    sequences = []
    for positions in contiguous_track_positions(frame):
        sequences.append((positions, torch.from_numpy(x[positions]),
                          torch.from_numpy(labels[positions].astype(np.float32))))
    return sequences


def collate_tracks(batch):
    x = pad_sequence([item[1] for item in batch], batch_first=True)
    y = pad_sequence([item[2] for item in batch], batch_first=True)
    lengths = torch.tensor([len(item[0]) for item in batch])
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return x, y, mask


def fit_model(name: str, x: np.ndarray, y: np.ndarray, frame: pd.DataFrame,
              *, epochs: int, device: torch.device, batch_windows: int,
              batch_tracks: int, seed: int) -> tuple[nn.Module, float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = make_model(name, x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        raise ValueError("Training fold must contain both classes")
    positive_weight = torch.tensor((len(y) - positives) / positives, device=device)
    generator = torch.Generator().manual_seed(seed)
    if name == "mlp":
        dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)))
        loader = DataLoader(dataset, batch_size=batch_windows, shuffle=True, generator=generator)
    else:
        sequences = track_sequences(x, y, frame)
        loader = DataLoader(sequences, batch_size=batch_tracks, shuffle=True,
                            generator=generator, collate_fn=collate_tracks)
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            if name == "mlp":
                features, labels = (item.to(device) for item in batch)
                logits = model(features)
                loss = F.binary_cross_entropy_with_logits(logits, labels,
                                                          pos_weight=positive_weight)
            else:
                features, labels, mask = (item.to(device) for item in batch)
                logits = model(features, mask.sum(dim=1)) if name == "bigru" else model(features)
                losses = F.binary_cross_entropy_with_logits(logits, labels,
                                                            pos_weight=positive_weight,
                                                            reduction="none")
                loss = losses[mask].mean()
            loss.backward()
            if name == "bigru":
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model, time.perf_counter() - started


@torch.inference_mode()
def predict_scores(name: str, model: nn.Module, x: np.ndarray,
                   frame: pd.DataFrame, device: torch.device,
                   batch_windows: int) -> np.ndarray:
    model.eval()
    values = np.empty(len(x), dtype=np.float32)
    if name == "mlp":
        for start in range(0, len(x), batch_windows):
            stop = min(start + batch_windows, len(x))
            logits = model(torch.from_numpy(x[start:stop]).to(device))
            values[start:stop] = torch.sigmoid(logits).cpu().numpy()
    else:
        for positions, features, _ in track_sequences(x, np.zeros(len(x), dtype=np.int8), frame):
            logits = model(features.unsqueeze(0).to(device))
            values[positions] = torch.sigmoid(logits[0]).cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite predictions from {name}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/all_features.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data/split.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/neural_cv_results")
    parser.add_argument("--models", default=",".join(DEFAULT_MODEL_NAMES))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-windows", type=int, default=512)
    parser.add_argument("--batch-tracks", type=int, default=8)
    args = parser.parse_args()
    if args.folds < 2 or args.epochs < 1 or args.threads < 1:
        parser.error("--folds >= 2, --epochs >= 1 and --threads >= 1 are required")
    if args.batch_windows < 1 or args.batch_tracks < 1:
        parser.error("Batch sizes must be at least 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    names = parse_names(args.models, MODEL_NAMES)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)

    frame = load_frame(args.data)
    development, test = split_development_test(frame, args.split)
    columns = [name for name in frame.columns if name not in META]
    x_dev = development[columns].to_numpy(dtype=np.float32)
    x_test = test[columns].to_numpy(dtype=np.float32)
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
        if (fold_ids[val_rows] != -1).any():
            raise ValueError("Validation windows occur in multiple folds")
        fold_ids[val_rows] = fold
    if (fold_ids == -1).any():
        raise ValueError("Missing out-of-fold windows")
    print(f"Development: {len(development)} windows / {development.track.nunique()} tracks; "
          f"test: {len(test)} windows / {test.track.nunique()} tracks; "
          f"features: {len(columns)}", flush=True)

    oof = {name: np.full(len(development), np.nan, dtype=np.float32) for name in names}
    fold_results = []
    for fold, (train_rows, val_rows) in enumerate(folds, 1):
        train, validation, _, _ = preprocess_fold(x_dev[train_rows], x_dev[val_rows])
        train = np.ascontiguousarray(train, dtype=np.float32)
        validation = np.ascontiguousarray(validation, dtype=np.float32)
        train_frame = development.iloc[train_rows].reset_index(drop=True)
        val_frame = development.iloc[val_rows].reset_index(drop=True)
        for name in names:
            model, seconds = fit_model(name, train, y_dev[train_rows], train_frame,
                                       epochs=args.epochs, device=device,
                                       batch_windows=args.batch_windows,
                                       batch_tracks=args.batch_tracks, seed=42)
            values = predict_scores(name, model, validation, val_frame, device,
                                    args.batch_windows)
            oof[name][val_rows] = values
            ap = float(average_precision_score(y_dev[val_rows], values))
            fold_results.append({"model": name, "fold": fold, "val_average_precision": ap,
                                 "fit_seconds": round(seconds, 2),
                                 "val_tracks": val_frame.track.nunique(),
                                 "val_windows": len(val_rows),
                                 "val_prevalence": float(y_dev[val_rows].mean())})
            print(f"Fold {fold}/{args.folds}: {name} AP={ap:.4f} ({seconds:.1f}s)", flush=True)

    candidates = []
    for name in names:
        if not np.isfinite(oof[name]).all():
            raise ValueError(f"Incomplete OOF scores for {name}")
        aps = [row["val_average_precision"] for row in fold_results if row["model"] == name]
        candidates.append({"model": name, "mean_fold_average_precision": float(np.mean(aps)),
                           "std_fold_average_precision": float(np.std(aps)),
                           "pooled_oof_average_precision": float(average_precision_score(y_dev, oof[name]))})
    candidates.sort(key=lambda row: row["mean_fold_average_precision"], reverse=True)
    best = candidates[0]
    name = best["model"]
    threshold = choose_threshold(y_dev, oof[name])
    smoothing, smoothing_grid = choose_smoothing(y_dev, oof[name], development[KEYS], threshold)
    smooth_args = {key: smoothing[key] for key in ("max_gap_windows", "min_run_windows")}
    raw_oof = (oof[name] >= threshold).astype(np.int8)
    smooth_oof = smooth_predictions(raw_oof, development[KEYS], **smooth_args)

    full_train, heldout, imputer, scaler = preprocess_fold(x_dev, x_test)
    full_train = np.ascontiguousarray(full_train, dtype=np.float32)
    heldout = np.ascontiguousarray(heldout, dtype=np.float32)
    model, seconds = fit_model(name, full_train, y_dev, development,
                               epochs=args.epochs, device=device,
                               batch_windows=args.batch_windows,
                               batch_tracks=args.batch_tracks, seed=42)
    test_scores = predict_scores(name, model, heldout, test, device, args.batch_windows)
    raw_test = (test_scores >= threshold).astype(np.int8)
    smooth_test = smooth_predictions(raw_test, test[KEYS], **smooth_args)

    metrics = {
        "cv_folds": args.folds, "epochs": args.epochs, "device": args.device,
        "development_tracks": development.track.nunique(), "test_tracks": test.track.nunique(),
        "development_windows": len(development), "test_windows": len(test),
        "feature_columns": len(columns), "selection_metric": "mean_fold_average_precision",
        "selected_model": name, "cv_mean_average_precision": best["mean_fold_average_precision"],
        "cv_std_average_precision": best["std_fold_average_precision"],
        "cv_pooled_oof_average_precision": best["pooled_oof_average_precision"],
        "threshold": threshold, "smoothing": smooth_args,
        "cv_raw": evaluation_metrics(y_dev, raw_oof),
        "cv_smoothed": evaluation_metrics(y_dev, smooth_oof),
        "test_average_precision": float(average_precision_score(y_test, test_scores)),
        "test_raw": evaluation_metrics(y_test, raw_test),
        "test_smoothed": evaluation_metrics(y_test, smooth_test),
        "test_prevalence": float(y_test.mean()), "final_fit_seconds": round(seconds, 2),
        "torch_version": torch.__version__,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).to_csv(args.output_dir / "cv_results.csv", index=False)
    pd.DataFrame(fold_results).to_csv(args.output_dir / "cv_fold_results.csv", index=False)
    smoothing_grid.to_csv(args.output_dir / "smoothing_cv.csv", index=False)
    oof_frame = development[KEYS + ["label"]].copy()
    oof_frame["fold"] = fold_ids
    oof_frame["score"] = oof[name]
    oof_frame["raw_prediction"] = raw_oof
    oof_frame["prediction"] = smooth_oof
    oof_frame.to_csv(args.output_dir / "oof_predictions.csv", index=False, float_format="%.17g")
    test_frame = test[KEYS + ["label"]].copy()
    test_frame["score"] = test_scores
    test_frame["raw_prediction"] = raw_test
    test_frame["prediction"] = smooth_test
    test_frame.to_csv(args.output_dir / "test_predictions.csv", index=False, float_format="%.17g")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    model_state = {key: value.detach().cpu().numpy().copy()
                   for key, value in model.state_dict().items()}
    joblib.dump({"model_state": model_state, "imputer": imputer, "scaler": scaler,
                 "feature_columns": columns, "threshold": threshold,
                 "smoothing": smooth_args, "model_name": name}, args.output_dir / "model.joblib")
    print(f"Selected {name}: CV AP={best['mean_fold_average_precision']:.4f}; "
          f"test AP={metrics['test_average_precision']:.4f}; "
          f"test F1={metrics['test_smoothed']['f1']:.4f}", flush=True)
    print(f"Saved {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available

    refresh_report_if_available()
