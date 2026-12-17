"""Joint solo detection and source-specific instrument classification with grouped CV.

Run from the repository root: python -m training.train_solo_instrument_cv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from training.cluster_instruments_cv import add_instruments
from training.temporal import contiguous_track_positions, smooth_predictions
from training.train_combined_mert_cv import dataset_signature, load_index, load_layer
from training.train_neural_cv import BidirectionalGRU
from training.train_sklearn_cv import evaluation_metrics, preprocess_fold, split_development_test
from training.train_sklearn_gpu import KEYS, ROOT, choose_smoothing, choose_threshold

CLASSES = {
    "mjf": ("guitare", "saxophone", "piano", "autre"),
    "jsir": ("horn", "piano", "bass", "guitar", "other"),
}
SOURCE_IDS = {"mjf": 0, "jsir": 1}


class SoloInstrumentBiGRU(nn.Module):
    def __init__(self, features: int = 1536) -> None:
        super().__init__()
        self.backbone = BidirectionalGRU(features)
        self.instrument_heads = nn.ModuleDict({
            source: nn.Sequential(nn.Dropout(0.3), nn.Linear(128, len(classes)))
            for source, classes in CLASSES.items()
        })

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        encoded = self.backbone.encode(x, lengths)
        solo = self.backbone.head(encoded).squeeze(-1)
        instruments = {source: head(encoded) for source, head in self.instrument_heads.items()}
        return solo, instruments


def load_model_artifact(path: Path, device: str = "cpu") -> dict:
    """Rebuild a trained joint model and its preprocessing for inference."""
    artifact = joblib.load(path)
    model = SoloInstrumentBiGRU()
    model.load_state_dict({name: torch.from_numpy(value)
                           for name, value in artifact["model_state"].items()})
    artifact["model"] = model.to(device).eval()
    return artifact


def make_targets(frame: pd.DataFrame, annotations: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Class index -1 means absent or ambiguous instrument annotation."""
    result = frame[KEYS + ["source", "label"]].copy()
    result["instrument_true"] = ""
    mjf = result.source.eq("mjf")
    original = result.loc[mjf, KEYS + ["label"]].copy()
    original["track"] = original.track.str.removeprefix("mjf::")
    labeled = add_instruments(original, annotations)
    if len(labeled) != mjf.sum() or not labeled[KEYS].equals(original[KEYS]):
        raise ValueError("MJF instrument alignment failed")
    result.loc[mjf, "instrument_true"] = labeled.instrument.to_numpy()
    jsir = result.source.eq("jsir") & result.label.eq(1)
    raw = frame.loc[jsir, "instrument"].fillna("").astype(str).str.strip().str.lower()
    raw = raw.where(~raw.str.contains(r"[,;/]"), "")
    raw = raw.map(lambda value: value if value in CLASSES["jsir"][:-1] or not value else "other")
    result.loc[jsir, "instrument_true"] = raw.to_numpy()
    result.loc[result.label.eq(0), "instrument_true"] = ""
    targets = np.full(len(result), -1, dtype=np.int64)
    for source, classes in CLASSES.items():
        for index, name in enumerate(classes):
            targets[(result.source.eq(source) & result.instrument_true.eq(name)).to_numpy()] = index
    if (targets >= 0).sum() == 0 or (result.label.eq(0).to_numpy() & (targets >= 0)).any():
        raise ValueError("Invalid instrument targets")
    return targets, result


def sequence_loader(x, y, targets, frame, batch_tracks, seed):
    sequences = []
    sources = frame.source.map(SOURCE_IDS).to_numpy(dtype=np.int64)
    for positions in contiguous_track_positions(frame):
        sequences.append((torch.from_numpy(x[positions]),
                          torch.from_numpy(y[positions].astype(np.float32)),
                          torch.from_numpy(targets[positions]), int(sources[positions[0]])))

    def collate(batch):
        features = pad_sequence([row[0] for row in batch], batch_first=True)
        labels = pad_sequence([row[1] for row in batch], batch_first=True)
        instruments = pad_sequence([row[2] for row in batch], batch_first=True, padding_value=-1)
        lengths = torch.tensor([len(row[0]) for row in batch])
        mask = torch.arange(features.shape[1])[None, :] < lengths[:, None]
        return features, labels, instruments, lengths, mask, torch.tensor([row[3] for row in batch])

    return DataLoader(sequences, batch_size=batch_tracks, shuffle=True,
                      generator=torch.Generator().manual_seed(seed), collate_fn=collate)


def fit_joint(x, y, targets, frame, *, epochs, batch_tracks, seed, device, instrument_weight):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SoloInstrumentBiGRU(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    positives = int(y.sum())
    if not 0 < positives < len(y):
        raise ValueError("Training split must contain both solo classes")
    pos_weight = torch.tensor((len(y) - positives) / positives, device=device)
    class_weights = {}
    for source, classes in CLASSES.items():
        source_targets = targets[frame.source.eq(source).to_numpy()]
        counts = np.bincount(source_targets[source_targets >= 0], minlength=len(classes))
        if (counts == 0).any():
            raise ValueError(f"Missing {source} instrument classes in training split: {counts}")
        weights = 1 / np.sqrt(counts.astype(np.float64))
        class_weights[source] = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    loader = sequence_loader(x, y, targets, frame, batch_tracks, seed)
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for features, labels, instruments, lengths, mask, source_ids in loader:
            features, labels, instruments = (item.to(device) for item in (features, labels, instruments))
            lengths, mask, source_ids = (item.to(device) for item in (lengths, mask, source_ids))
            optimizer.zero_grad(set_to_none=True)
            solo_logits, instrument_logits = model(features, lengths)
            solo_loss = F.binary_cross_entropy_with_logits(
                solo_logits[mask], labels[mask], pos_weight=pos_weight)
            instrument_losses = []
            for source, source_id in SOURCE_IDS.items():
                selected = (source_ids[:, None] == source_id) & (instruments >= 0) & mask
                if selected.any():
                    instrument_losses.append(F.cross_entropy(
                        instrument_logits[source][selected], instruments[selected],
                        weight=class_weights[source]))
            loss = solo_loss + instrument_weight * (torch.stack(instrument_losses).mean()
                                                    if instrument_losses else solo_loss.new_zeros(()))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        print(f"  epoch {epoch + 1}/{epochs}", flush=True)
    return model, time.perf_counter() - started


@torch.inference_mode()
def predict_joint(model, x, frame, device):
    model.eval()
    scores = np.empty(len(x), dtype=np.float32)
    predicted = np.full(len(x), -1, dtype=np.int16)
    for positions in contiguous_track_positions(frame):
        source = str(frame.iloc[positions[0]].source)
        features = torch.from_numpy(x[positions]).unsqueeze(0).to(device)
        solo_logits, instrument_logits = model(features)
        scores[positions] = torch.sigmoid(solo_logits[0]).cpu().numpy()
        predicted[positions] = instrument_logits[source][0].argmax(dim=-1).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite solo predictions")
    return scores, predicted


def instrument_metrics(frame, targets, predicted, solo_prediction):
    results = {}
    for source, classes in CLASSES.items():
        source_rows = np.flatnonzero(frame.source.eq(source).to_numpy())
        rows = source_rows[targets[source_rows] >= 0]
        if not len(rows):
            continue
        actual = targets[rows]
        guessed = predicted[rows]
        known = source_rows[(targets[source_rows] >= 0) |
                            frame.iloc[source_rows].label.eq(0).to_numpy()]
        joint_actual = targets[known].copy()
        joint_actual[joint_actual < 0] = len(classes)
        joint_predicted = predicted[known].copy()
        joint_predicted[solo_prediction[known] == 0] = len(classes)
        results[source] = {
            "annotated_solo_windows": int(len(rows)),
            "evaluable_windows": int(len(known)),
            "conditional_accuracy": float((actual == guessed).mean()),
            "conditional_macro_f1": float(f1_score(actual, guessed, labels=range(len(classes)),
                                                   average="macro", zero_division=0)),
            "end_to_end_macro_f1": float(f1_score(joint_actual, joint_predicted,
                                                   labels=range(len(classes) + 1),
                                                   average="macro", zero_division=0)),
        }
    return results


def prediction_frame(frame, scores, predicted, targets, threshold, smoothing, fold_ids=None):
    out = frame[KEYS + ["source", "label", "instrument_true"]].copy()
    if fold_ids is not None:
        out["fold"] = fold_ids
    out["score"] = scores
    out["raw_prediction"] = (scores >= threshold).astype(np.int8)
    out["prediction"] = smooth_predictions(out.raw_prediction.to_numpy(), out[KEYS], **smoothing)
    out["instrument_prediction_conditional"] = [CLASSES[source][int(index)]
                                                  for source, index in zip(frame.source, predicted)]
    out["instrument_prediction"] = np.where(out.prediction.eq(1),
                                               out.instrument_prediction_conditional, "")
    return out


def baseline_comparison(baseline_dir, development, fold_ids, fold_results):
    if baseline_dir is None:
        return None
    path = baseline_dir / "oof_predictions.csv"
    metrics_path = baseline_dir / "metrics.json"
    if not path.is_file() or not metrics_path.is_file():
        print("Binary BiGRU baseline unavailable; comparison skipped", flush=True)
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    old = pd.read_csv(path)
    cols = KEYS + ["source", "label", "fold"]
    expected = development[KEYS + ["source", "label"]].copy()
    expected["fold"] = fold_ids
    if (metrics.get("selected_model") != "bigru" or metrics.get("selected_layer") != 6
            or metrics.get("cv_folds") != len(fold_results)
            or not all(np.array_equal(old[column].to_numpy(), expected[column].to_numpy())
                       for column in cols)):
        print("Binary BiGRU baseline uses a different dataset or folds; comparison skipped", flush=True)
        return None
    baseline = pd.read_csv(baseline_dir / "cv_fold_results.csv")
    baseline = baseline.loc[(baseline.model == "bigru") & (baseline.layer == 6)].sort_values("fold")
    if len(baseline) != len(fold_results):
        return None
    deltas = [float(new["val_average_precision"] - old_ap)
              for new, old_ap in zip(fold_results, baseline.val_average_precision)]
    return {"baseline_cv_mean_average_precision": float(baseline.val_average_precision.mean()),
            "joint_minus_baseline_fold_ap": deltas,
            "joint_minus_baseline_mean_ap": float(np.mean(deltas))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/combined_mert")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/MJF_Solo_cleaned.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/solo_instrument_cv_results")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "training/bigru_layer6_cv_results")
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-tracks", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instrument-weight", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if not 1 <= args.layer <= 12 or args.folds < 2 or min(args.epochs, args.batch_tracks, args.threads) < 1 or args.instrument_weight < 0:
        parser.error("Require layer 1..12, folds >= 2, positive epochs/batch/threads, nonnegative instrument weight")
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(args.threads)
    tracks, frame = load_index(args.dataset_dir)
    targets, labeled = make_targets(frame, args.annotations)
    development, test = split_development_test(labeled, args.dataset_dir / "split.json")
    dev_rows = np.flatnonzero(frame.track.isin(set(development.track)).to_numpy())
    test_rows = np.flatnonzero(frame.track.isin(set(test.track)).to_numpy())
    y_dev = development.label.to_numpy(dtype=np.int64)
    y_test = test.label.to_numpy(dtype=np.int64)
    t_dev, t_test = targets[dev_rows], targets[test_rows]
    folds = list(StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(
        development, y_dev, groups=frame.iloc[dev_rows].group_id))
    fold_ids = np.full(len(development), -1, dtype=np.int16)
    for fold, (train_rows, val_rows) in enumerate(folds, 1):
        if set(y_dev[train_rows]) != {0, 1} or set(y_dev[val_rows]) != {0, 1}:
            raise ValueError(f"Fold {fold} misses a solo class")
        if set(frame.iloc[dev_rows[train_rows]].group_id) & set(frame.iloc[dev_rows[val_rows]].group_id):
            raise ValueError("Group leakage")
        fold_ids[val_rows] = fold
    if (fold_ids < 0).any():
        raise ValueError("Incomplete CV folds")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labeled.loc[targets >= 0, KEYS + ["source", "instrument_true"]].to_csv(
        args.output_dir / "instrument_targets.csv", index=False)
    settings = {"model": "solo_instrument_bigru_v1", "layer": args.layer, "folds": args.folds,
                "epochs": args.epochs, "seed": args.seed, "device": device_name,
                "batch_tracks": args.batch_tracks, "instrument_weight": args.instrument_weight,
                "classes": CLASSES, "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest()}
    signature = dataset_signature(args.dataset_dir, tracks, settings)
    matrix = load_layer(tracks, frame, args.layer)
    x_dev = matrix[dev_rows]
    scores = np.full(len(development), np.nan, dtype=np.float32)
    instruments = np.full(len(development), -1, dtype=np.int16)
    fold_results = []
    for fold, (train_rows, val_rows) in enumerate(folds, 1):
        cache = args.output_dir / "cache" / f"fold_{fold:02d}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                if str(saved["signature"]) != signature or not np.array_equal(saved["rows"], val_rows):
                    raise ValueError(f"Stale cache {cache}; choose another output directory")
                val_scores, val_instruments = saved["scores"], saved["instruments"]
                seconds = float(saved["seconds"])
        else:
            train, validation, _, _ = preprocess_fold(x_dev[train_rows], x_dev[val_rows])
            train = np.ascontiguousarray(train, dtype=np.float32)
            validation = np.ascontiguousarray(validation, dtype=np.float32)
            print(f"Fold {fold}/{args.folds}: {len(train_rows)} train, {len(val_rows)} validation windows", flush=True)
            model, seconds = fit_joint(train, y_dev[train_rows], t_dev[train_rows],
                                       development.iloc[train_rows].reset_index(drop=True),
                                       epochs=args.epochs, batch_tracks=args.batch_tracks,
                                       seed=args.seed, device=device, instrument_weight=args.instrument_weight)
            val_scores, val_instruments = predict_joint(model, validation,
                development.iloc[val_rows].reset_index(drop=True), device)
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, signature=signature, rows=val_rows,
                                    scores=val_scores, instruments=val_instruments, seconds=seconds)
            os.replace(temporary, cache)
            del model
        scores[val_rows], instruments[val_rows] = val_scores, val_instruments
        result = {"model": "solo_instrument_bigru", "layer": args.layer,
                  "fold": fold, "val_average_precision": float(average_precision_score(y_dev[val_rows], val_scores)),
                  "fit_seconds": round(seconds, 2), "val_tracks": int(development.iloc[val_rows].track.nunique())}
        for source, item in instrument_metrics(development.iloc[val_rows], t_dev[val_rows], val_instruments,
                                                (val_scores >= 0.5).astype(np.int8)).items():
            result[f"{source}_conditional_macro_f1"] = item["conditional_macro_f1"]
        fold_results.append(result)
        print(f"Fold {fold}: solo AP={result['val_average_precision']:.4f}", flush=True)
    if not np.isfinite(scores).all() or (instruments < 0).any():
        raise ValueError("Incomplete CV predictions")
    threshold = choose_threshold(y_dev, scores)
    smoothing, grid = choose_smoothing(y_dev, scores, development[KEYS], threshold)
    smooth_args = {key: smoothing[key] for key in ("max_gap_windows", "min_run_windows")}
    oof = prediction_frame(development, scores, instruments, t_dev, threshold, smooth_args, fold_ids)
    full, heldout, imputer, scaler = preprocess_fold(x_dev, matrix[test_rows])
    full = np.ascontiguousarray(full, dtype=np.float32)
    heldout = np.ascontiguousarray(heldout, dtype=np.float32)
    print("Final fit on all development tracks", flush=True)
    model, seconds = fit_joint(full, y_dev, t_dev, development, epochs=args.epochs,
                               batch_tracks=args.batch_tracks, seed=args.seed, device=device,
                               instrument_weight=args.instrument_weight)
    test_scores, test_instruments = predict_joint(model, heldout, test, device)
    test_output = prediction_frame(test, test_scores, test_instruments, t_test, threshold, smooth_args)
    metrics = {
        "model": "solo_instrument_bigru", "selected_layer": args.layer, "cv_folds": args.folds,
        "epochs": args.epochs, "instrument_weight": args.instrument_weight, "device": device_name,
        "instrument_classes": CLASSES,
        "cv_mean_average_precision": float(np.mean([row["val_average_precision"] for row in fold_results])),
        "cv_std_average_precision": float(np.std([row["val_average_precision"] for row in fold_results])),
        "cv_pooled_oof_average_precision": float(average_precision_score(y_dev, scores)),
        "cv_instruments": instrument_metrics(development, t_dev, instruments, oof.prediction.to_numpy()),
        "cv_raw": evaluation_metrics(y_dev, oof.raw_prediction.to_numpy()),
        "cv_smoothed": evaluation_metrics(y_dev, oof.prediction.to_numpy()),
        "test_average_precision": float(average_precision_score(y_test, test_scores)),
        "test_instruments": instrument_metrics(test, t_test, test_instruments, test_output.prediction.to_numpy()),
        "test_raw": evaluation_metrics(y_test, test_output.raw_prediction.to_numpy()),
        "test_smoothed": evaluation_metrics(y_test, test_output.prediction.to_numpy()),
        "threshold": threshold, "smoothing": smooth_args, "final_fit_seconds": round(seconds, 2),
    }
    metrics["baseline_comparison"] = baseline_comparison(args.baseline_dir, development, fold_ids, fold_results)
    pd.DataFrame(fold_results).to_csv(args.output_dir / "cv_fold_results.csv", index=False)
    pd.DataFrame([{ "model": "solo_instrument_bigru", "layer": args.layer,
                    "mean_fold_average_precision": metrics["cv_mean_average_precision"],
                    "std_fold_average_precision": metrics["cv_std_average_precision"] }]).to_csv(
                        args.output_dir / "cv_results.csv", index=False)
    grid.to_csv(args.output_dir / "smoothing_cv.csv", index=False)
    oof.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    test_output.to_csv(args.output_dir / "test_predictions.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump({"model_name": "solo_instrument_bigru", "layer": args.layer,
                 "classes": CLASSES, "model_state": {key: value.detach().cpu().numpy().copy()
                                                  for key, value in model.state_dict().items()},
                 "imputer": imputer, "scaler": scaler, "threshold": threshold,
                 "smoothing": smooth_args}, args.output_dir / "model.joblib")
    print(f"CV solo AP={metrics['cv_mean_average_precision']:.4f}; "
          f"test solo AP={metrics['test_average_precision']:.4f}", flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available
    refresh_report_if_available()
