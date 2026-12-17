"""Track-grouped CV for MERT clustering and solo-instrument recognition.

Run from the repository root::

    python -m training.cluster_instruments_cv

The 12-layer NPZ shards are preferred when present (layer 6 by default).
Otherwise the script uses the existing layer-12 MERT CSV. The held-out test
tracks in data/split.json are never used for fitting or scoring.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    classification_report,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["track", "window_id", "start_time", "end_time"]
CLASSES = ("guitare", "saxophone", "piano", "autre")
SOLO_K = (2, 4, 8)
INSTRUMENT_K = (4, 8)


def join_labels(frame: pd.DataFrame, labels_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    if frame.duplicated(KEYS).any() or labels.duplicated(KEYS).any():
        raise ValueError("Duplicate window keys in features or labels")
    merged = frame.merge(labels[KEYS + ["label"]], on=KEYS, how="left",
                         validate="one_to_one", sort=False)
    if len(merged) != len(labels) or merged.label.isna().any():
        raise ValueError("MERT windows do not match solo_labels.csv")
    if set(merged.label.unique()) != {0, 1}:
        raise ValueError("Expected both solo and non-solo windows")
    return merged


def load_csv(path: Path, labels_path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    columns = pd.read_csv(path, nrows=0).columns
    features = [f"mert_{stat}_{i}" for stat in ("mean", "std") for i in range(768)]
    if not set(KEYS + features).issubset(columns):
        raise ValueError("Expected 768 MERT means and 768 standard deviations")
    data = pd.read_csv(path, dtype={name: np.float32 for name in features})
    matrix = data[features].to_numpy(dtype=np.float32, copy=True)
    frame = join_labels(data[KEYS].copy(), labels_path)
    return matrix, frame


def load_parts(directory: Path, layer: int, labels_path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No 12-layer NPZ files in {directory}")
    arrays: list[np.ndarray] = []
    metadata: list[pd.DataFrame] = []
    seen: set[str] = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as part:
            track = str(part["track"])
            values = part["features"]
            ids = part["window_id"]
            starts = part["start_time"]
            ends = part["end_time"]
            if track in seen or values.ndim != 3 or values.shape[0] != 12 or values.shape[2] != 1536:
                raise ValueError(f"Invalid or duplicate feature shard: {path}")
            if values.shape[1] != len(ids) or not (len(ids) == len(starts) == len(ends)):
                raise ValueError(f"Window count mismatch: {path}")
            if not np.array_equal(ids, np.arange(len(ids))):
                raise ValueError(f"Nonsequential windows: {path}")
            arrays.append(values[layer - 1].astype(np.float32))
            metadata.append(pd.DataFrame({"track": track, "window_id": ids,
                                          "start_time": starts, "end_time": ends}))
            seen.add(track)
    frame = join_labels(pd.concat(metadata, ignore_index=True), labels_path)
    return np.concatenate(arrays), frame


def instrument_category(value: str) -> str | None:
    normalized = "".join(char for char in unicodedata.normalize("NFKD", value.casefold())
                         if not unicodedata.combining(char)).strip()
    if not normalized or "/" in normalized or ";" in normalized:
        return None
    if normalized.startswith("guitare"):
        return "guitare"
    if normalized.startswith("saxophone"):
        return "saxophone"
    if normalized == "piano":
        return "piano"
    return "autre"


def add_instruments(frame: pd.DataFrame, annotations_path: Path) -> pd.DataFrame:
    annotations = pd.read_csv(annotations_path)
    if annotations[["track", "instrument", "start_time", "end_time"]].isna().any().any():
        raise ValueError("Incomplete instrument annotations")
    if (annotations.end_time <= annotations.start_time).any():
        raise ValueError("Invalid instrument intervals")
    names = np.full(len(frame), "", dtype=object)
    ambiguous = np.zeros(len(frame), dtype=bool)
    tracks = frame.track.to_numpy()
    centers = (frame.start_time.to_numpy() + frame.end_time.to_numpy()) / 2
    for track, group in annotations.groupby("track"):
        rows = np.flatnonzero(tracks == track)
        for interval in group.itertuples(index=False):
            hit = rows[(centers[rows] >= interval.start_time) &
                       (centers[rows] < interval.end_time)]
            category = instrument_category(interval.instrument)
            if category is None:
                ambiguous[hit] = True
                continue
            ambiguous[hit] |= (names[hit] != "") & (names[hit] != category)
            names[hit] = category
    names[ambiguous] = ""
    if np.any((frame.label.to_numpy() == 0) & (names != "")):
        raise ValueError("Instrument labels conflict with binary solo labels")
    result = frame.copy()
    result["instrument"] = names
    return result


def development_rows(frame: pd.DataFrame, split_path: Path) -> np.ndarray:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    groups = [set(split[name]) for name in ("train", "val", "test")]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Overlapping split tracks")
    if set(frame.track) != set.union(*groups):
        raise ValueError("Split tracks do not match feature tracks")
    return np.flatnonzero(frame.track.isin(groups[0] | groups[1]).to_numpy())


def majority_mapping(clusters: np.ndarray, labels: np.ndarray, n_clusters: int,
                     classes: tuple[str, ...]) -> tuple[list[str], list[dict]]:
    mapping: list[str] = []
    profiles: list[dict] = []
    for cluster in range(n_clusters):
        votes = np.array([np.sum((clusters == cluster) & (labels == name)) for name in classes])
        chosen = classes[int(votes.argmax())]
        mapping.append(chosen)
        profiles.append({"cluster": cluster, "train_windows": int(votes.sum()),
                         "mapped_class": chosen, **{f"train_{name}": int(votes[i])
                                                    for i, name in enumerate(classes)}})
    return mapping, profiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("auto", "parts", "csv"), default="auto")
    parser.add_argument("--parts-dir", type=Path, default=ROOT / "data/mert_layer_parts")
    parser.add_argument("--features", type=Path, default=ROOT / "data/mert_features.csv")
    parser.add_argument("--layer", type=int, default=6)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/solo_labels.csv")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/MJF_Solo_cleaned.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data/split.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--pca-components", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.layer <= 12 or args.folds < 2 or args.pca_components < 2 or args.threads < 1:
        parser.error("Require layer 1..12, folds >= 2, PCA components >= 2, threads >= 1")
    source = args.source
    if source == "auto":
        source = "parts" if any(args.parts_dir.glob("*.npz")) else "csv"
    if source == "csv" and args.layer != 6:
        print("CSV source contains only layer 12; --layer is ignored", flush=True)
    actual_layer = args.layer if source == "parts" else 12
    if source == "csv":
        print("12-layer shards unavailable: using existing MERT layer-12 CSV", flush=True)
        matrix, frame = load_csv(args.features, args.labels)
    else:
        matrix, frame = load_parts(args.parts_dir, actual_layer, args.labels)
    if matrix.shape != (len(frame), 1536) or not np.isfinite(matrix).all():
        raise ValueError("Invalid MERT matrix")
    frame = add_instruments(frame, args.annotations)
    dev = development_rows(frame, args.split)
    frame = frame.iloc[dev].reset_index(drop=True)
    matrix = matrix[dev]
    y = frame.label.to_numpy(dtype=np.int64)
    instruments = frame.instrument.to_numpy()
    if set(instruments[instruments != ""]) != set(CLASSES):
        raise ValueError("Expected all four instrument classes in development data")
    folds = list(StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42).split(
        matrix, y, groups=frame.track))
    output = args.output_dir or ROOT / f"results/clustering_mert_layer{actual_layer}"
    output.mkdir(parents=True, exist_ok=True)
    solo_oof = frame[KEYS + ["label"]].copy()
    instrument_oof = frame.loc[instruments != "", KEYS + ["instrument"]].copy()
    metrics: list[dict] = []
    profiles: list[dict] = []
    instrument_profiles: list[dict] = []
    print(f"Layer {actual_layer}, {len(frame)} development windows, "
          f"{frame.track.nunique()} tracks, {np.sum(instruments != '')} instrument windows",
          flush=True)
    with threadpool_limits(limits=args.threads):
        for fold, (train_rows, val_rows) in enumerate(folds, 1):
            if set(frame.track.iloc[train_rows]) & set(frame.track.iloc[val_rows]):
                raise ValueError(f"Track leakage in fold {fold}")
            if len(train_rows) <= args.pca_components or len(val_rows) == 0:
                raise ValueError(f"Insufficient windows in fold {fold}")
            scaler = StandardScaler()
            x_train = scaler.fit_transform(matrix[train_rows])
            x_val = scaler.transform(matrix[val_rows])
            pca = PCA(n_components=args.pca_components, svd_solver="randomized",
                      random_state=42, iterated_power=3)
            x_train = pca.fit_transform(x_train)
            x_val = pca.transform(x_val)
            solo_oof.loc[val_rows, "fold"] = fold
            train_instrument_rows = np.flatnonzero(instruments[train_rows] != "")
            val_instrument_rows = np.flatnonzero(instruments[val_rows] != "")
            if set(instruments[train_rows][train_instrument_rows]) != set(CLASSES):
                raise ValueError(f"Fold {fold} training misses an instrument class")
            if len(val_instrument_rows) == 0:
                raise ValueError(f"Fold {fold} has no annotated instrument windows")
            instrument_oof.loc[frame.index[val_rows[val_instrument_rows]], "fold"] = fold
            metrics.append({"fold": fold, "task": "solo", "method": "prevalence",
                            "n_validation": len(val_rows),
                            "average_precision": float(np.mean(y[val_rows])),
                            "f1": 0.0})
            for k in SOLO_K:
                model = KMeans(n_clusters=k, n_init=5, random_state=42)
                train_clusters = model.fit_predict(x_train)
                val_clusters = model.predict(x_val)
                rates = np.array([(np.sum(y[train_rows][train_clusters == c]) + 1) /
                                  (np.sum(train_clusters == c) + 2) for c in range(k)])
                scores = rates[val_clusters]
                solo_oof.loc[val_rows, f"k{k}_score"] = scores
                solo_oof.loc[val_rows, f"k{k}_cluster"] = val_clusters
                metrics.append({"fold": fold, "task": "solo", "method": f"kmeans_{k}",
                                "n_validation": len(val_rows),
                                "average_precision": average_precision_score(y[val_rows], scores),
                                "f1": f1_score(y[val_rows], scores >= 0.5, zero_division=0),
                                "ari": adjusted_rand_score(y[val_rows], val_clusters),
                                "nmi": normalized_mutual_info_score(y[val_rows], val_clusters)})
                for cluster in range(k):
                    profiles.append({"fold": fold, "k": k, "cluster": cluster,
                                     "train_windows": int(np.sum(train_clusters == cluster)),
                                     "train_solo_rate": float(rates[cluster]),
                                     "validation_windows": int(np.sum(val_clusters == cluster)),
                                     "validation_solo_rate": float(np.mean(y[val_rows][val_clusters == cluster]))
                                     if np.any(val_clusters == cluster) else np.nan})
            for k in INSTRUMENT_K:
                model = KMeans(n_clusters=k, n_init=5, random_state=42)
                train_clusters = model.fit_predict(x_train[train_instrument_rows])
                val_clusters = model.predict(x_val[val_instrument_rows])
                mapping, cluster_profiles = majority_mapping(
                    train_clusters, instruments[train_rows][train_instrument_rows], k, CLASSES)
                predictions = np.asarray(mapping)[val_clusters]
                selected = val_rows[val_instrument_rows]
                instrument_oof.loc[frame.index[selected], f"k{k}_prediction"] = predictions
                true = instruments[selected]
                metrics.append({"fold": fold, "task": "instrument", "method": f"kmeans_{k}",
                                "n_validation": len(selected),
                                "accuracy": accuracy_score(true, predictions),
                                "macro_f1": f1_score(true, predictions, labels=CLASSES,
                                                     average="macro", zero_division=0),
                                "ari": adjusted_rand_score(true, val_clusters),
                                "nmi": normalized_mutual_info_score(true, val_clusters)})
                instrument_profiles.extend({"fold": fold, "k": k, **row}
                                           for row in cluster_profiles)
            selected = val_rows[val_instrument_rows]
            true = instruments[selected]
            majority = pd.Series(instruments[train_rows][train_instrument_rows]).value_counts().idxmax()
            majority_predictions = np.full(len(selected), majority)
            metrics.append({"fold": fold, "task": "instrument", "method": "majority",
                            "n_validation": len(selected),
                            "accuracy": accuracy_score(true, majority_predictions),
                            "macro_f1": f1_score(true, majority_predictions, labels=CLASSES,
                                                 average="macro", zero_division=0)})
            classifier = LogisticRegression(alpha=1.0, solver="lbfgs",
                                            class_weight="balanced", max_iter=500)
            classifier.fit(x_train[train_instrument_rows],
                           instruments[train_rows][train_instrument_rows])
            predictions = classifier.predict(x_val[val_instrument_rows])
            instrument_oof.loc[frame.index[selected], "logistic_prediction"] = predictions
            metrics.append({"fold": fold, "task": "instrument", "method": "logistic",
                            "n_validation": len(selected),
                            "accuracy": accuracy_score(true, predictions),
                            "macro_f1": f1_score(true, predictions, labels=CLASSES,
                                                 average="macro", zero_division=0)})
            print(f"Fold {fold}/{args.folds}: solo AP k=2/4/8 "
                  f"{[round(m['average_precision'], 3) for m in metrics if m['fold'] == fold and m['method'].startswith('kmeans_') and m['task'] == 'solo']}; "
                  f"instrument logistic macro-F1 {metrics[-1]['macro_f1']:.3f}", flush=True)
    fold_metrics = pd.DataFrame(metrics)
    summary = fold_metrics.groupby(["task", "method"], as_index=False).agg(
        n_validation=("n_validation", "sum"),
        average_precision=("average_precision", "mean"),
        average_precision_std=("average_precision", "std"),
        f1=("f1", "mean"), accuracy=("accuracy", "mean"),
        macro_f1=("macro_f1", "mean"), ari=("ari", "mean"), nmi=("nmi", "mean"))
    report = classification_report(instrument_oof.instrument,
                                   instrument_oof.logistic_prediction,
                                   labels=CLASSES, output_dict=True, zero_division=0)
    fold_metrics.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    solo_oof.to_csv(output / "oof_solo.csv", index=False)
    instrument_oof.to_csv(output / "oof_instrument.csv", index=False)
    pd.DataFrame(profiles).to_csv(output / "solo_cluster_profiles.csv", index=False)
    pd.DataFrame(instrument_profiles).to_csv(output / "instrument_cluster_profiles.csv", index=False)
    (output / "instrument_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    metadata = {"source": source, "layer": actual_layer, "folds": args.folds,
                "pca_components": args.pca_components, "threads": args.threads,
                "development_tracks": int(frame.track.nunique()),
                "development_windows": len(frame),
                "solo_windows": int(y.sum()),
                "instrument_windows": int(np.sum(instruments != "")),
                "instrument_class_counts": pd.Series(instruments[instruments != ""]).value_counts().to_dict(),
                "test_tracks_used": 0}
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
    from training._report_hook import refresh_report_if_available

    refresh_report_if_available()
