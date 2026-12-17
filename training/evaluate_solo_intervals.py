"""Evaluate MJF solo intervals from window predictions of the selected CNN.

Run from the repository root::

    .venv/Scripts/python -m training.evaluate_solo_intervals

Only existing out-of-fold and held-out test predictions are used. No model is
retrained and no threshold is selected on the test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
Interval = tuple[float, float]
IOU_THRESHOLDS = (0.1, 0.5)


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    """Binary solos touching at a boundary form one continuous event."""
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def predicted_intervals(group: pd.DataFrame, column: str) -> list[Interval]:
    """Map positive center labels to time cells bounded halfway to neighbors.

    The first and last cells extend to the observed window coverage. Missing
    window IDs break runs so an unobserved section is never filled implicitly.
    """
    group = group.sort_values("window_id")
    values = group[column].to_numpy()
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"{column} is not binary")
    ids = group.window_id.to_numpy()
    starts = group.start_time.to_numpy(dtype=float)
    ends = group.end_time.to_numpy(dtype=float)
    centers = (starts + ends) / 2
    if np.any(np.diff(ids) <= 0) or np.any(np.diff(centers) <= 0):
        raise ValueError("Window IDs and centers must increase within a track")

    intervals: list[Interval] = []
    i = 0
    while i < len(values):
        if values[i] == 0:
            i += 1
            continue
        first = i
        i += 1
        while i < len(values) and values[i] == 1 and ids[i] == ids[i - 1] + 1:
            i += 1
        last = i - 1
        begin = (centers[first - 1] + centers[first]) / 2 if first and ids[first] == ids[first - 1] + 1 else starts[first]
        finish = (centers[last] + centers[last + 1]) / 2 if last + 1 < len(values) and ids[last + 1] == ids[last] + 1 else ends[last]
        intervals.append((float(begin), float(finish)))
    return intervals


def reference_intervals(group: pd.DataFrame, annotations: pd.DataFrame) -> list[Interval]:
    lower = float(group.start_time.min())
    upper = float(group.end_time.max())
    clipped = [(max(lower, float(row.start_time)), min(upper, float(row.end_time)))
               for row in annotations.itertuples(index=False)]
    return merge_intervals(clipped)


def overlap_seconds(reference: list[Interval], predicted: list[Interval]) -> float:
    i = j = 0
    overlap = 0.0
    while i < len(reference) and j < len(predicted):
        overlap += max(0.0, min(reference[i][1], predicted[j][1]) - max(reference[i][0], predicted[j][0]))
        if reference[i][1] <= predicted[j][1]:
            i += 1
        else:
            j += 1
    return overlap


def match_intervals(reference: list[Interval], predicted: list[Interval], threshold: float) -> list[tuple[int, int, float]]:
    """Maximize the number of one-to-one IoU matches, then their total IoU."""
    if not reference or not predicted:
        return []
    iou = np.zeros((len(reference), len(predicted)), dtype=float)
    for i, (start, end) in enumerate(reference):
        for j, (other_start, other_end) in enumerate(predicted):
            intersection = max(0.0, min(end, other_end) - max(start, other_start))
            if intersection:
                union = (end - start) + (other_end - other_start) - intersection
                iou[i, j] = intersection / union
    valid = iou >= threshold
    # The bonus makes a larger matching preferable to any IoU gain from fewer matches.
    weights = np.where(valid, min(len(reference), len(predicted)) + 1 + iou, 0.0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols) if valid[i, j]]


def prf(true_positives: float, predicted_total: float, reference_total: float) -> dict[str, float | None]:
    precision = true_positives / predicted_total if predicted_total else None
    recall = true_positives / reference_total if reference_total else None
    f1 = 2 * true_positives / (predicted_total + reference_total) if predicted_total + reference_total else None
    return {"precision": precision, "recall": recall, "f1": f1}


def checked_predictions(path: Path, annotations: pd.DataFrame, no_solo: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"track", "window_id", "start_time", "end_time", "label", "raw_prediction", "prediction"}
    if not required.issubset(frame):
        raise ValueError(f"{path} lacks columns {sorted(required - set(frame))}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError(f"{path} contains no data or missing values")
    if frame.duplicated(["track", "window_id"]).any():
        raise ValueError(f"{path} contains duplicate windows")
    if not np.isin(frame.label, (0, 1)).all() or (frame.end_time <= frame.start_time).any():
        raise ValueError(f"{path} contains invalid labels or windows")
    unknown = set(frame.track) - set(annotations.track) - no_solo
    if unknown:
        raise ValueError(f"Tracks without verified annotations: {sorted(unknown)}")
    # Detect stale predictions created before an annotation correction.
    centers = (frame.start_time.to_numpy() + frame.end_time.to_numpy()) / 2
    expected = np.zeros(len(frame), dtype=np.int8)
    by_track = frame.groupby("track", sort=False).indices
    for track, rows in by_track.items():
        for annotation in annotations.loc[annotations.track == track].itertuples(index=False):
            expected[rows] |= ((centers[rows] >= annotation.start_time) &
                               (centers[rows] < annotation.end_time))
    if not np.array_equal(expected, frame.label.to_numpy()):
        raise ValueError(f"{path} contains labels inconsistent with the current annotations")
    return frame


def evaluate(frame: pd.DataFrame, annotations: pd.DataFrame, split: str, variant: str, column: str):
    counts = {threshold: 0 for threshold in IOU_THRESHOLDS}
    predicted_count = reference_count = 0
    predicted_seconds = reference_seconds = overlap = 0.0
    onset_errors: list[float] = []
    offset_errors: list[float] = []
    paired_within_5s = 0
    predicted_rows: list[dict] = []
    reference_rows: list[dict] = []
    match_rows: list[dict] = []
    track_rows: list[dict] = []

    for track, group in frame.groupby("track", sort=True):
        truth = reference_intervals(group, annotations.loc[annotations.track == track])
        prediction = predicted_intervals(group, column)
        for start, end in truth:
            reference_rows.append({"split": split, "track": track, "start_time": start, "end_time": end})
        for start, end in prediction:
            predicted_rows.append({"split": split, "variant": variant, "track": track,
                                   "start_time": start, "end_time": end})
        reference_count += len(truth)
        predicted_count += len(prediction)
        ref_duration = sum(end - start for start, end in truth)
        pred_duration = sum(end - start for start, end in prediction)
        shared = overlap_seconds(truth, prediction)
        reference_seconds += ref_duration
        predicted_seconds += pred_duration
        overlap += shared
        matches = {threshold: match_intervals(truth, prediction, threshold) for threshold in IOU_THRESHOLDS}
        for threshold in IOU_THRESHOLDS:
            counts[threshold] += len(matches[threshold])
        for i, j, iou in matches[0.1]:
            onset_error = prediction[j][0] - truth[i][0]
            offset_error = prediction[j][1] - truth[i][1]
            onset_errors.append(abs(onset_error))
            offset_errors.append(abs(offset_error))
            paired_within_5s += abs(onset_error) <= 5 and abs(offset_error) <= 5
            match_rows.append({"split": split, "variant": variant, "track": track,
                               "reference_start": truth[i][0], "reference_end": truth[i][1],
                               "predicted_start": prediction[j][0], "predicted_end": prediction[j][1],
                               "iou": iou, "onset_error_s": onset_error, "offset_error_s": offset_error})
        track_rows.append({"split": split, "variant": variant, "track": track,
                           "reference_events": len(truth), "predicted_events": len(prediction),
                           "matched_iou_0_1": len(matches[0.1]), "matched_iou_0_5": len(matches[0.5]),
                           "event_f1_iou_0_5": prf(len(matches[0.5]), len(prediction), len(truth))["f1"],
                           "overlap_f1": prf(shared, pred_duration, ref_duration)["f1"]})

    metrics = {
        "tracks": int(frame.track.nunique()), "windows": len(frame),
        "reference_events": reference_count, "predicted_events": predicted_count,
        "event_iou_0_1": {"matched": counts[0.1], **prf(counts[0.1], predicted_count, reference_count)},
        "event_iou_0_5": {"matched": counts[0.5], **prf(counts[0.5], predicted_count, reference_count)},
        "time_overlap": {"reference_seconds": reference_seconds, "predicted_seconds": predicted_seconds,
                         "overlap_seconds": overlap, **prf(overlap, predicted_seconds, reference_seconds)},
        "boundaries_on_iou_0_1_matches": {
            "matched": len(onset_errors),
            "onset_absolute_error_median_s": float(np.median(onset_errors)) if onset_errors else None,
            "offset_absolute_error_median_s": float(np.median(offset_errors)) if offset_errors else None,
            "onset_absolute_error_mean_s": float(np.mean(onset_errors)) if onset_errors else None,
            "offset_absolute_error_mean_s": float(np.mean(offset_errors)) if offset_errors else None,
            "both_within_5s_count": int(paired_within_5s),
            "both_within_5s_reference_recall": paired_within_5s / reference_count if reference_count else None,
        },
    }
    return metrics, predicted_rows, reference_rows, match_rows, track_rows


def plot_results(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    categories = ("event_iou_0_1", "event_iou_0_5", "time_overlap")
    labels = ("Events IoU >= 0.1", "Events IoU >= 0.5", "Shared duration")
    x = np.arange(len(categories))
    choices = (("cv", "smoothed", "Smoothed CV", "#245A81"),
               ("test", "smoothed", "Smoothed test", "#E68A2E"))
    for i, (split, variant, label, color) in enumerate(choices):
        values = [summary[split][variant][name]["f1"] for name in categories]
        axes[0].bar(x + (i - 0.5) * 0.34, values, 0.34, label=label, color=color)
    axes[0].set_xticks(x, labels, rotation=12, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("F1")
    axes[0].set_title("Solo interval quality")
    axes[0].legend()

    for i, (split, variant, label, color) in enumerate(choices):
        boundary = summary[split][variant]["boundaries_on_iou_0_1_matches"]
        axes[1].bar(np.arange(2) + (i - 0.5) * 0.34,
                    [boundary["onset_absolute_error_median_s"], boundary["offset_absolute_error_median_s"]],
                    0.34, label=label, color=color)
    axes[1].set_xticks([0, 1], ["Start", "End"])
    axes[1].set_ylabel("Median absolute error (s)")
    axes[1].set_title("Matched event boundaries (IoU >= 0.1)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "results/layer_cv_results")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/annotations/MJF_Solo_cleaned.csv")
    parser.add_argument("--no-solo", type=Path, default=ROOT / "data/annotations/no_solo_tracks.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "training/solo_interval_results")
    args = parser.parse_args()
    annotations = pd.read_csv(args.annotations)
    if annotations[["track", "start_time", "end_time"]].isna().any().any() or (annotations.end_time <= annotations.start_time).any():
        raise ValueError("Annotations contain missing or invalid intervals")
    no_solo = set(pd.read_csv(args.no_solo).track)
    frames = {split: checked_predictions(args.predictions_dir / f"{name}_predictions.csv", annotations, no_solo)
              for split, name in (("cv", "oof"), ("test", "test"))}
    if set(frames["cv"].track) & set(frames["test"].track):
        raise ValueError("CV and test must contain disjoint tracks")

    summary: dict = {}
    predicted_rows: list[dict] = []
    reference_rows: list[dict] = []
    match_rows: list[dict] = []
    track_rows: list[dict] = []
    for split, frame in frames.items():
        summary[split] = {}
        for variant, column in (("raw", "raw_prediction"), ("smoothed", "prediction")):
            metrics, predictions, references, matches, tracks = evaluate(frame, annotations, split, variant, column)
            summary[split][variant] = metrics
            predicted_rows.extend(predictions)
            match_rows.extend(matches)
            track_rows.extend(tracks)
            if variant == "smoothed":
                reference_rows.extend(references)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary["method"] = {
        "source": str(args.predictions_dir), "annotations": str(args.annotations),
        "model": "selected temporal CNN, MERT layer 6, MJF only",
        "conversion": "positive runs, boundaries halfway between adjacent window centers; first and last cells extend to observed coverage",
        "reference": "adjacent/overlapping binary solo annotations merged; clipped to observed window coverage",
        "matching": "one-to-one maximum cardinality, then maximum IoU; tracks evaluated separately",
        "cv_note": "CV uses out-of-fold predictions; smoothing was selected on these same predictions",
        "test_note": "Test has been inspected across experiments and is exploratory",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(predicted_rows).to_csv(args.output_dir / "predicted_intervals.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(args.output_dir / "reference_intervals.csv", index=False)
    pd.DataFrame(match_rows).to_csv(args.output_dir / "matched_intervals_iou_0_1.csv", index=False)
    pd.DataFrame(track_rows).to_csv(args.output_dir / "per_track_metrics.csv", index=False)
    plot_results(summary, args.output_dir / "interval_metrics.png")

    for split in ("cv", "test"):
        for variant in ("raw", "smoothed"):
            result = summary[split][variant]
            print(f"{split} {variant}: {result['reference_events']} true, {result['predicted_events']} predicted, "
                  f"event F1@IoU0.5={result['event_iou_0_5']['f1']:.4f}, "
                  f"overlap F1={result['time_overlap']['f1']:.4f}")
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
