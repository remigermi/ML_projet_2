"""Track-wise postprocessing for overlapping solo detection windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


def contiguous_track_positions(metadata: pd.DataFrame) -> list[np.ndarray]:
    """Return ordered track runs, breaking at missing window IDs when available."""
    starts = metadata["start_time"].to_numpy()
    ids = metadata["window_id"].to_numpy() if "window_id" in metadata else None
    runs = []
    for positions in metadata.groupby("track", sort=False).indices.values():
        positions = np.asarray(positions, dtype=np.int64)
        positions = positions[np.argsort(starts[positions], kind="stable")]
        if ids is None:
            runs.append(positions)
        else:
            runs.extend(np.split(positions, np.flatnonzero(np.diff(ids[positions]) != 1) + 1))
    return runs


def smooth_predictions(
    predictions: np.ndarray,
    metadata: pd.DataFrame,
    max_gap_windows: int = 0,
    min_run_windows: int = 1,
) -> np.ndarray:
    """Fill short internal gaps, then remove short solo runs within each track.

    ``predictions`` and ``metadata`` must have the same row order. Windows are
    ordered by ``start_time`` within each track before smoothing.
    """
    if max_gap_windows < 0 or min_run_windows < 1:
        raise ValueError("max_gap_windows must be >= 0 and min_run_windows >= 1")
    if len(predictions) != len(metadata):
        raise ValueError("Predictions and metadata have different lengths")
    if not {"track", "start_time"}.issubset(metadata.columns):
        raise ValueError("Metadata must contain track and start_time")

    result = np.asarray(predictions, dtype=np.int8).copy()
    if not np.isin(result, (0, 1)).all():
        raise ValueError("Predictions must be binary")
    for positions in contiguous_track_positions(metadata):
        sequence = result[positions].copy()

        if max_gap_windows:
            i = 0
            while i < len(sequence):
                if sequence[i] == 1:
                    i += 1
                    continue
                start = i
                while i < len(sequence) and sequence[i] == 0:
                    i += 1
                if start > 0 and i < len(sequence) and i - start <= max_gap_windows:
                    sequence[start:i] = 1

        if min_run_windows > 1:
            i = 0
            while i < len(sequence):
                if sequence[i] == 0:
                    i += 1
                    continue
                start = i
                while i < len(sequence) and sequence[i] == 1:
                    i += 1
                if i - start < min_run_windows:
                    sequence[start:i] = 0

        result[positions] = sequence

    return result
