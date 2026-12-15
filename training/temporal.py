"""Track-wise postprocessing for overlapping solo detection windows."""

from __future__ import annotations

import numpy as np
import pandas as pd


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
    starts = metadata["start_time"].to_numpy()

    for positions in metadata.groupby("track", sort=False).indices.values():
        positions = np.asarray(positions)
        positions = positions[np.argsort(starts[positions], kind="stable")]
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
