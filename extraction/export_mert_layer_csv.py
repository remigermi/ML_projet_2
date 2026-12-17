"""Export one MERT layer from per-track NPZ shards for the classical baselines.

The NPZ shards store float16 values. This avoids extracting MERT a second time,
but scores can differ slightly from runs based on the original float32 CSV.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["track", "window_id", "start_time", "end_time"]
FEATURES = [item for index in range(768) for item in (f"mert_mean_{index}", f"mert_std_{index}")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, default=ROOT / "data/mert_layer_parts")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features/mert_features.csv")
    parser.add_argument("--layer", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--max-tracks", type=int, default=None, help="Limit shards for a smoke test")
    args = parser.parse_args()
    files = sorted(args.parts_dir.glob("*.npz"))
    if args.max_tracks is not None:
        if args.max_tracks < 1:
            parser.error("--max-tracks must be positive")
        files = files[:args.max_tracks]
    if not files:
        raise FileNotFoundError(f"No NPZ shards in {args.parts_dir}")
    if args.max_tracks is None and len(files) != 100:
        raise ValueError(f"Expected 100 MJF shards, found {len(files)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    rows = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(KEYS + FEATURES)
            for path in files:
                with np.load(path, allow_pickle=False) as shard:
                    track = str(shard["track"])
                    ids = shard["window_id"]
                    starts = shard["start_time"]
                    ends = shard["end_time"]
                    values = shard["features"][args.layer - 1].astype(np.float32)
                if values.shape != (len(ids), 1536) or not (len(ids) == len(starts) == len(ends)):
                    raise ValueError(f"Invalid shard shape: {path}")
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite features: {path}")
                for window_id, start, end, features in zip(ids, starts, ends, values):
                    writer.writerow([track, int(window_id), float(start), float(end), *features.tolist()])
                rows += len(ids)
        if args.max_tracks is None and rows != 17433:
            raise ValueError(f"Expected 17,433 MJF windows, found {rows}")
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Exported {rows} layer-{args.layer} windows to {args.output}")


if __name__ == "__main__":
    main()
