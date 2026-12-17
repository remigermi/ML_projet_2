"""Rebuild the 69 classical audio features from decoded MJF WAV files.

Run from the repository root::

    python -m extraction.extract_classical --audio-dir data/audio_pcm
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from data.prepare_data import prepare_audio
from extraction.features import extract_track_features


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["track", "window_id", "start_time", "end_time"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/audio_pcm")
    parser.add_argument("--output", type=Path, default=ROOT / "data/features/classical_features.csv")
    parser.add_argument("--max-tracks", type=int, default=None, help="Limit tracks for a smoke test")
    args = parser.parse_args()
    files = sorted(args.audio_dir.glob("*.wav"))
    if args.max_tracks is not None:
        if args.max_tracks < 1:
            parser.error("--max-tracks must be positive")
        files = files[:args.max_tracks]
    if not files:
        raise FileNotFoundError(f"No WAV files found in {args.audio_dir}")

    frames: list[pd.DataFrame] = []
    for index, path in enumerate(files, 1):
        windows, times, sr = prepare_audio(path, target_sr=22050, mono=True,
                                           window_duration=5.0, overlap=0.5)
        if len(windows) == 0:
            raise ValueError(f"Audio is shorter than one complete window: {path}")
        frame = extract_track_features(windows, times, sr, path.name)
        frames.append(frame)
        print(f"{index}/{len(files)} {path.name}: {len(frame)} windows", flush=True)

    result = pd.concat(frames, ignore_index=True)
    result = result[KEYS + [column for column in result if column not in KEYS]]
    if result.duplicated(KEYS).any():
        raise ValueError("Duplicate window identifiers in extracted features")
    if args.max_tracks is None and (len(files) != 100 or len(result) != 17433):
        raise ValueError(f"Expected 100 tracks and 17,433 windows, got {len(files)} and {len(result)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    try:
        result.to_csv(temporary, index=False)
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {result.shape[0]} windows and {result.shape[1] - len(KEYS)} features to {args.output}")


if __name__ == "__main__":
    main()
