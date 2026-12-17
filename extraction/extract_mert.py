"""Extract resumable MERT layer-12 features from decoded WAV files.

Run from the repository root with::

    .venv/Scripts/python -m extraction.extract_mert --audio-dir data/audio_pcm
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from extraction.feature_mert import MERTFeatureExtractor


AUDIO_DIR = Path("data/audio_pcm")
PART_DIR = Path("data/mert_parts")
OUTPUT = Path("data/features/mert_features.csv")
SAMPLE_RATE = 24000
WINDOW_SECONDS = 5.0
HOP_SECONDS = 2.5
LAYER = 12
BATCH_SIZE = 8


def track_id(path: Path) -> str:
    # Match the track IDs already stored in data/features/classical_features.csv.
    return path.name.removesuffix(".mp4.wav") + ".wav" if path.name.endswith(".mp4.wav") else path.name


def extract_track(path: Path, extractor: MERTFeatureExtractor, part: Path, batch_size: int = BATCH_SIZE) -> int:
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    window_size = int(WINDOW_SECONDS * sr)
    hop_size = int(HOP_SECONDS * sr)
    rows = []
    starts = range(0, len(audio) - window_size + 1, hop_size)

    for batch_start in range(0, len(starts), batch_size):
        batch_starts = [starts[index] for index in range(batch_start, min(batch_start + batch_size, len(starts)))]
        windows = [audio[start : start + window_size] for start in batch_starts]
        inputs = extractor.processor(windows, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {key: value.to(extractor.device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = extractor.model(**inputs, output_hidden_states=True, return_dict=True)
        states = getattr(outputs, "hidden_states", None)
        representation = states[LAYER] if states is not None else outputs.last_hidden_state
        representation = representation.cpu().numpy()
        means = np.mean(representation, axis=1)
        standard_deviations = np.std(representation, axis=1)

        for offset, start in enumerate(batch_starts):
            row = {
                "track": track_id(path),
                "window_id": batch_start + offset,
                "start_time": start / sr,
                "end_time": (start + window_size) / sr,
            }
            for index, (mean, std) in enumerate(zip(means[offset], standard_deviations[offset])):
                row[f"mert_mean_{index}"] = mean
                row[f"mert_std_{index}"] = std
            rows.append(row)

    if not rows:
        raise ValueError(f"No complete five-second window in {path}")

    temporary = part.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, part)
    return len(rows)


def combine(parts: list[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("wb") as destination:
        for index, part in enumerate(parts):
            with part.open("rb") as source:
                if index:
                    source.readline()  # Keep only the first CSV header.
                shutil.copyfileobj(source, destination)
    os.replace(temporary, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--part-dir", type=Path, default=PART_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    files = sorted(args.audio_dir.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"No WAV files found in {args.audio_dir}")

    unreadable = []
    for path in files:
        try:
            sf.info(path)
        except sf.LibsndfileError:
            unreadable.append(path.name)
    if unreadable:
        raise ValueError(
            f"{len(unreadable)}/{len(files)} audio files cannot be decoded as WAV. "
            f"First file: {unreadable[0]}. Supply decoded WAV files before extracting MERT."
        )

    args.part_dir.mkdir(parents=True, exist_ok=True)
    parts = [args.part_dir / f"{index:03d}.csv" for index in range(len(files))]
    pending = [(index, path, part) for index, (path, part) in enumerate(zip(files, parts), 1) if not part.exists()]
    pending.sort(key=lambda item: sf.info(item[1]).frames)
    print(f"{len(files)} audio files, {len(pending)} remaining", flush=True)

    if pending:
        extractor = MERTFeatureExtractor()
        for index, path, part in pending:
            count = extract_track(path, extractor, part, args.batch_size)
            print(f"{index}/{len(files)} {path.name}: {count} windows", flush=True)

    combine(parts, args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
