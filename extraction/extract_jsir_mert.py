"""Extract all 12 MERT-v1-95M layers from 24 kHz mono JSIR FLAC files.

Each recording produces one resumable, atomically written NPZ named after its
YouTube ID. The output features have shape (12, windows, 1536): interleaved mean
and standard deviation of the 768 hidden units over 5-second windows with a
2.5-second hop, stored as float16.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from extraction.feature_mert import MERTFeatureExtractor


SAMPLE_RATE = 24_000
WINDOW_SECONDS = 5.0
HOP_SECONDS = 2.5
LAYERS = 12
WIDTH = 1536
WINDOW_FRAMES = round(SAMPLE_RATE * WINDOW_SECONDS)
HOP_FRAMES = round(SAMPLE_RATE * HOP_SECONDS)


def expected_windows(frames: int, maximum: int | None = None) -> int:
    count = max(0, (frames - WINDOW_FRAMES) // HOP_FRAMES + 1)
    return min(count, maximum) if maximum is not None else count


def validate_part(path: Path, track_id: str, count: int) -> None:
    with np.load(path, allow_pickle=False) as part:
        features = part["features"]
        ids = part["window_id"]
        starts = part["start_time"]
        ends = part["end_time"]
        if str(part["track"]) != track_id or features.shape != (LAYERS, count, WIDTH):
            raise ValueError(f"Existing MERT shard does not match {track_id}: {path}")
        if not np.array_equal(ids, np.arange(count)) or not np.isfinite(features).all():
            raise ValueError(f"Invalid MERT shard: {path}")
        if not np.allclose(starts, ids * HOP_SECONDS) or not np.allclose(ends, starts + WINDOW_SECONDS):
            raise ValueError(f"Invalid MERT times: {path}")


def extract_track(path: Path, output: Path, extractor: MERTFeatureExtractor,
                  batch_size: int, maximum: int | None = None) -> int:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if sample_rate != SAMPLE_RATE or audio.ndim != 1:
        raise ValueError(f"Expected 24 kHz mono FLAC: {path}")
    count = expected_windows(len(audio), maximum)
    if count == 0:
        raise ValueError(f"Recording shorter than {WINDOW_SECONDS}s: {path}")
    if len(extractor.model.encoder.layers) != LAYERS:
        raise ValueError("Expected exactly 12 MERT transformer layers")

    pooled: dict[int, np.ndarray] = {}

    handles = []
    for layer, module in enumerate(extractor.model.encoder.layers, 1):
        def collect(_module, _inputs, result, layer=layer):
            hidden = result[0] if isinstance(result, tuple) else result
            hidden = hidden.detach().float()
            means = hidden.mean(dim=1)
            stds = hidden.std(dim=1, unbiased=False)
            pooled[layer] = torch.stack((means, stds), dim=-1).flatten(1).cpu().numpy()

        handles.append(module.register_forward_hook(collect))
    chunks: list[np.ndarray] = []
    try:
        for begin in range(0, count, batch_size):
            indices = range(begin, min(begin + batch_size, count))
            windows = [audio[i * HOP_FRAMES:i * HOP_FRAMES + WINDOW_FRAMES] for i in indices]
            inputs = extractor.processor(windows, sampling_rate=SAMPLE_RATE,
                                         return_tensors="pt", padding=True)
            inputs = {name: value.to(extractor.device) for name, value in inputs.items()}
            pooled.clear()
            with torch.inference_mode():
                extractor.model(**inputs, output_hidden_states=False, return_dict=True)
            if set(pooled) != set(range(1, LAYERS + 1)):
                raise RuntimeError(f"Unexpected MERT layers {sorted(pooled)} for {path}")
            chunk = np.stack([pooled[layer] for layer in range(1, LAYERS + 1)])
            if chunk.shape != (LAYERS, len(windows), WIDTH) or not np.isfinite(chunk).all():
                raise ValueError(f"Non-finite MERT features in {path}")
            chunks.append(chunk.astype(np.float16))
    finally:
        for handle in handles:
            handle.remove()

    features = np.concatenate(chunks, axis=1)
    if features.shape != (LAYERS, count, WIDTH) or not np.isfinite(features).all():
        raise ValueError(f"Invalid float16 MERT features in {path}")
    ids = np.arange(count, dtype=np.int32)
    starts = ids.astype(np.float64) * HOP_SECONDS
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, track=np.asarray(path.stem), window_id=ids,
                            start_time=starts, end_time=starts + WINDOW_SECONDS,
                            features=features)
    os.replace(temporary, output)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tracks", type=int, help="Smoke test only")
    parser.add_argument("--max-windows", type=int, help="Smoke test only")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    if args.max_tracks is not None and args.max_tracks < 1:
        parser.error("--max-tracks must be positive")
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("--max-windows must be positive")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(args.threads)
    paths = sorted(args.audio_dir.glob("*.flac"))
    if args.max_tracks is not None:
        paths = paths[:args.max_tracks]
    if not paths:
        raise FileNotFoundError(f"No FLAC files in {args.audio_dir}")
    pending = []
    total = 0
    for index, path in enumerate(paths, 1):
        info = sf.info(path)
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise ValueError(f"Expected 24 kHz mono FLAC: {path}")
        count = expected_windows(info.frames, args.max_windows)
        if count == 0:
            raise ValueError(f"Recording shorter than {WINDOW_SECONDS}s: {path}")
        output = args.output_dir / f"{path.stem}.npz"
        if output.exists():
            validate_part(output, path.stem, count)
        else:
            pending.append((index, path, output))
        total += count
    print(f"{len(paths)} recordings, {total} windows, {len(pending)} pending, device={device}",
          flush=True)
    if pending:
        extractor = MERTFeatureExtractor(device=device)
        for index, path, output in pending:
            count = extract_track(path, output, extractor, args.batch_size, args.max_windows)
            print(f"{index}/{len(paths)} {path.stem}: {count} windows", flush=True)
    print(f"Saved {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
