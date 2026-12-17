"""Extract all 12 MERT transformer layers in one pass per audio window.

Each track is saved atomically as a compressed, resumable NPZ shard. The
features array has shape (12, windows, 1536) and uses float16 on disk.
Run from the repository root, preferably with a CUDA device::

    python -m extraction.extract_mert_layers --audio-dir data/audio_pcm
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from extraction.extract_mert import HOP_SECONDS, SAMPLE_RATE, WINDOW_SECONDS, track_id
from extraction.feature_mert import MERTFeatureExtractor


ROOT = Path(__file__).resolve().parents[1]
LAYERS = 12


def extract_track(path: Path, extractor: MERTFeatureExtractor, output: Path,
                  batch_size: int, max_windows: int | None = None) -> int:
    audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    window_size = round(WINDOW_SECONDS * sr)
    hop_size = round(HOP_SECONDS * sr)
    starts = range(0, len(audio) - window_size + 1, hop_size)
    count = len(starts) if max_windows is None else min(len(starts), max_windows)
    if not count:
        raise ValueError(f"No complete window in {path}")
    if len(extractor.model.encoder.layers) != LAYERS:
        raise ValueError("Expected exactly 12 MERT transformer layers")

    pooled: dict[int, np.ndarray] = {}
    handles = []
    for layer, module in enumerate(extractor.model.encoder.layers, 1):
        def hook(_module, _inputs, result, layer=layer):
            representation = result[0] if isinstance(result, tuple) else result
            representation = representation.detach().float()
            means = representation.mean(dim=1)
            stds = representation.std(dim=1, unbiased=False)
            pooled[layer] = torch.stack((means, stds), dim=-1).flatten(1).cpu().numpy()
        handles.append(module.register_forward_hook(hook))

    chunks = []
    try:
        for batch_start in range(0, count, batch_size):
            indices = range(batch_start, min(batch_start + batch_size, count))
            windows = [audio[starts[index]:starts[index] + window_size] for index in indices]
            inputs = extractor.processor(windows, sampling_rate=sr,
                                         return_tensors="pt", padding=True)
            inputs = {key: value.to(extractor.device) for key, value in inputs.items()}
            pooled.clear()
            with torch.inference_mode():
                extractor.model(**inputs, output_hidden_states=False, return_dict=True)
            if set(pooled) != set(range(1, LAYERS + 1)):
                raise RuntimeError(f"MERT returned layers {sorted(pooled)}")
            chunk = np.stack([pooled[layer] for layer in range(1, LAYERS + 1)])
            if chunk.shape[2] != 1536 or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid MERT features in {path}")
            chunks.append(chunk.astype(np.float16))
    finally:
        for handle in handles:
            handle.remove()

    features = np.concatenate(chunks, axis=1)
    if features.shape != (LAYERS, count, 1536):
        raise ValueError(f"Unexpected shape {features.shape} for {path}")
    if not np.isfinite(features).all():
        raise ValueError(f"Values overflowed float16 storage for {path}")
    window_id = np.arange(count, dtype=np.int32)
    start_time = window_id.astype(np.float64) * HOP_SECONDS
    end_time = start_time + WINDOW_SECONDS
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, track=np.asarray(track_id(path)), window_id=window_id,
                            start_time=start_time, end_time=end_time, features=features)
    os.replace(temporary, output)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "data/audio_pcm")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/mert_layer_parts")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tracks", type=int, default=None, help="Smoke test only")
    parser.add_argument("--max-windows", type=int, default=None, help="Smoke test only")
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
    files = sorted(args.audio_dir.glob("*.wav"))
    if args.max_tracks is not None:
        files = files[:args.max_tracks]
    if not files:
        raise FileNotFoundError(f"No WAV files in {args.audio_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    total = 0
    for index, path in enumerate(files, 1):
        output = args.output_dir / f"{index:03d}.npz"
        count = max(0, (sf.info(path).frames - round(WINDOW_SECONDS * sf.info(path).samplerate))
                    // round(HOP_SECONDS * sf.info(path).samplerate) + 1)
        if args.max_windows is not None:
            count = min(count, args.max_windows)
        total += count
        if output.exists():
            with np.load(output, allow_pickle=False) as part:
                if str(part["track"]) != track_id(path) or part["features"].shape != (LAYERS, count, 1536):
                    raise ValueError(f"Existing shard does not match {path}: {output}")
            continue
        pending.append((index, path, output))
    print(f"{len(files)} tracks, {total} windows; {len(pending)} tracks remaining; device={device}", flush=True)
    if pending:
        extractor = MERTFeatureExtractor(device=device)
        for index, path, output in pending:
            count = extract_track(path, extractor, output, args.batch_size, args.max_windows)
            print(f"{index}/{len(files)} {path.name}: {count} windows", flush=True)
    print(f"Saved {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
