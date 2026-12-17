"""Convert original MP4 files to mono PCM WAV files for MERT extraction.

Run from the repository root with::

    .venv/Scripts/python -m extraction.convert_mp4_audio
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import soundfile as sf


def convert(source: Path, destination: Path, ffmpeg: str) -> None:
    temporary = destination.with_suffix(".wav.tmp")
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-vn",
        "-ac", "1",
        "-ar", "22050",
        "-c:a", "pcm_s16le",
        "-f", "wav",
        "-y", str(temporary),
    ]
    try:
        subprocess.run(command, check=True)
        info = sf.info(temporary)
        if info.frames < 5 * info.samplerate:
            raise ValueError(f"Decoded audio is shorter than five seconds: {source}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp4-dir", type=Path, default=Path("data/video"))
    parser.add_argument("--wav-dir", type=Path, default=Path("data/audio_pcm"))
    args = parser.parse_args()

    files = sorted(args.mp4_dir.glob("*.mp4"))
    if not files:
        raise FileNotFoundError(f"No MP4 files found in {args.mp4_dir}")
    args.wav_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    for index, source in enumerate(files, 1):
        destination = args.wav_dir / f"{source.stem}.wav"
        if destination.exists():
            try:
                sf.info(destination)
                print(f"{index}/{len(files)} already converted: {destination.name}", flush=True)
                continue
            except sf.LibsndfileError:
                pass
        convert(source, destination, ffmpeg)
        print(f"{index}/{len(files)} converted: {destination.name}", flush=True)

    print(f"Converted {len(files)} MP4 files to {args.wav_dir}", flush=True)


if __name__ == "__main__":
    main()
