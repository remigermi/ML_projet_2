"""Convert local JSIR WAVs to 24 kHz mono FLAC and package Colab archives.

Run at the repository root::

    python -m cloud.prepare_jsir_colab

The output in .tmp/jsir_mert contains a small project ZIP and numbered audio
ZIPs. Conversion and archive creation resume on later runs. The original JSIR
repository and its audio files are never changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
JSIR = ROOT / "JSIR"
OUTPUT = ROOT / ".tmp/jsir_mert"


def find_ffmpeg(jsir: Path, explicit: Path | None) -> str:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return str(explicit.resolve())
    bundled = jsir / "ffmpeg.exe"
    if bundled.is_file():
        return str(bundled.resolve())
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    raise FileNotFoundError("FFmpeg is required; pass --ffmpeg or use JSIR/ffmpeg.exe")


def valid_flac(path: Path, source: Path) -> bool:
    if not path.is_file() or path.stat().st_mtime < source.stat().st_mtime:
        return False
    try:
        info = sf.info(path)
        return (info.samplerate == 24_000 and info.channels == 1 and
                abs(info.duration - sf.info(source).duration) < 0.1)
    except (RuntimeError, OSError):
        return False


def convert(ffmpeg: str, source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".flac.tmp")
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1",
               "-ar", "24000", "-sample_fmt", "s16", "-c:a", "flac",
               "-compression_level", "5", "-f", "flac", str(temporary)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"FFmpeg failed for {source}: {result.stderr[-2000:]}")
    if not valid_flac(temporary, source):
        raise ValueError(f"Converted FLAC failed validation: {temporary}")
    os.replace(temporary, destination)


def archive_is_current(path: Path, sources: list[Path], members: list[str]) -> bool:
    if not path.is_file() or path.stat().st_mtime < max(source.stat().st_mtime for source in sources):
        return False
    try:
        with ZipFile(path) as archive:
            return archive.namelist() == members and archive.testzip() is None
    except (OSError, ValueError):
        return False


def write_archive(path: Path, files: list[tuple[Path, str]], compression: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sources = [source for source, _ in files]
    members = [name for _, name in files]
    if archive_is_current(path, sources, members):
        print(f"Reusing {path.name}", flush=True)
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with ZipFile(temporary, "w", compression=compression, allowZip64=True) as archive:
        for source, name in files:
            archive.write(source, arcname=name)
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupted ZIP: {temporary}")
    os.replace(temporary, path)
    print(f"Created {path.name}: {path.stat().st_size / 1e9:.2f} GB", flush=True)


def chunks(paths: list[Path], max_bytes: int) -> list[list[Path]]:
    groups: list[list[Path]] = []
    current: list[Path] = []
    total = 0
    for path in paths:
        size = path.stat().st_size
        if current and total + size > max_bytes:
            groups.append(current)
            current = []
            total = 0
        current.append(path)
        total += size
    if current:
        groups.append(current)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsir-dir", type=Path, default=JSIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--max-archive-mb", type=int, default=650)
    parser.add_argument("--max-tracks", type=int, help="Package only a few recordings for a smoke test")
    args = parser.parse_args()
    if args.max_archive_mb < 50 or (args.max_tracks is not None and args.max_tracks < 1):
        parser.error("Require --max-archive-mb >= 50 and --max-tracks >= 1")
    metadata_path = args.jsir_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    ids = [entry["yt_id"] for entry in metadata]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate YouTube IDs in metadata")
    known = set(ids)
    wavs = {path.stem: path for path in (args.jsir_dir / "audio").glob("*.wav")}
    extra = sorted(set(wavs) - known)
    if extra:
        raise ValueError(f"WAVs without JSIR metadata: {extra}")
    missing = sorted(known - set(wavs))
    available = sorted(set(wavs) & known)
    if args.max_tracks is not None:
        available = available[:args.max_tracks]
    if not available:
        raise FileNotFoundError(f"No JSIR WAV files in {args.jsir_dir / 'audio'}")
    ffmpeg = find_ffmpeg(args.jsir_dir, args.ffmpeg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    flac_dir = args.output_dir / "flac"
    flac_dir.mkdir(exist_ok=True)
    by_id = {entry["yt_id"]: entry for entry in metadata}
    no_structure: list[str] = []
    for index, track_id in enumerate(available, 1):
        entry = by_id[track_id]
        source = wavs[track_id]
        if source.name != Path(entry["files"]["audio"]).name:
            raise ValueError(f"Audio filename differs from metadata: {track_id}")
        info = sf.info(source)
        if abs(info.duration - float(entry["audio_length"])) > 1.0:
            raise ValueError(f"Audio duration differs from JSIR metadata: {source}")
        structure = args.jsir_dir / entry["files"]["structure"]
        if not structure.is_file():
            raise FileNotFoundError(structure)
        with structure.open(encoding="utf-8", newline="") as file:
            if not any(csv.DictReader(file)):
                no_structure.append(track_id)
        destination = flac_dir / f"{track_id}.flac"
        if not valid_flac(destination, source):
            convert(ffmpeg, source, destination)
        if index % 10 == 0 or index == len(available):
            print(f"Prepared {index}/{len(available)} audio files", flush=True)
    paths = [flac_dir / f"{track_id}.flac" for track_id in available]
    expected_windows = {
        path.stem: max(0, (sf.info(path).frames - 120_000) // 60_000 + 1)
        for path in paths
    }
    if any(count == 0 for count in expected_windows.values()):
        raise ValueError("A JSIR recording is shorter than the five-second MERT window")
    groups = chunks(paths, args.max_archive_mb * 1024 * 1024)
    archives = []
    for number, group in enumerate(groups, 1):
        name = f"jsir_audio_{number:03d}.zip"
        path = args.output_dir / name
        write_archive(path, [(source, f"audio/{source.name}") for source in group], ZIP_STORED)
        archives.append({"name": name, "ids": [source.stem for source in group],
                         "bytes": path.stat().st_size})
    manifest = {"dataset": "JSIR", "model": "m-a-p/MERT-v1-95M", "layers": list(range(1, 13)),
                "sample_rate": 24_000, "window_seconds": 5.0, "hop_seconds": 2.5,
                "available_audio": len(available), "metadata_recordings": len(metadata),
                "missing_audio_ids": missing, "empty_structure_ids": no_structure,
                "expected_windows": expected_windows,
                "archives": archives}
    manifest_path = args.output_dir / "jsir_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    project_files = [
        args.output_dir / "jsir_manifest.json",
        ROOT / "feature/feature_mert.py",
        ROOT / "feature/extract_jsir_mert.py",
        ROOT / "data/prepare_jsir_labels.py",
        metadata_path,
        *(sorted((args.jsir_dir / "structure").glob("*.csv"))),
    ]
    for source in project_files:
        if not source.is_file():
            raise FileNotFoundError(source)
    names = ["jsir_manifest.json", "feature/feature_mert.py",
             "feature/extract_jsir_mert.py", "data/prepare_jsir_labels.py",
             "JSIR/metadata.json", *[f"JSIR/structure/{path.name}" for path in project_files[5:]]]
    project_zip = args.output_dir / "jsir_mert_project.zip"
    write_archive(project_zip, list(zip(project_files, names)), ZIP_DEFLATED)
    audio_gb = sum(path.stat().st_size for path in paths) / 1e9
    print(f"Prepared {len(available)} recordings, {audio_gb:.2f} GB of FLAC, "
          f"{len(archives)} audio ZIPs, {len(missing)} missing WAVs, "
          f"{len(no_structure)} empty structure files", flush=True)
    print(f"Upload {project_zip} and jsir_audio_*.zip from {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
