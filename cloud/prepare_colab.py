"""Package local MERT inputs for the free Google Colab notebook.

Run from the repository root with::

    .venv/Scripts/python -m cloud.prepare_colab

The audio ZIP is stable. Re-run this script to refresh the CSV snapshot before
uploading the project ZIP to Google Drive.
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / ".tmp"
AUDIO_ZIP = OUTPUT_DIR / "colab_mert_audio.zip"
PROJECT_ZIP = OUTPUT_DIR / "colab_mert_project.zip"


def create_archive(path: Path, files: list[Path], compression: int) -> None:
    temporary = path.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=compression, allowZip64=True) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT).as_posix())
    temporary.replace(path)
    print(f"{path} ({len(files)} files, {path.stat().st_size / 1e9:.2f} GB)")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    audio = sorted((ROOT / "data/audio_pcm").glob("*.wav"))
    if len(audio) != 100:
        raise RuntimeError(f"Expected 100 decoded WAV files, found {len(audio)}")

    if not AUDIO_ZIP.exists():
        create_archive(AUDIO_ZIP, audio, ZIP_STORED)
    else:
        print(f"Reusing {AUDIO_ZIP} ({AUDIO_ZIP.stat().st_size / 1e9:.2f} GB)")

    code = [ROOT / "feature/feature_mert.py", ROOT / "feature/extract_mert.py"]
    parts = sorted((ROOT / "data/mert_parts").glob("*.csv"))
    create_archive(PROJECT_ZIP, code + parts, ZIP_DEFLATED)
    print(f"Included {len(parts)}/100 finished tracks in the project snapshot")


if __name__ == "__main__":
    main()
