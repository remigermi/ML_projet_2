"""Package code and labels for all-layer MERT extraction on Colab.

The existing 1.94 GB ``colab_mert_audio.zip`` is reused. Upload both that
archive and the new ``colab_mert_layers_project.zip`` to Google Drive.
"""

from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from cloud.prepare_colab import AUDIO_ZIP, OUTPUT_DIR, ROOT, create_archive


PROJECT_ZIP = OUTPUT_DIR / "colab_mert_layers_project.zip"


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    audio = sorted((ROOT / "data/audio_pcm").glob("*.wav"))
    if len(audio) != 100:
        raise RuntimeError(f"Expected 100 decoded WAV files, found {len(audio)}")
    expected = {path.relative_to(ROOT).as_posix() for path in audio}
    if AUDIO_ZIP.exists():
        with ZipFile(AUDIO_ZIP) as archive:
            if set(archive.namelist()) != expected:
                raise ValueError("Existing audio ZIP does not match current WAV files")
        print(f"Reusing {AUDIO_ZIP}")
    else:
        create_archive(AUDIO_ZIP, audio, ZIP_STORED)
    relative = [
        "feature/feature_mert.py", "feature/extract_mert.py",
        "feature/extract_mert_layers.py", "training/compare_mert_layers.py",
        "training/train_neural_cv.py", "training/train_sklearn_cv.py",
        "training/train_sklearn_gpu.py", "training/temporal.py",
        "training/_report_hook.py",
        "data/solo_labels.csv", "data/split.json",
    ]
    files = [ROOT / name for name in relative]
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
    create_archive(PROJECT_ZIP, files, ZIP_DEFLATED)


if __name__ == "__main__":
    main()
