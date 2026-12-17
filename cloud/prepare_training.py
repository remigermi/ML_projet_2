"""Create a single upload archive for the Colab scikit-learn GPU notebook.

Run from the repository root with::

    .venv/Scripts/python -m cloud.prepare_training
"""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".tmp/sklearn_gpu_training.zip"
FILES = (
    ROOT / "data/all_features.csv",
    ROOT / "data/split.json",
    ROOT / "training/train_sklearn_gpu.py",
    ROOT / "training/temporal.py",
    ROOT / "training/_report_hook.py",
)


def main() -> None:
    missing = [str(path) for path in FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing training inputs: {missing}")
    OUTPUT.parent.mkdir(exist_ok=True)
    temporary = OUTPUT.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for path in FILES:
            archive.write(path, path.relative_to(ROOT).as_posix())
    temporary.replace(OUTPUT)
    print(f"Ready to upload: {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
