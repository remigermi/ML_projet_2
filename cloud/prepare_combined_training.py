"""Package the combined MERT dataset and training code for Google Colab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED

from cloud.prepare_jsir_colab import ROOT, write_archive


CODE = [
    "training/train_combined_mert_cv.py", "training/train_neural_cv.py",
    "training/train_sklearn_cv.py", "training/train_sklearn_gpu.py",
    "training/temporal.py", "training/_report_hook.py", "data/build_combined_mert.py",
    "data/prepare_jsir_labels.py", "training/requirements-boosting.txt",
]
INDEX = [
    "data/combined_mert/labels.csv", "data/combined_mert/tracks.csv",
    "data/combined_mert/split.json", "data/combined_mert/manifest.json",
    "data/combined_mert/jsir_solo_labels.csv",
    "data/combined_mert/jsir_solo_labels.summary.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / ".tmp/combined_mert_colab")
    parser.add_argument("--project-filename", default="combined_mert_training_project.zip")
    parser.add_argument("--skip-mjf-archive", action="store_true")
    args = parser.parse_args()
    if Path(args.project_filename).name != args.project_filename or not args.project_filename.endswith(".zip"):
        parser.error("--project-filename must be a ZIP filename")
    manifest_path = ROOT / "data/combined_mert/manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run python -m data.build_combined_mert first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["tracks"] != {"jsir": 265, "mjf": 100}:
        raise ValueError("Combined dataset does not contain all 365 available tracks")
    files = [(ROOT / name, name) for name in CODE + INDEX]
    for path, _ in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    write_archive(args.output_dir / args.project_filename, files, ZIP_DEFLATED)
    if not args.skip_mjf_archive:
        parts = sorted((ROOT / "data/mert_layer_parts").glob("*.npz"))
        if len(parts) != 100:
            raise ValueError(f"Expected 100 MJF layer files, found {len(parts)}")
        write_archive(args.output_dir / "combined_mert_mjf_parts.zip",
                      [(path, path.relative_to(ROOT).as_posix()) for path in parts], ZIP_STORED)
    print(f"Upload {args.project_filename} from {args.output_dir} to MyDrive/JSIR_MERT", flush=True)


if __name__ == "__main__":
    main()
