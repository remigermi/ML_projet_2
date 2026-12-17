"""Index all MJF and JSIR MERT shards with labels and source-aware splits.

The feature arrays stay in their existing NPZ files. This command creates a
small, reproducible dataset index in data/combined_mert/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
KEYS = ["track", "window_id", "start_time", "end_time"]


def split_jsir(frame: pd.DataFrame, seed: int) -> dict[str, list[str]]:
    tracks = frame[["track", "group_id"]].drop_duplicates().reset_index(drop=True)
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    development, test = next(first.split(tracks, groups=tracks.group_id))
    remaining = tracks.iloc[development].reset_index(drop=True)
    second = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed + 1)
    train, val = next(second.split(remaining, groups=remaining.group_id))
    result = {"train": sorted(remaining.iloc[train].track.tolist()),
              "val": sorted(remaining.iloc[val].track.tolist()),
              "test": sorted(tracks.iloc[test].track.tolist())}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        left_groups = set(frame.loc[frame.track.isin(result[left]), "group_id"])
        right_groups = set(frame.loc[frame.track.isin(result[right]), "group_id"])
        if left_groups & right_groups:
            raise ValueError("JSIR standards cross dataset splits")
    return result


def validate_and_index(directory: Path, labels: pd.DataFrame, source: str,
                       root: Path) -> tuple[list[dict], list[pd.DataFrame]]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No MERT shards in {directory}")
    indexed = labels.set_index("track", drop=False)
    tracks, frames = [], []
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as part:
            name = str(part["track"])
            if name in seen or name not in indexed.index:
                raise ValueError(f"Duplicate or unlabelled source track in {path}: {name}")
            seen.add(name)
            features = part["features"]
            ids = part["window_id"]
            starts = part["start_time"]
            ends = part["end_time"]
            if features.shape != (12, len(ids), 1536) or features.dtype != np.float16:
                raise ValueError(f"Expected 12 x windows x 1536 float16 features in {path}")
            if not np.isfinite(features).all() or not np.array_equal(ids, np.arange(len(ids))):
                raise ValueError(f"Invalid MERT features or window IDs in {path}")
            if not np.allclose(starts, ids * 2.5) or not np.allclose(ends, starts + 5.0):
                raise ValueError(f"Invalid MERT window times in {path}")
        group = indexed.loc[[name]].copy()
        if len(group) != len(ids) or not np.array_equal(group.window_id.to_numpy(), ids):
            raise ValueError(f"Labels do not match all windows in {path}")
        if not np.allclose(group.start_time.to_numpy(), starts) or not np.allclose(group.end_time.to_numpy(), ends):
            raise ValueError(f"Label times differ from MERT windows in {path}")
        group["source_track"] = name
        group["track"] = f"{source}::{name}"
        group["source"] = source
        if source == "jsir":
            standard = str(group.standard.iloc[0]).strip().casefold()
            group["group_id"] = f"jsir::{standard}"
        else:
            group["group_id"] = group.track.iloc[0]
        labeled = group.label.notna()
        tracks.append({"track": group.track.iloc[0], "source": source,
                       "source_track": name, "group_id": group.group_id.iloc[0],
                       "path": path.relative_to(root).as_posix(),
                       "windows": len(group), "labeled_windows": int(labeled.sum()),
                       "solo_windows": int(group.label.fillna(0).sum())})
        frames.append(group)
    if seen != set(indexed.index):
        raise ValueError(f"Label tracks without features in {directory}: {sorted(set(indexed.index) - seen)[:5]}")
    return tracks, frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/combined_mert")
    parser.add_argument("--mjf-parts", type=Path, default=ROOT / "data/mert_layer_parts")
    parser.add_argument("--jsir-parts", type=Path, default=ROOT / "data/JSIR/parts_all_layers")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsir_labels_path = args.output_dir / "jsir_solo_labels.csv"
    subprocess.run([sys.executable, "-m", "data.prepare_jsir_labels",
                    "--parts-dir", str(args.jsir_parts),
                    "--metadata", str(ROOT / "data/JSIR/metadata.json"),
                    "--structure-dir", str(ROOT / "data/JSIR/structure"),
                    "--output", str(jsir_labels_path)], cwd=ROOT, check=True)
    mjf = pd.read_csv(ROOT / "data/labels/solo_labels.csv")
    jsir = pd.read_csv(jsir_labels_path)
    if mjf.duplicated(KEYS).any() or jsir.duplicated(KEYS).any():
        raise ValueError("Duplicate label keys")
    if mjf.label.isna().any() or set(mjf.label.unique()) != {0, 1}:
        raise ValueError("Original MJF labels must be complete and binary")
    mjf["label_status"] = "labeled"
    for field in ("instrument", "section", "standard", "artist"):
        mjf[field] = ""
    tracks_mjf, frames_mjf = validate_and_index(args.mjf_parts, mjf, "mjf", ROOT)
    tracks_jsir, frames_jsir = validate_and_index(args.jsir_parts, jsir, "jsir", ROOT)
    tracks = pd.DataFrame(tracks_mjf + tracks_jsir)
    all_windows = pd.concat(frames_mjf + frames_jsir, ignore_index=True)
    if all_windows.duplicated(KEYS).any():
        raise ValueError("Duplicate combined window keys")
    labeled = all_windows.loc[all_windows.label.notna()].copy()
    labeled["label"] = labeled.label.astype(np.int8)
    labeled["window_id"] = labeled.window_id.astype(np.int32)
    original_split = json.loads((ROOT / "data/splits/mjf_tracks.json").read_text(encoding="utf-8"))
    original_tracks = {entry["source_track"] for entry in tracks_mjf}
    if set().union(*(set(original_split[name]) for name in ("train", "val", "test"))) != original_tracks:
        raise ValueError("Original split does not cover exactly the 100 MJF tracks")
    split = {name: sorted(f"mjf::{track}" for track in original_split[name])
             for name in ("train", "val", "test")}
    jsir_split = split_jsir(labeled.loc[labeled.source == "jsir"], args.seed)
    for name in split:
        split[name] = sorted(split[name] + jsir_split[name])
    if set(labeled.track) != set().union(*(set(split[name]) for name in split)):
        raise ValueError("Combined split does not cover labeled tracks")
    for name in split:
        subset = labeled.loc[labeled.track.isin(split[name])]
        if set(subset.label) != {0, 1}:
            raise ValueError(f"Split {name} is missing a class")
    columns = KEYS + ["source", "source_track", "group_id", "label",
                      "label_status", "instrument", "section", "standard", "artist"]
    labeled[columns].to_csv(args.output_dir / "labels.csv", index=False)
    tracks.to_csv(args.output_dir / "tracks.csv", index=False)
    (args.output_dir / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"layers": list(range(1, 13)), "feature_width": 1536,
               "feature_dtype": "float16", "window_seconds": 5.0, "hop_seconds": 2.5,
               "seed": args.seed, "tracks": tracks.groupby("source").size().to_dict(),
               "windows": tracks.groupby("source").windows.sum().astype(int).to_dict(),
               "labeled_windows": labeled.groupby("source").size().to_dict(),
               "solo_windows": labeled.groupby("source").label.sum().astype(int).to_dict(),
               "unlabeled_jsir_tracks": tracks.loc[(tracks.source == "jsir") &
                                                   (tracks.labeled_windows == 0), "track"].tolist(),
               "split_tracks": {name: len(value) for name, value in split.items()}}
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
