"""Join JSIR structure events to extracted 5-second MERT windows.

The label follows the window center, as in the project's MJF labels. JSIR
`solo:*` sections receive label 1; intro/head/interlude/outro receive 0.
Trading sections, time before the first event, and recordings with empty
structure files remain unlabeled. Do not train on rows with an empty label.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


NEGATIVE_SECTIONS = {"intro", "head", "interlude", "outro"}
FIELDS = ["track", "window_id", "start_time", "end_time", "label", "instrument",
          "section", "standard", "artist", "label_status"]


def read_events(path: Path, duration: float) -> tuple[np.ndarray, list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["time", "name"]:
            raise ValueError(f"Unexpected JSIR structure columns: {path}")
        rows = list(reader)
    times = np.asarray([float(row["time"]) for row in rows], dtype=np.float64)
    names = [row["name"].strip() for row in rows]
    if not np.isfinite(times).all() or (times < 0).any() or (times > duration + 1).any():
        raise ValueError(f"Invalid JSIR structure times: {path}")
    if len(times) > 1 and (np.diff(times) <= 0).any():
        raise ValueError(f"JSIR structure events are not strictly ordered: {path}")
    for name in names:
        section = name.split(":", 1)[0]
        if section not in NEGATIVE_SECTIONS | {"solo", "trade"}:
            raise ValueError(f"Unknown JSIR section {name!r} in {path}")
    return times, names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--structure-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    by_id = {entry["yt_id"]: entry for entry in metadata}
    if len(by_id) != len(metadata):
        raise ValueError("Duplicate YouTube IDs in JSIR metadata")
    paths = sorted(args.parts_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No MERT shards in {args.parts_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    status_counts: dict[str, int] = {}
    positive = 0
    rows_written = 0
    no_structure: list[str] = []
    no_solo_event: list[str] = []
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for path in paths:
            track_id = path.stem
            if track_id not in by_id:
                raise ValueError(f"Unknown JSIR audio ID: {track_id}")
            entry = by_id[track_id]
            with np.load(path, allow_pickle=False) as part:
                if str(part["track"]) != track_id:
                    raise ValueError(f"Track ID mismatch in {path}")
                ids = part["window_id"]
                starts = part["start_time"]
                ends = part["end_time"]
                if part["features"].shape != (12, len(ids), 1536):
                    raise ValueError(f"Unexpected MERT feature shape in {path}")
                if not (len(ids) == len(starts) == len(ends)):
                    raise ValueError(f"Window metadata mismatch in {path}")
                if not np.array_equal(ids, np.arange(len(ids))):
                    raise ValueError(f"Nonsequential windows in {path}")
                centers = (starts + ends) / 2
            structure_path = args.structure_dir / f"{track_id}.csv"
            if not structure_path.is_file():
                raise FileNotFoundError(structure_path)
            times, names = read_events(structure_path, float(entry["audio_length"]))
            if not len(times):
                no_structure.append(track_id)
            elif not any(name.startswith("solo") for name in names):
                no_solo_event.append(track_id)
            sections = np.searchsorted(times, centers, side="right") - 1
            for index, start, end, section_index in zip(ids, starts, ends, sections):
                if section_index < 0:
                    name = ""
                    status = "no_structure" if not len(times) else "before_first_event"
                    label = ""
                    instrument = ""
                else:
                    name = names[section_index]
                    section = name.split(":", 1)[0]
                    if section == "solo":
                        label = 1
                        instrument = name.split(":", 1)[1] if ":" in name else ""
                        status = "labeled"
                        positive += 1
                    elif section in NEGATIVE_SECTIONS:
                        label = 0
                        instrument = ""
                        status = "labeled"
                    else:
                        label = ""
                        instrument = ""
                        status = "trade_ambiguous"
                writer.writerow({"track": track_id, "window_id": int(index),
                                 "start_time": float(start), "end_time": float(end),
                                 "label": label, "instrument": instrument,
                                 "section": name, "standard": entry["standard"],
                                 "artist": entry["artist"], "label_status": status})
                status_counts[status] = status_counts.get(status, 0) + 1
                rows_written += 1
    os.replace(temporary, args.output)
    summary = {"tracks_with_features": len(paths), "windows": rows_written,
               "solo_windows": positive, "status_counts": status_counts,
               "tracks_without_structure": no_structure,
               "tracks_without_solo_event": no_solo_event}
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {args.output} and {summary_path}")
    print(json.dumps({key: value for key, value in summary.items() if not isinstance(value, list)},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
