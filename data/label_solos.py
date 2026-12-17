"""Join classical and MERT windows and label solos from MJF_Solo_cleaned.csv.

Run from the repository root with::

    .venv/Scripts/python -m data.label_solos

A window is a solo when its center lies in an annotated interval [start, end).
This is the same convention used by data.dataset.create_window_labels.
"""

from pathlib import Path

import pandas as pd

from data.dataset import create_window_labels


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ANNOTATIONS = DATA / "annotations"
FEATURES = DATA / "features"
LABELS = DATA / "labels"
KEYS = ["track", "window_id", "start_time", "end_time"]


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main() -> None:
    classical = pd.read_csv(FEATURES / "classical_features.csv")
    mert = pd.read_csv(FEATURES / "mert_features.csv")
    solos = pd.read_csv(ANNOTATIONS / "MJF_Solo_cleaned.csv")
    no_solo = pd.read_csv(ANNOTATIONS / "no_solo_tracks.csv")

    for name, frame in (("classical", classical), ("MERT", mert)):
        if not set(KEYS).issubset(frame.columns):
            raise ValueError(f"{name} is missing a window identifier column")
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{name} has duplicate window identifiers")

    if solos[["track", "start_time", "end_time"]].isna().any().any():
        raise ValueError("Solo annotations have missing track or time values")
    if (solos["end_time"] <= solos["start_time"]).any():
        raise ValueError("Solo annotations have invalid intervals")
    if "track" not in no_solo.columns or no_solo["track"].isna().any():
        raise ValueError("no_solo_tracks.csv must contain nonempty track names")
    if no_solo["track"].duplicated().any():
        raise ValueError("Duplicate tracks in no_solo_tracks.csv")
    if len(classical) != len(mert):
        raise ValueError("Classical and MERT feature files have different row counts")

    feature_tracks = set(classical["track"])
    solo_tracks = set(solos["track"])
    negative_tracks = set(no_solo["track"])
    overlap = solo_tracks & negative_tracks
    if overlap:
        raise ValueError(f"Tracks marked both solo and no-solo: {sorted(overlap)}")
    unknown = feature_tracks - solo_tracks - negative_tracks
    extra = (solo_tracks | negative_tracks) - feature_tracks
    if unknown or extra:
        raise ValueError(f"Tracks without verified annotations: {sorted(unknown)}; "
                         f"annotations without features: {sorted(extra)}")

    extra_columns = (set(classical.columns) & set(mert.columns)) - set(KEYS)
    if extra_columns:
        raise ValueError(f"Feature column names overlap: {sorted(extra_columns)}")

    labels = create_window_labels(classical[KEYS], solos)
    positive_tracks = set(labels.loc[labels["label"] == 1, "track"])
    missing_positive_windows = solo_tracks - positive_tracks
    if missing_positive_windows:
        raise ValueError("Annotated solo tracks have no positive windows: "
                         f"{sorted(missing_positive_windows)}")
    combined = classical.merge(mert, on=KEYS, how="inner", validate="one_to_one", sort=False)
    if len(combined) != len(classical):
        raise ValueError("Classical and MERT window identifiers do not match")
    combined = combined.merge(labels, on=KEYS, how="left", validate="one_to_one", sort=False)
    if combined["label"].isna().any():
        raise ValueError("Some windows have no solo label")

    write_csv_atomic(labels, LABELS / "solo_labels.csv")
    write_csv_atomic(combined, FEATURES / "all_features.csv")

    positives = int(labels["label"].sum())
    print(f"Labeled {len(labels)} windows: {positives} solo, {len(labels) - positives} non-solo")
    print(f"Verified no-solo tracks ({len(negative_tracks)}): {sorted(negative_tracks)}")
    print(f"Saved {LABELS / 'solo_labels.csv'} and {FEATURES / 'all_features.csv'}")


if __name__ == "__main__":
    main()
