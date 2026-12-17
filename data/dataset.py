import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit


def create_window_labels(features_df, solos_df):

    df = features_df.copy()

    df["label"] = 0

    for track, group in solos_df.groupby("track"):

        mask = df["track"] == track

        if not mask.any():
            continue

        centers = (
            df.loc[mask, "start_time"].to_numpy()
            + df.loc[mask, "end_time"].to_numpy()
        ) / 2

        is_solo = np.zeros(len(centers), dtype=bool)

        for _, solo in group.iterrows():

            is_solo |= (
                (centers >= solo["start_time"])
                & (centers < solo["end_time"])
            )

        df.loc[mask, "label"] = is_solo.astype(int)

    return df


def create_data_split(
    df,
    output_path="data/splits/mjf_tracks.json",
    test_size=0.15,
    val_size=0.15,
    random_state=42
):
    """
    Split recordings into training, validation, and test sets.

    All windows of a track stay in the same set.
    """

    groups = df["track"].to_numpy()

    # First split: training (70%) and temporary holdout (30%).
    splitter_1 = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size + val_size,
        random_state=random_state
    )

    train_idx, temp_idx = next(
        splitter_1.split(df, groups=groups)
    )

    temp_df = df.iloc[temp_idx]

    # Second split: validation (15%) and test (15%).
    relative_test_size = test_size / (test_size + val_size)

    splitter_2 = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_test_size,
        random_state=random_state
    )

    val_relative_idx, test_relative_idx = next(
        splitter_2.split(
            temp_df,
            groups=temp_df["track"].to_numpy()
        )
    )

    val_idx = temp_idx[val_relative_idx]
    test_idx = temp_idx[test_relative_idx]

    split = {
        "train": df.iloc[train_idx]["track"].unique().tolist(),
        "val": df.iloc[val_idx]["track"].unique().tolist(),
        "test": df.iloc[test_idx]["track"].unique().tolist()
    }

    # Check that no track appears in more than one set.
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["val"]) & set(split["test"]))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)

    return split

def load_or_create_split(
    df,
    split_path="data/splits/mjf_tracks.json",
    random_state=0
):

    split_path = Path(split_path)

    if split_path.exists():

        with open(split_path, "r", encoding="utf-8") as f:
            split = json.load(f)

        print("Loaded existing split.")

    else:

        split = create_data_split(
            df,
            output_path=split_path,
            random_state=random_state
        )

        print("Created new split.")

    return split


def prepare_datasets(
    df,
    split,
    feature_columns,
    label_column="label"
):
    """
    Build X and y for each partition.
    """

    datasets = {}

    for name in ["train", "val", "test"]:

        subset = df[
            df["track"].isin(split[name])
        ].copy()

        subset = subset.sort_values(
            ["track", "start_time"]
        ).reset_index(drop=True)

        datasets[f"X_{name}"] = subset[feature_columns].to_numpy(
            dtype=float
        )

        datasets[f"y_{name}"] = subset[label_column].to_numpy(
            dtype=int
        )

        # Metadata needed for temporal post-processing.
        datasets[f"meta_{name}"] = subset[
            ["track", "start_time", "end_time"]
        ].copy()

    return datasets




def create_sequences(
    df,
    split,
    feature_columns,
    sequence_length=20,
    stride=1
):
    """
    Build sequences independently for each track.

    Return X and y arrays with shapes:
    X : (n_sequences, sequence_length, n_features)
    y : (n_sequences, sequence_length)
    """

    result = {}

    for split_name in ["train", "val", "test"]:

        X_sequences = []
        y_sequences = []
        metadata_sequences = []

        subset = df[
            df["track"].isin(split[split_name])
        ].copy()

        for track, group in subset.groupby("track"):

            group = group.sort_values("start_time").reset_index(drop=True)

            X = group[feature_columns].to_numpy(dtype=float)
            y = group["label"].to_numpy(dtype=int)

            metadata = group[
                ["track", "start_time", "end_time"]
            ]

            # Create sequence windows.
            for start in range(
                0,
                len(group) - sequence_length + 1,
                stride
            ):

                end = start + sequence_length

                X_sequences.append(X[start:end])
                y_sequences.append(y[start:end])

                metadata_sequences.append(
                    metadata.iloc[start:end].copy()
                )

        result[f"X_{split_name}"] = np.asarray(X_sequences)
        result[f"y_{split_name}"] = np.asarray(y_sequences)

        if metadata_sequences:
            result[f"meta_{split_name}"] = metadata_sequences
        else:
            result[f"meta_{split_name}"] = []

    return result
