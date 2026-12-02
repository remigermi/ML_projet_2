
# feature_groups.py

# --------------------------------------------------
# Classical feature groups
# --------------------------------------------------

FEATURE_GROUPS = {

    "basic": [
        "rms_",
        "max_amplitude",
        "centroid_",
        "zcr_"
    ],

    "spectral": [
        "spectral_",
        "bandwidth_",
        "rolloff_"
    ],

    "timbre": [
        "mfcc_"
    ],

    "chroma": [
        "chroma_"
    ],

    "rhythm": [
        "onset_",
        "tempo",
        "beat_interval_"
    ],

    "pitch": [
        "pitch_"
    ],

    "structure": [
        "structure_"
    ],

    "mert": [
        "mert_"
    ]
}


# --------------------------------------------------
# Experiments
# --------------------------------------------------

EXPERIMENTS = {

    "E1_basic": [
        "basic"
    ],

    "E2_spectral": [
        "basic",
        "spectral"
    ],

    "E3_timbre": [
        "basic",
        "spectral",
        "timbre"
    ],

    "E4_chroma": [
        "basic",
        "spectral",
        "timbre",
        "chroma"
    ],

    "E5_rhythm": [
        "basic",
        "spectral",
        "timbre",
        "chroma",
        "rhythm"
    ],

    "E6_all_classical": [
        "basic",
        "spectral",
        "timbre",
        "chroma",
        "rhythm"
    ],

    "E7_mert": [
        "mert"
    ],

    "E8_combined": [
        "basic",
        "spectral",
        "timbre",
        "chroma",
        "rhythm",
        "mert"
    ]
}


# --------------------------------------------------
# Select columns
# --------------------------------------------------

METADATA_COLUMNS = [
    "track",
    "window_id",
    "start_time",
    "end_time"
]


def get_feature_columns(df, groups):

    """
    Return feature columns corresponding to selected groups.
    """

    prefixes = []

    for group in groups:

        if group not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group: {group}")

        prefixes.extend(FEATURE_GROUPS[group])

    selected_columns = []

    for column in df.columns:

        if column in METADATA_COLUMNS:
            continue

        if any(column.startswith(prefix) for prefix in prefixes):
            selected_columns.append(column)

    return selected_columns


def get_experiment_columns(df, experiment_name):

    if experiment_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}")

    groups = EXPERIMENTS[experiment_name]

    return get_feature_columns(df, groups)
