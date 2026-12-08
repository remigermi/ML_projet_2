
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

}
# Ajouter ici les indices des couches extraites
MERT_LAYERS = [0, 1, 2, 3,4,5,6,7,8,9,10,11,12]

for layer in MERT_LAYERS:

    FEATURE_GROUPS[f"mert_L{layer}"] = [
        f"mert_L{layer}_"
    ]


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

    "E5_all_classical": [
        "basic",
        "spectral",
        "timbre",
        "chroma",
        "rhythm"
    ],



    "E6_mert": [
        "mert"
    ],

    "E8_combined": [
        "basic",
        "spectral",
        "timbre",
        "chroma",
        "rhythm",
        "mert"
    ],

    # MERT only: one experiment per layer
    **{
        f"E_MERT_L{layer}": [f"mert_L{layer}"]
        for layer in MERT_LAYERS
    },

    # Classical + one MERT layer
    **{
        f"E_COMBINED_L{layer}": [
            "basic",
            "spectral",
            "timbre",
            "chroma",
            "rhythm",
            f"mert_L{layer}"
        ]
        for layer in MERT_LAYERS
    }
    
}

# Expériences avec plusieurs couches MERT
EXPERIMENTS["E_MERT_MULTI"] = [
    "mert_L4",
    "mert_L8",
    "mert_L12"
]

EXPERIMENTS["E_COMBINED_MULTI"] = [
    "basic",
    "spectral",
    "timbre",
    "chroma",
    "rhythm",
    "mert_L4",
    "mert_L8",
    "mert_L12"
]




# --------------------------------------------------
# Select columns
# --------------------------------------------------

METADATA_COLUMNS = [
    "track",
    "window_id",
    "start_time",
    "end_time",
    "label"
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
