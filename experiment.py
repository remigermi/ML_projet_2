
# experiments.py

import pandas as pd

from feature_groups import (
    EXPERIMENTS,
    get_experiment_columns
)


# Load extracted features
df = pd.read_csv("data/all_features.csv")


# Display available experiments
print("Available experiments:")

for experiment_name in EXPERIMENTS:
    print(experiment_name)


# Select an experiment
experiment_name = "E3_timbre"

columns = get_experiment_columns(
    df,
    experiment_name
)

# Features
X = df[columns]

# Metadata
metadata = df[
    ["track", "window_id", "start_time", "end_time"]
]

print("\nExperiment:", experiment_name)
print("Number of features:", len(columns))
print("Dataset shape:", X.shape)

print(X.head())
