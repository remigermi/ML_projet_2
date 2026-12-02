import os
import numpy as np, pandas as pd, soundfile  as sf
import numpy as np, pandas as pd, json

# from config import FPS_TC

def tc(s):
    h, m, sec, f = map(int, s.split(":"))
    return h * 3600 + m * 60 + sec + f / 25

def family(name):
    n = name.lower()
    for key, fam in [("guitar", "guitar"), ("flûte", "flute"), ("piano", "piano"),
                     ("batter", "drums"), ("bass", "bass"), ("voix", "vocals"), ("chant", "vocals")]:
        if key in n:
            return fam
    return n


df = pd.read_csv("data/MJF_Solo_Indexed_by_ Maguette_Diouf.csv")
df["start_s"] = df.recording_tc_in.map(tc)
df["end_s"] = df.recording_tc_out.map(tc)
df["duration_s"] = df.end_s - df.start_s
df["instrument"] = df.recording_instrument.map(family)
df = df.sort_values(["recording_key", "start_s"]).reset_index(drop=True)
df.to_csv("data/MJF_Solo_cleaned.csv", index=False, encoding="utf-8-sig")



keys = df.recording_key.unique()
np.random.default_rng(0).shuffle(keys)
n = len(keys)
n_va = max(1, round(0.15 * n))
n_te = max(1, round(0.15 * n))
split = {"test": keys[:n_te].tolist(),
         "val": keys[n_te:n_te + n_va].tolist(),
         "train": keys[n_te + n_va:].tolist()}
json.dump(split, open("data/split.json", "w"), indent=2)

