import os
import numpy as np, pandas as pd, soundfile as sf
from config import FPS_TC

def tc(s):
    h, m, sec, f = map(int, s.split(":"))
    return h * 3600 + m * 60 + sec + f / FPS_TC

def family(name):
    n = name.lower()
    for key, fam in [("guitar", "guitar"), ("flûte", "flute"), ("piano", "piano"),
                     ("batter", "drums"), ("bass", "bass"), ("voix", "vocals"), ("chant", "vocals")]:
        if key in n:
            return fam
    return n