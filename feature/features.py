
import numpy as np
import librosa
import pandas as pd


import numpy as np
import librosa


def extract_window_features(
    y,
    sr,
    n_fft=2048,
    hop_length=512,
    n_mfcc=12
):
    """
    Extract classical audio features from one mono audio window.

    Returns
    -------
    dict
        One value per feature (or mean/std summaries).
    """

    y = np.asarray(y, dtype=np.float32)

    if y.ndim != 1:
        raise ValueError("The input audio must be mono (1D).")

    features = {}

    # --------------------------------------------------
    # 1. Time-domain features
    # --------------------------------------------------

    # RMS Energy
    rms = librosa.feature.rms(
        y=y,
        frame_length=n_fft,
        hop_length=hop_length
    )[0]

    features["rms_mean"] = np.mean(rms)
    features["rms_std"] = np.std(rms)

    # Maximum amplitude
    features["max_amplitude"] = np.max(np.abs(y))

    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=n_fft,
        hop_length=hop_length
    )[0]

    features["zcr_mean"] = np.mean(zcr)
    features["zcr_std"] = np.std(zcr)

    # --------------------------------------------------
    # 2. Spectral features
    # --------------------------------------------------

    # STFT magnitude spectrogram
    S = np.abs(
        librosa.stft(
            y,
            n_fft=n_fft,
            hop_length=hop_length
        )
    )

    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        S=S,
        sr=sr
    )[0]

    features["centroid_mean"] = np.mean(centroid)
    features["centroid_std"] = np.std(centroid)

    # Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        S=S,
        sr=sr
    )[0]

    features["bandwidth_mean"] = np.mean(bandwidth)
    features["bandwidth_std"] = np.std(bandwidth)

    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(
        S=S,
        sr=sr,
        roll_percent=0.85
    )[0]

    features["rolloff_mean"] = np.mean(rolloff)
    features["rolloff_std"] = np.std(rolloff)

    # Spectral Crest Factor
    # Ratio between the maximum spectral magnitude
    # and the mean spectral magnitude of each frame.
    spectral_mean = np.mean(S, axis=0)
    spectral_max = np.max(S, axis=0)

    crest = spectral_max / (spectral_mean + 1e-8)

    features["spectral_crest_mean"] = np.mean(crest)
    features["spectral_crest_std"] = np.std(crest)

    # Spectral Flux
    # Sum of positive changes between consecutive
    # normalized magnitude spectra.
    S_norm = S / (np.sum(S, axis=0, keepdims=True) + 1e-8)

    spectral_diff = np.diff(S_norm, axis=1)
    spectral_flux = np.sum(
        np.maximum(spectral_diff, 0) ** 2,
        axis=0
    )

    features["spectral_flux_mean"] = np.mean(spectral_flux)
    features["spectral_flux_std"] = np.std(spectral_flux)

    # --------------------------------------------------
    # 3. MFCC (coefficients 2 to 13)
    # --------------------------------------------------

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc + 1,
        n_fft=n_fft,
        hop_length=hop_length
    )

    # Exclude MFCC 1, keep coefficients 2 to 13.
    mfcc = mfcc[1:13]

    for i in range(mfcc.shape[0]):
        coefficient = i + 2

        features[f"mfcc_{coefficient}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{coefficient}_std"] = np.std(mfcc[i])

    # --------------------------------------------------
    # 4. Chroma features
    # --------------------------------------------------

    chroma = librosa.feature.chroma_stft(
        S=S,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length
    )

    for i in range(12):
        features[f"chroma_{i+1}_mean"] = np.mean(chroma[i])
        features[f"chroma_{i+1}_std"] = np.std(chroma[i])

    # --------------------------------------------------
    # 5. Rhythm features
    # --------------------------------------------------

    # Onset Strength
    onset_env = librosa.onset.onset_strength(
        y=y,
        sr=sr,
        hop_length=hop_length
    )

    features["onset_strength_mean"] = np.mean(onset_env)
    features["onset_strength_std"] = np.std(onset_env)

    # Onset Rate: number of detected onsets per second
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        units="frames"
    )

    duration = len(y) / sr

    features["onset_rate"] = len(onset_frames) / duration

    # Local tempo
    tempo = librosa.feature.tempo(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length
    )

    features["tempo"] = float(np.asarray(tempo).mean())

    # Beat intervals
    beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_length,
        units="frames"
    )[1]

    beat_times = librosa.frames_to_time(
        beat_frames,
        sr=sr,
        hop_length=hop_length
    )

    beat_intervals = np.diff(beat_times)

    if len(beat_intervals) > 0:
        features["beat_interval_mean"] = np.mean(beat_intervals)
        features["beat_interval_std"] = np.std(beat_intervals)
    else:
        features["beat_interval_mean"] = np.nan
        features["beat_interval_std"] = np.nan

    return features



# ============================================================
# 2. FEATURE EXTRACTION FOR ALL WINDOWS OF ONE TRACK
# ============================================================

def extract_track_features(
    windows,
    timestamps,
    sr,
    track_name,
    n_mfcc=13
):
    """
    Extract features for every window of one audio track.

    Returns a DataFrame:
    - One row per audio window
    - One column per feature
    """

    rows = []

    for i, window in enumerate(windows):

        features = extract_window_features(
            window,
            sr,
            n_mfcc=n_mfcc
        )

        start_time, end_time = timestamps[i]

        features["track"] = track_name
        features["window_id"] = i
        features["start_time"] = start_time
        features["end_time"] = end_time

        rows.append(features)

    return pd.DataFrame(rows)





