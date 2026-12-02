
import numpy as np
import librosa
from pathlib import Path


# ============================================================
# 1. AUDIO PREPROCESSING
# ============================================================

def preprocess_audio(
    file_path,
    target_sr=22050,
    mono=True,
    normalize=False
):
    """
    Load and preprocess an audio file.

    - Resample to target_sr
    - Convert to mono if requested
    - Optionally normalize amplitude
    """

    y, sr = librosa.load(
        file_path,
        sr=target_sr,
        mono=mono
    )

    if normalize:
        max_amplitude = np.max(np.abs(y))
        if max_amplitude > 0:
            y = y / max_amplitude

    return y, sr


# ============================================================
# 2. WINDOWING
# ============================================================

def create_windows(
    y,
    sr,
    window_duration=5.0,
    overlap=0.5
):
    """
    Split an audio signal into fixed-duration windows.
    """

    if not 0 <= overlap < 1:
        raise ValueError("overlap must be between 0 and 1.")

    window_size = int(window_duration * sr)
    hop_size = int(window_size * (1 - overlap))

    if window_size <= 0 or hop_size <= 0:
        raise ValueError("Invalid window parameters.")

    windows = []
    timestamps = []

    for start in range(
        0,
        len(y) - window_size + 1,
        hop_size
    ):

        end = start + window_size

        windows.append(y[start:end])

        timestamps.append((
            start / sr,
            end / sr
        ))

    return np.array(windows), timestamps


# ============================================================
# 3. PREPARE ONE AUDIO FILE
# ============================================================

def prepare_audio(
    file_path,
    target_sr=22050,
    mono=True,
    normalize=False,
    window_duration=5.0,
    overlap=0.5
):
    """
    Complete preparation pipeline for one audio file.
    """

    y, sr = preprocess_audio(
        file_path,
        target_sr=target_sr,
        mono=mono,
        normalize=normalize
    )

    windows, timestamps = create_windows(
        y,
        sr,
        window_duration=window_duration,
        overlap=overlap
    )

    return windows, timestamps, sr


# ============================================================
# 4. PREPARE ALL FILES IN A FOLDER
# ============================================================

def prepare_audio_folder(
    folder_path,
    target_sr=22050,
    mono=True,
    normalize=False,
    window_duration=5.0,
    overlap=0.5,
    recursive=False
):
    """
    Prepare all audio files in a folder.

    Returns a dictionary containing the windows
    and timestamps for each audio file.
    """

    folder_path = Path(folder_path)

    if not folder_path.is_dir():
        raise NotADirectoryError(folder_path)

    extensions = ["*.wav", "*.mp3", "*.flac"]

    audio_files = []

    for extension in extensions:
        if recursive:
            audio_files.extend(
                folder_path.rglob(extension)
            )
        else:
            audio_files.extend(
                folder_path.glob(extension)
            )

    audio_files = sorted(audio_files)

    print(f"Found {len(audio_files)} audio files.")

    prepared_data = {}

    for i, file_path in enumerate(audio_files):

        try:
            windows, timestamps, sr = prepare_audio(
                file_path,
                target_sr=target_sr,
                mono=mono,
                normalize=normalize,
                window_duration=window_duration,
                overlap=overlap
            )

            prepared_data[file_path.name] = {
                "windows": windows,
                "timestamps": timestamps,
                "sr": sr
            }

            print(
                f"[{i+1}/{len(audio_files)}] "
                f"{file_path.name}: "
                f"{len(windows)} windows"
            )

        except Exception as e:
            print(f"Error with {file_path.name}: {e}")

    return prepared_data
