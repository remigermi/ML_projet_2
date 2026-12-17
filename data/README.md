# Data layout

Run all commands from the repository root. The [main README](../readme.md) gives the complete reproduction order and training commands.

| Location | Contents | In Git? |
| --- | --- | --- |
| `annotations/MJF_Solo_original.csv` | Original table by Maguette Diouf, formerly `MJF_Solo_Indexed_by_ Maguette_Diouf.csv` | Yes |
| `annotations/MJF_Solo_cleaned.csv`, `annotations/no_solo_tracks.csv` | Corrected solo intervals and verified track without a solo | Yes |
| `splits/mjf_tracks.json` | Fixed train, validation and test track IDs | Yes |
| `features/classical_features.csv` | 69 classical audio features per window | Yes |
| `labels/solo_labels.csv` | Binary MJF window labels derived from the corrected intervals | Yes |
| `video/`, `audio_pcm/` | Authorized MJF videos and decoded PCM WAV files | No |
| `mert_layer_parts/` | Twelve-layer MERT NPZ shards, one per MJF track | No |
| `JSIR/` | External JSIR repository, audio, annotations and MERT shards | No |
| `features/mert_features.csv`, `features/all_features.csv` | Layer-12 export and joined baseline feature table | No; generated locally |
| `combined_mert/` | Index and labels for the MJF + JSIR experiments | No; generated locally |

The local JSIR audio, metadata and NPZ shards live under `data/JSIR/`. They are obtained separately and are not versioned here. Legacy directories removed during cleanup were `data/audio/` (undecodable WAVs), `data/mert_parts/` (partial CSV shards), and `data/data/mert_parts/` (an accidental nested copy). The current pipeline uses `data/audio_pcm/` and `data/mert_layer_parts/`.

To rebuild the small and large tables after obtaining the authorized source audio:

```powershell
.\.venv\Scripts\python.exe -m extraction.convert_mp4_audio --mp4-dir data/video --wav-dir data/audio_pcm
.\.venv\Scripts\python.exe -m extraction.extract_classical --audio-dir data/audio_pcm --output data/features/classical_features.csv
.\.venv\Scripts\python.exe -m extraction.extract_mert_layers --audio-dir data/audio_pcm --output-dir data/mert_layer_parts --device cpu
.\.venv\Scripts\python.exe -m extraction.export_mert_layer_csv --parts-dir data/mert_layer_parts --output data/features/mert_features.csv --layer 12
.\.venv\Scripts\python.exe -m data.label_solos
```

Use `--device cuda` for MERT extraction if a compatible local GPU is available. The annotation conventions and corrections are documented in [README_LABELS.md](README_LABELS.md).
