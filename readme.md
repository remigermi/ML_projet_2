# Instrumental solo detection in Montreux Jazz Festival recordings

This repository studies **when an instrumental solo begins and ends** in a live recording, and which instrument is playing it. The original project plan also proposed comparing audio with concert video. The completed experiments are **audio only**; no video model or audio-video fusion result is available.

## What is included

The [data directory guide](data/README.md) explains the inputs and outputs. The [extraction directory](extraction/README.md) contains the code that produces audio features; `data/features/` contains the resulting tables.

| Path | Purpose | In Git? |
| --- | --- | --- |
| `data/annotations/MJF_Solo_cleaned.csv`, `data/annotations/no_solo_tracks.csv` | Corrected MJF solo intervals and verified track without a solo | Yes |
| `data/features/classical_features.csv`, `data/labels/solo_labels.csv`, `data/splits/mjf_tracks.json` | 69 acoustic features, binary window labels, fixed 70/15/15 track split | Yes |
| `results/layer_cv_results/`, selected `training/*_results/` | Saved fold scores, predictions and metrics | Selected runs only |
| `training/solo_interval_results/` | Generated interval metrics and plots | No; rebuild from saved predictions |
| `data/video/`, `data/audio_pcm/` | Restricted MJF videos and decoded audio | No; obtain from the authorized MJF provider |
| `data/mert_layer_parts/` | Twelve-layer MERT embeddings for 100 MJF tracks | No; extract from the authorized audio or restore the team's NPZ archive |
| `data/JSIR/` | Public JSIR repository, audio, annotations and extracted NPZ files | No; obtain separately |

The cleaned MJF table contains **209 intervals in 99 annotated tracks**; one additional track is verified as having no solo. The 100 recordings produce **17,433** windows of 5 seconds with a 2.5-second hop. A window is positive if its center falls in an annotated interval. The original plan's 0.5-second grid and concert-level grouping were not implemented. Cross-validation groups by **track**, so excerpts from the same concert can still cross folds. The fixed MJF test set contains 15 tracks and has been examined during development; test scores are exploratory.

Documentation, notebook instructions, and user-facing code text are in English. Original annotation values and saved result filenames are preserved for reproducibility.

## Installation

Run commands from the repository root. Python **3.12** is the tested local version. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, use `python3.12 -m venv .venv`, activate it, and replace `.\.venv\Scripts\python.exe` below with `python`. A CPU PyTorch build is sufficient for the classical models and the smaller neural runs. For MERT extraction, install a PyTorch build compatible with your CUDA driver from [the PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining requirements. The model `m-a-p/MERT-v1-95M` is fetched from Hugging Face on first use; internet access and model-license compliance are required.

Sanity check the existing results without downloading any audio:

```powershell
.\.venv\Scripts\python.exe -m unittest training.test_evaluate_solo_intervals -v
.\.venv\Scripts\python.exe -m training.evaluate_solo_intervals
```

The second command rebuilds the CNN's solo intervals and event metrics from the saved MJF predictions in `results/layer_cv_results/`. Its outputs are in `training/solo_interval_results/`.

## Rebuild the MJF experiment from source audio

**Access requirement.** The original MJF videos are not distributed here. Obtain the 100 authorized MP4 files from the project data owner and put them in `data/video/`. Their stems must correspond to the track IDs in `data/annotations/MJF_Solo_cleaned.csv` / `data/annotations/no_solo_tracks.csv`. Do not redistribute the restricted recordings. The following steps create large local files and take substantial compute time.

1. Decode the videos to mono 22,050 Hz PCM WAV and extract the classical descriptors:

   ```powershell
   .\.venv\Scripts\python.exe -m extraction.convert_mp4_audio --mp4-dir data/video --wav-dir data/audio_pcm
   .\.venv\Scripts\python.exe -m extraction.extract_classical --audio-dir data/audio_pcm --output data/features/classical_features.csv
   ```

2. Extract all twelve MERT layers locally. The output is one resumable NPZ shard per track in `data/mert_layer_parts/`. The CPU command works without a GPU but takes substantially longer. Use `--device cuda` instead if your computer has a compatible NVIDIA GPU. See the [MJF layer guide](training/README_MERT_LAYERS.md) for the training protocol.

   ```powershell
   .\.venv\Scripts\python.exe -m extraction.extract_mert_layers --audio-dir data/audio_pcm --output-dir data/mert_layer_parts --device cpu
   ```

3. Export layer 12 to the CSV expected by the earlier feature-based baselines and regenerate labels. The NPZ files store float16 embeddings, so these re-exported values may differ slightly from the original float32 CSV. `data/labels/solo_labels.csv` is already committed if only the layer sweep is needed.

   ```powershell
   .\.venv\Scripts\python.exe -m extraction.export_mert_layer_csv --parts-dir data/mert_layer_parts --output data/features/mert_features.csv --layer 12
   .\.venv\Scripts\python.exe -m data.label_solos
   ```

4. Run the MJF experiments. The 12-layer comparison is the main audio model sweep and may take many hours. Every training command writes fold results, out-of-fold predictions, test predictions and a `metrics.json` file to its output directory. Use a **new output directory** when changing data or hyperparameters; otherwise resumable caches may no longer describe the run.

   ```powershell
   .\.venv\Scripts\python.exe -m training.train_sklearn_cv --folds 5 --output-dir training/cv_reproduced
   .\.venv\Scripts\python.exe -m training.train_sklearn_cv --folds 5 --models xgboost,lightgbm --feature-sets classical,mert,combined --output-dir training/boosting_reproduced
   .\.venv\Scripts\python.exe -m training.train_neural_cv --folds 5 --epochs 20 --device cpu --output-dir training/neural_reproduced
   .\.venv\Scripts\python.exe -m training.compare_mert_layers --folds 5 --epochs 20 --models logistic,mlp,temporal_cnn --device cpu --parts-dir data/mert_layer_parts --output-dir training/mjf_layers_reproduced
   .\.venv\Scripts\python.exe -m training.compare_mert_layers --folds 5 --epochs 20 --models bigru --device cpu --parts-dir data/mert_layer_parts --output-dir training/mjf_bigru_reproduced
   .\.venv\Scripts\python.exe -m training.cluster_instruments_cv --source parts --layer 6
   ```

   The default layer sweep has three Logistic Regression settings per layer, plus MLP and CNN. Pass `--models bigru` separately, as above. The selected CNN in the saved experiment uses MERT layer 6; the best BiGRU validation layer is 8. To evaluate timecodes for a reproduced CNN run, point the interval evaluator to its prediction directory:

   ```powershell
   .\.venv\Scripts\python.exe -m training.evaluate_solo_intervals --predictions-dir training/mjf_layers_reproduced --output-dir training/solo_interval_reproduced
   ```

## Rebuild the JSIR and combined-data experiments

Clone [JSIR](https://github.com/MALerLab/JSIR) into `data/JSIR/` with `git clone https://github.com/MALerLab/JSIR data/JSIR`, then obtain its audio according to its own documentation. The experiment used **265 accessible WAV files** out of 267 metadata entries; two were unavailable. Six of the 265 have no usable structure labels. Preserve the same set if comparing against the saved scores. JSIR's section labels are transformed into solo-window labels by `data.prepare_jsir_labels`; unlabeled sections are excluded rather than treated as negatives.

After placing the 265 WAVs in `data/JSIR/audio/`, extract all twelve layers locally and build the combined index:

```powershell
.\.venv\Scripts\python.exe -m extraction.extract_jsir_mert --audio-dir data/JSIR/audio --output-dir data/JSIR/parts_all_layers --device cpu
.\.venv\Scripts\python.exe -m data.build_combined_mert
```

Then run the combined experiments, keeping the existing 15 MJF test tracks separate and grouping multiple versions of each JSIR standard together:

```powershell
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --models logistic,ridge,gaussian_nb,xgboost,lightgbm,mlp,temporal_cnn --folds 5 --epochs 20 --device cpu --output-dir training/combined_reproduced
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --layers 6 --models temporal_cnn,bigru --folds 5 --epochs 20 --device cpu --output-dir training/bigru_layer6_reproduced
.\.venv\Scripts\python.exe -m training.train_solo_instrument_cv --layer 6 --folds 5 --epochs 20 --device cpu --baseline-dir training/bigru_layer6_reproduced --output-dir training/solo_instrument_reproduced
.\.venv\Scripts\python.exe -m training.measure_jsir_transfer --reference-dir training/bigru_layer6_reproduced --output-dir training/jsir_transfer_reproduced --test
```

The original combined 12-layer model grid was **interrupted after layer 7**; do not present its partial ranking as a completed 12-layer experiment. The JSIR transfer script requires the matching layer-6 combined run; consult [its detailed instructions](training/README_BIGRU.md) and [the combined-data guide](training/README_COMBINED_MERT.md) before rerunning the ablation. Training MJF and JSIR together raises pooled scores, but on the same MJF folds it does not improve the BiGRU and lowers the CNN's AP.

## Verify saved results

The main saved CNN achieves **0.7578 mean five-fold MJF AP** and **0.7288 exploratory test AP**. Its smoothed interval predictions reach **0.482 event F1 at temporal IoU >= 0.5** on the test tracks. The BiGRU reaches **0.7655 mean MJF CV AP**, a small difference relative to fold variation. The corresponding metrics and predictions are in `results/layer_cv_results/` and the documented `training/*_results/` directories.

To inspect tracks and prediction errors locally, run `.\.venv\Scripts\python.exe -m jupyterlab` and open the [error analysis notebook](notebooks/analyse_erreurs_solos.ipynb). The commands above reproduce the corrected experiments without a cloud service.

## Reproducibility limits

- **MJF audio is restricted** and cannot be obtained from this Git repository alone. The committed feature and prediction tables permit score inspection without it, but retraining the twelve-layer models requires the omitted NPZ shards or authorized audio.
- **JSIR audio and NPZ files are external**; follow its license and the 265-file subset used here. Do not silently treat the six unlabeled recordings as negative examples.
- **Test results are exploratory.** The 15 MJF test tracks were consulted across experiments. New generalization claims need an untouched test set, ideally grouped by concert.
- Neural and GPU results can vary slightly with hardware and dependency versions. Selection should be based on the same folds and metric, not on exact floating-point equality.
- Re-extracted classical features can differ slightly from the committed CSV because source decoding and audio-library versions can vary. A one-track check matched all 482 window identifiers and 69 feature columns, with mean differences below 0.5% for representative energy, centroid and MFCC features.
