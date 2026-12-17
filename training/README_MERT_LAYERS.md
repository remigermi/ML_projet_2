# Compare all twelve MERT layers on MJF

Each 5-second window has a 2.5-second hop. One MERT extraction pass stores twelve layers per track in `data/mert_layer_parts/*.npz` as float16, each with 1,536 mean/std features. Layer 12 was checked against the older CSV on four windows; quantization differences were around 6e-5 or smaller in the checked dimensions.

The default five-fold track-grouped sweep tests three Logistic Regression settings, MLP and temporal CNN on each layer: 60 configurations and 300 fold fits. Mean fold AP selects the model and layer, and the winner is refitted on the 85 development tracks. The 15 test tracks are exploratory. To run locally after extraction:

```powershell
.\.venv\Scripts\python.exe -m extraction.extract_mert_layers --audio-dir data/audio_pcm --output-dir data/mert_layer_parts --device cpu
.\.venv\Scripts\python.exe -m training.compare_mert_layers --parts-dir data/mert_layer_parts --labels data/labels/solo_labels.csv --split data/splits/mjf_tracks.json --folds 5 --epochs 20 --device cpu --output-dir training/layer_cv_results
```

Both commands accept `--device cuda` on a compatible local NVIDIA GPU. Fold caches allow identical runs to resume. The saved MJF sweep selects CNN layer 6 with mean CV AP 0.7578 and exploratory test AP 0.7288. The [MJF-only BiGRU sweep](README_MJF_BIGRU_ALL_LAYERS.md) is separate.
