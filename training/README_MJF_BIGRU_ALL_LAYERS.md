# BiGRU on all twelve MERT layers: MJF only

This experiment keeps the original 15 MJF test tracks outside selection. The 85 development tracks use the same five track-grouped folds as the MJF CNN layer comparison. Mean fold AP selects the layer; all neural candidates use 20 fixed epochs.

```powershell
.\.venv\Scripts\python.exe -m training.compare_mert_layers --models bigru --folds 5 --epochs 20 --device cpu --threads 4 --batch-tracks 8 --output-dir training/mjf_bigru_all_layers_cv_results
```

The script saves resumable folds in `layer_cache/`, then writes layer and fold rankings, `metrics.json`, out-of-fold predictions, test predictions, and `model.joblib`. The saved run selects layer 8 with 0.7655 mean CV AP. The MJF CNN comparison in `results/layer_cv_results/` used the same folds but CUDA rather than CPU; small differences should be interpreted cautiously.
