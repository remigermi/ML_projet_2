# Combined MJF + JSIR MERT dataset

Place the 100 MJF NPZ files in `data/mert_layer_parts/` and the 265 available JSIR NPZ files in `data/JSIR/parts_all_layers/`. The [root README](../readme.md) gives the local extraction commands for both. Then run:

```powershell
.\.venv\Scripts\python.exe -m data.build_combined_mert
```

This creates `data/combined_mert/tracks.csv`, `labels.csv`, `split.json` and `manifest.json`. The indexed set has 365 recordings, 53,740 windows, and 51,499 labeled windows. JSIR sections marked `trade`, times before the first annotation, and six recordings with empty structure are excluded from model fitting. The original 15 MJF test tracks stay in test. JSIR versions of the same standard remain in the same development/test split and CV group. Classical features were not extracted for JSIR, so combined experiments use 1,536 MERT values per window.

A full model grid is expensive; the saved historical run stopped after the first six layers and two folds of layer 7. To reproduce a selected subset:

```powershell
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --layers 5,6,7 --models logistic,xgboost,lightgbm,mlp,temporal_cnn --folds 5 --epochs 20 --device cpu --output-dir training/combined_subset_results
```

The complete grid uses Logistic Regression, Ridge, Gaussian Naive Bayes, XGBoost, LightGBM, MLP and CNN on all twelve layers. It has 13 configurations per layer and 780 fold fits. Use a fresh output directory when changing settings; identical runs can resume from `cache/`. See the [layer-6 CNN/BiGRU comparison](README_BIGRU.md) and [instrument multitask experiment](README_SOLO_INSTRUMENT.md). Pooled MJF+JSIR AP must not be compared directly with MJF-only AP.
