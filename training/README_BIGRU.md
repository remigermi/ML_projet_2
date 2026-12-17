# Temporal CNN versus BiGRU on MJF + JSIR

This comparison fixes MERT layer 6, the same five grouped folds, preprocessing, class weighting and 20 epochs for both architectures. The BiGRU projects 1,536 features to 128 dimensions, then uses one bidirectional GRU layer with 64 units per direction. Unlabeled JSIR windows break sequences. The winner is chosen by mean fold AP; only that model is evaluated on the test split.

```powershell
.\.venv\Scripts\python.exe -m data.build_combined_mert
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --layers 6 --models temporal_cnn,bigru --folds 5 --epochs 20 --threads 4 --device cpu --output-dir training/bigru_layer6_cv_results
```

The command runs locally on CPU; use `--device cuda` if a compatible GPU is available on the same machine. The saved run reaches 0.8200 CNN and 0.8568 BiGRU pooled CV AP. Pooled AP does not measure the effect on MJF: use `training.measure_jsir_transfer` on the same MJF folds for that question.
