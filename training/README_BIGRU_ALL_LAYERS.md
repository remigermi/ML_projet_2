# BiGRU layer sweep on MJF + JSIR

This command evaluates the twelve MERT layers on the combined dataset with five grouped folds, seed 42 and 20 fixed epochs. The already completed layer-6 folds can be reused only when the dataset signature and settings match exactly.

```powershell
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --models bigru --layers 6,3,5,7,4,2,1,8,9,10,11,12 --folds 5 --epochs 20 --device cpu --threads 4 --batch-tracks 8 --seed 42 --reuse-layer6-cache training/bigru_layer6_cv_results --output-dir training/bigru_all_layers_cv_results
```

The saved historical run stopped after layers 6 and 3; it is **not** a completed twelve-layer result. Fold caches allow resumption with identical options. Only after all candidates finish can the selected model be refitted and evaluated on the test split.
