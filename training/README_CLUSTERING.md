# MERT clustering and solo instrument groups

This CPU-only experiment uses the 85 MJF development tracks and the same five track-grouped folds as the layer sweep. The 15 test tracks remain untouched. For each fold, standardization and PCA to 64 components are fitted only on the training tracks. K-means with 2, 4 or 8 clusters receives a solo score from training-label prevalence. Instrument clusters are mapped by training-fold majority vote and compared with supervised Logistic Regression and a majority-class baseline.

```powershell
.\.venv\Scripts\python.exe -m training.cluster_instruments_cv --source parts --layer 6
.\.venv\Scripts\python.exe -m training.cluster_instruments_cv --source csv
```

The first command requires the 100 NPZ shards in `data/mert_layer_parts/`; the second uses only the layer-12 MERT CSV. Outputs are in `results/clustering_mert_layer6/` or `results/clustering_mert_layer12/`. Layer-6 K-means reaches 0.569 solo AP (eight clusters), versus 0.384 solo prevalence and 0.758 CNN AP. On known true solo windows, instrument macro-F1 is 0.489 for K-means and 0.704 for Logistic Regression. This conditional instrument metric does not include solo-detection errors.
