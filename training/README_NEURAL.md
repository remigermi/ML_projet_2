# MLP and temporal CNN on MJF

The MLP has one 128-unit hidden layer and predicts each window separately. The temporal CNN uses width-five one-dimensional convolutions over ordered windows. Both use AdamW, weighted binary loss, dropout 0.3, and 20 fixed epochs. The five CV folds group by track; imputation and scaling are fitted within each fold. The temporal CNN uses past and future context and is intended for offline inference.

```powershell
.\.venv\Scripts\python.exe -m training.train_neural_cv --folds 5 --epochs 20 --device cpu --threads 4 --output-dir training/neural_cv_results
```

This early combined-feature experiment gives 0.6346 mean CV AP for the MLP and 0.6332 for the CNN. The selected MLP reaches 0.6207 exploratory test AP. These are distinct from the later twelve-layer MERT sweep. Outputs include fold results, out-of-fold and test predictions, smoothing settings, `metrics.json` and a local `model.joblib` artifact.
