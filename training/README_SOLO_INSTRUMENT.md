# Joint solo and instrument prediction

The multitask BiGRU uses MJF and the 259 JSIR recordings with usable labels. It shares an encoder and binary solo head, while retaining source-specific instrument heads: MJF has `guitare`, `saxophone`, `piano`, `autre`; JSIR has `horn`, `piano`, `bass`, `guitar`, `other`. These label values come from the data and are intentionally not translated. Ambiguous instrument annotations do not contribute to instrument loss, but still train the solo head.

```powershell
.\.venv\Scripts\python.exe -m training.train_solo_instrument_cv --device cpu --layer 6 --folds 5 --epochs 20 --threads 4 --batch-tracks 8 --output-dir training/solo_instrument_cv_results
```

The default instrument loss weight is 0.5; try another value with `--instrument-weight` and a fresh output directory. Fold caches support identical-run resumption. `metrics.json` distinguishes conditional macro-F1 on known true solo windows from end-to-end macro-F1, which also penalizes missed and false solos. For MJF, these CV values are 0.8545 and 0.6850 respectively. Test values are exploratory.
