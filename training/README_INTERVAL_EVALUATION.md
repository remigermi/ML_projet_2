# Evaluate complete MJF solo intervals

The selected model is the MJF-only temporal CNN on MERT layer 6, with saved out-of-fold and test window predictions in `results/layer_cv_results/`. The script uses existing raw and smoothed binary predictions; it does not retrain or tune a new test threshold.

Consecutive positive windows form an interval `[start, end)`. Internal boundaries lie halfway between adjacent window centers, while the first and last cells extend to observed audio coverage. Missing window IDs break a run. Touching or overlapping reference intervals are merged for binary solo detection, even if their instruments differ. The evaluator checks that saved window labels still match the corrected annotations.

**Event F1 at temporal IoU >= 0.5** uses one-to-one within-track matching. A looser IoU >= 0.1 shows whether a solo was found with inaccurate boundaries. **Temporal overlap F1** weights precision and recall by seconds. Onset and offset errors are measured only on IoU >= 0.1 matched pairs; unmatched solos are excluded from these error medians.

| Predictions | True events | Predicted events | Event F1 @ 0.5 | Overlap F1 |
| --- | ---: | ---: | ---: | ---: |
| CV, raw | 154 | 321 | 0.295 | 0.719 |
| CV, smoothed | 154 | 248 | 0.358 | 0.723 |
| Test, raw | 32 | 59 | 0.418 | 0.683 |
| Test, smoothed | 32 | 51 | 0.482 | 0.686 |

On the exploratory test set, 20 of 32 reference events match at IoU >= 0.5 (precision 0.392; recall 0.625). For 25 pairs matched at IoU >= 0.1, median onset and offset errors are each 5.25 seconds; only 7 of 32 references have both boundaries within 5 seconds.

```powershell
.\.venv\Scripts\python.exe -m training.evaluate_solo_intervals
.\.venv\Scripts\python.exe -m training.evaluate_solo_intervals --predictions-dir NEW_RESULTS --output-dir training/new_interval_results
```

The prediction directory must contain `oof_predictions.csv` and `test_predictions.csv` with track, window ID, start/end time, label, raw prediction and smoothed prediction. The command creates `predicted_intervals.csv`, `per_track_metrics.csv`, `metrics.json`, and `interval_metrics.png` in the chosen output directory.
