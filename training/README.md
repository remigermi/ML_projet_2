# Training guide

Start with the [root README](../readme.md) for installation, data availability, and the complete reproduction order. The detailed guides below document each experiment. Run every command from the repository root.

- [Classical models and boosting](README_CV.md)
- [MLP and temporal CNN](README_NEURAL.md)
- [Twelve MERT layers on MJF](README_MERT_LAYERS.md)
- [MJF-only BiGRU layer sweep](README_MJF_BIGRU_ALL_LAYERS.md)
- [K-means and instrument clusters](README_CLUSTERING.md)
- [MJF + JSIR dataset and model grid](README_COMBINED_MERT.md)
- [Layer-6 CNN versus BiGRU](README_BIGRU.md)
- [Combined-data BiGRU layer sweep](README_BIGRU_ALL_LAYERS.md)
- [Solo and instrument multitask model](README_SOLO_INSTRUMENT.md)
- [Solo interval and boundary evaluation](README_INTERVAL_EVALUATION.md)

The fixed MJF test set was inspected throughout development. Treat its metrics as exploratory. Model selection uses five-fold track-grouped cross-validation on development tracks.
