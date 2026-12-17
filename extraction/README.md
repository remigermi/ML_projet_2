# Audio extraction code

This directory contains Python modules that decode the MJF videos and compute classical or MERT features. Run them from the repository root with `python -m extraction.<module>`; the [main README](../readme.md) gives the commands in the required order.

The **outputs** are stored under [data/](../data/README.md): decoded WAV files in `data/audio_pcm/`, per-track MERT embeddings in `data/mert_layer_parts/` or `data/JSIR/parts_all_layers/`, and tabular features in `data/features/`. This distinction is why the extraction code and feature data have separate directories.
