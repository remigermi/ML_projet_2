# Verified MJF solo labels

`annotations/MJF_Solo_cleaned.csv` lists solo intervals by track. Starts are inclusive and ends exclusive. A 5-second window receives `label=1` when its center lies inside an annotated interval. `annotations/no_solo_tracks.csv` lists the verified track with no solo. The cleaned sources contain 209 intervals across 99 positive tracks and one negative track. The original table is retained as `annotations/MJF_Solo_original.csv`.

Corrections confirmed during annotation review:

- `Mystic Woman (Part 2)`: guitar solo from 0:00 through 3:51 (231 seconds).
- `Catfish Blues`: no solo in the available 100-second excerpt. Two old intervals beyond the excerpt were removed.

`python -m data.label_solos` requires every feature track to appear in one of these two sources. Missing annotations are not interpreted as negative labels. The command also rejects a positive track with no positive window. Run it again after changing the sources, and retrain affected models: previous scores may use different labels and CV stratification.
