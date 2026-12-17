# BiGRU sur les 12 couches, MJF uniquement

Cette expérience entraîne le BiGRU seulement sur les 100 morceaux MJF. Elle garde le test initial de 15 morceaux hors de la validation croisée. Les 85 autres morceaux sont répartis en cinq plis groupés par morceau, identiques à ceux de la comparaison des couches du CNN sur MJF. L'AP moyenne des plis sert à choisir la couche ; le test ne sert pas au choix.

Commande depuis la racine du dépôt :

```powershell
.venv\Scripts\python.exe -m training.compare_mert_layers --models bigru --folds 5 --epochs 20 --device cpu --threads 4 --batch-tracks 8 --output-dir training\mjf_bigru_all_layers_cv_results
```

Le script sauvegarde chaque pli dans `layer_cache/` et écrit `layer_cv_results.csv` et `layer_fold_results.csv` après chaque couche terminée. Relancer exactement la même commande reprend les plis complets. Après les 12 couches, il entraîne le gagnant sur tout le développement MJF et écrit `metrics.json`, `oof_predictions.csv`, `test_predictions.csv` et `model.joblib`.

Les résultats CNN MJF seuls déjà disponibles sont dans `results/layer_cv_results/`. Ils utilisent les mêmes plis et 20 époques, mais avaient été entraînés sur CUDA ; il faut garder cette différence d'environnement à l'esprit pour comparer de petits écarts.
