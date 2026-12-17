# Comparaison BiGRU sur les 12 couches MERT

L'expérience compare les couches 1 à 12 sur le dataset MJF + JSIR avec les mêmes cinq plis groupés, 20 époques, graine 42 et prétraitement que le BiGRU de la couche 6. Les cinq plis déjà calculés sur cette couche sont réutilisés uniquement si leur signature de données et leurs paramètres correspondent exactement.

La commande locale, à lancer depuis la racine du dépôt, est :

```powershell
.venv\Scripts\python.exe -m training.train_combined_mert_cv --models bigru --layers 6,3,5,7,4,2,1,8,9,10,11,12 --folds 5 --epochs 20 --device cpu --threads 4 --batch-tracks 8 --seed 42 --reuse-layer6-cache training\bigru_layer6_cv_results --output-dir training\bigru_all_layers_cv_results
```

L'ordre commence par les couches les plus prometteuses du CNN, mais les 12 couches sont évaluées. Les prédictions de chaque pli sont sauvegardées dans `cache/`. Relancer exactement la même commande reprend les plis terminés. `cv_results.csv` et `cv_fold_results.csv` sont mis à jour après chaque couche terminée. Le meilleur modèle est choisi sur l'AP moyenne des cinq plis ; seul celui-ci est ensuite ajusté sur tout le développement et évalué sur le test. Les résultats finaux sont `metrics.json`, `layer_summary.csv`, `oof_predictions.csv`, `test_predictions.csv` et `model.joblib`.

Sur la machine locale, il n'y a pas de CUDA et les cinq plis BiGRU de la couche 6 avaient pris de 131 à 193 secondes chacun. La comparaison entière peut donc durer plusieurs heures sur CPU.
