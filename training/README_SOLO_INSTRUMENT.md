# Solo et instrument soliste : expérience BiGRU multitâche

Cette expérience utilise les 100 morceaux MJF et les 259 enregistrements JSIR annotés du jeu combiné (six autres enregistrements JSIR sont indexés sans fenêtres annotées). Elle reprend la couche MERT 6 et les groupes de validation croisée du BiGRU binaire, puis ajoute une classification de l'instrument sur les fenêtres annotées comme solo. Les fenêtres sans instrument fiable servent quand même à apprendre la présence d'un solo.

Les catégories restent propres à chaque source : MJF utilise `guitare`, `saxophone`, `piano`, `autre` ; JSIR utilise `horn`, `piano`, `bass`, `guitar`, `other`. Les annotations multiples sont exclues de la perte instrument. Il ne faut pas interpréter `horn` comme synonyme de `saxophone`.

Depuis la racine du dépôt, dans PowerShell :

```powershell
.venv\Scripts\python.exe -m training.train_solo_instrument_cv --device cpu --layer 6 --folds 5 --epochs 20 --threads 4 --batch-tracks 8 --output-dir training/solo_instrument_cv_results
```

Pour vérifier rapidement l'installation et le pipeline complet :

```powershell
.venv\Scripts\python.exe -m training.train_solo_instrument_cv --device cpu --layer 6 --folds 2 --epochs 1 --threads 4 --output-dir training/solo_instrument_smoke
```

Le cache de chaque pli permet de reprendre la commande après interruption avec les **mêmes options**. Une modification de couche, d'hyperparamètre ou des données exige un autre `--output-dir`.

Les résultats sont dans le dossier indiqué : `cv_fold_results.csv`, `oof_predictions.csv`, `test_predictions.csv`, `metrics.json`, `model.joblib` et `instrument_targets.csv`. Le rapport se met à jour automatiquement après l'entraînement complet. Le score principal pour comparer au BiGRU binaire est `cv_mean_average_precision` ; `baseline_comparison` indique la différence par pli si les résultats binaires sont présents et compatibles. `conditional_macro_f1` mesure l'instrument parmi les **vrais solos avec instrument connu**. `end_to_end_macro_f1` inclut aussi la classe « aucun solo » : il pénalise les solos manqués et les instruments annoncés hors solo ; les vrais solos sans instrument fiable sont exclus de cette métrique. Le test est évalué après la CV et ne sert pas au choix des réglages.

On peut essayer d'autres poids de la perte instrument via `--instrument-weight 0.25` ou `1.0`, avec un nouveau dossier de sortie pour chaque essai. Une sélection du poids par CV nécessiterait ensuite une nouvelle évaluation finale ; la valeur par défaut `0.5` est fixée pour cette première expérience.
