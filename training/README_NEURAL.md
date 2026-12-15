# Réseaux de neurones pour la détection de solos

Depuis la racine du projet, avec l'environnement virtuel existant :

```powershell
.\.venv\Scripts\python.exe -m training.train_neural_cv --folds 5 --epochs 20 --device cpu --threads 4 --output-dir training\neural_cv_results
```

Le script compare deux réseaux sur les 1 605 variables classiques et MERT :

- `mlp` : une couche cachée de 128 unités, qui classe chaque fenêtre seule ;
- `temporal_cnn` : des convolutions 1D de largeur 5 sur les fenêtres ordonnées
  de chaque piste, avec une projection initiale vers 64 canaux.

Les deux modèles utilisent AdamW, une perte binaire pondérée selon la fréquence
des classes, 20 époques fixes et un dropout de 0,3. Le nombre d'époques n'est pas
choisi sur les plis de validation. Les pistes sont réparties en cinq plis avec
`StratifiedGroupKFold` ; aucune piste ne traverse deux parties d'un pli.
L'imputation et la normalisation sont ajustées sur l'entraînement de chaque pli.
Le CNN voit le contexte passé et futur d'une fenêtre dans sa piste : il convient
à l'analyse hors ligne, pas à une prédiction en temps réel sans modification.

| Modèle | AP moyenne CV | Écart type entre plis |
| --- | ---: | ---: |
| MLP | **0,6346** | 0,0905 |
| CNN temporel | 0,6332 | 0,1045 |
| Régression logistique sur MERT | 0,6358 | 0,0668 |

Le MLP est retenu parmi les deux réseaux par la CV. Sur les 15 pistes de test,
il obtient une AP de 0,6207 et un F1 de 0,6563 après lissage. Le seuil et le
lissage sont choisis sur les prédictions hors pli, puis le MLP est réentraîné
sur les 85 pistes de développement. Le test a déjà été consulté lors d'essais
précédents : ses chiffres restent exploratoires.

Ces chiffres utilisent l'annotation corrigée de `Mystic Woman (Part 2)` :
solo de guitare de 0 à 231 secondes. Les anciens résultats, où la piste entière
était étiquetée négative, ne sont plus comparables pli par pli.

Les fichiers `cv_results.csv`, `cv_fold_results.csv`, `oof_predictions.csv`,
`smoothing_cv.csv`, `test_predictions.csv` et `metrics.json` décrivent
l'expérience. `model.joblib` contient les poids, l'imputation, la normalisation,
la liste des variables, le seuil et le lissage. Pour le recharger, utiliser
`load_model_artifact` de `training.train_neural_cv`.
