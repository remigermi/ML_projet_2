# Entraînement de la détection de solos

> Les fichiers de `training/sklearn_gpu_results` utilisent les anciennes
> étiquettes, avant la correction de `Mystic Woman (Part 2)` du 15 décembre
> 2026. Pour les scores actuels, utiliser `training/cv_results`,
> `training/boosting_cv_results` et `training/neural_cv_results`.

`train_sklearn_gpu.py` compare trois modèles scikit-learn sur les fenêtres
annotées dans `data/all_features.csv` : `LogisticRegression`,
`RidgeClassifier` et `GaussianNB`. Pour chacun, il évalue les features classiques
(69), MERT (1536) et leur combinaison (1605).

Le partage `data/split.json` garde les pistes distinctes entre entraînement,
validation et test (70 / 15 / 15 pistes). Le prétraitement est ajusté uniquement
sur l'entraînement. Le modèle et ses paramètres sont choisis par Average
Precision sur la validation. Le seuil F1 est choisi sur cette même validation.
Le lissage temporel est ensuite réglé sur la validation, à seuil fixe : il
comble des trous de 0, 1 ou 2 fenêtres et supprime des séquences de solo de
moins de 1, 2 ou 3 fenêtres. Le test n'est utilisé qu'une fois, après ces choix.
Le lissage est appliqué séparément à chaque morceau.

## Exécuter sur le GPU gratuit Google Colab

1. À la racine du dépôt, lancer :

   ```powershell
   .venv\Scripts\python.exe -m cloud.prepare_training
   ```

2. Déposer `.tmp/sklearn_gpu_training.zip` dans
   `Mon Drive/MERT_ML_projet_2/`.
3. Importer `cloud/sklearn_gpu.ipynb` dans Colab. Choisir
   **Exécution > Modifier le type d'exécution > GPU** et exécuter les cellules
   dans l'ordre.
4. Récupérer les fichiers de `Mon Drive/MERT_ML_projet_2/sklearn_gpu_results/` :
   `validation_results.csv`, `smoothing_validation.csv`, `metrics.json`,
   `test_predictions.csv` et `model.joblib`.

Le notebook effectue d'abord un petit essai sur GPU. Il arrête avec une erreur
si CUDA n'est pas disponible. Les trois modèles sélectionnés disposent d'un
support CUDA via l'Array API expérimentale de scikit-learn 1.10 et les tenseurs
PyTorch. Le prétraitement (imputation et normalisation) est effectué sur CPU.
La régression logistique utilise des poids de classes. Ridge n'utilise pas
`class_weight`, car cette option convertit les labels CUDA en NumPy dans
scikit-learn 1.10 ; le seuil de décision est ajusté sur la validation.
Voir la [documentation scikit-learn](https://scikit-learn.org/stable/modules/array_api.html).

## Exécuter localement sur CPU

```powershell
.venv\Scripts\python.exe -m training.train_sklearn_gpu --device cpu --feature-sets mert --models logistic --output-dir results/local_mert_smoothed
```

Cette commande reprend la famille de modèle et les features gagnantes de
l'expérience précédente. Omettre `--feature-sets` et `--models` relance la
comparaison complète. Dans `test_predictions.csv`, `raw_prediction` précède
le lissage et `prediction` est la sortie lissée. `metrics.json` contient les
deux versions des métriques. Le modèle `model.joblib` est sauvegardé avec
ses paramètres sur CPU et les règles de lissage.
