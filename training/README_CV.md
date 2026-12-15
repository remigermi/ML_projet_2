# Validation croisée groupée

Depuis la racine du projet, lancer sur CPU :

```powershell
.\.venv\Scripts\python.exe -m training.train_sklearn_cv --folds 5 --output-dir training\cv_results
```

Le script réunit les 70 pistes d'entraînement et les 15 pistes de validation
de `data/split.json` dans un ensemble de développement. Il compare les 21
configurations existantes sur cinq plis `StratifiedGroupKFold`. Une piste reste
entièrement dans la partie entraînement ou validation d'un pli. L'imputation
et la normalisation sont ajustées uniquement sur l'entraînement de chaque pli.

Le modèle est choisi par la moyenne des cinq Average Precision. Le seuil et
le lissage sont choisis sur les prédictions hors pli, puis le modèle retenu est
réentraîné sur les 85 pistes de développement. Les 15 pistes de test restent
séparées pendant toute cette sélection.

Le dossier de sortie contient :

- `cv_results.csv` : classement des 21 configurations ;
- `cv_fold_results.csv` : score de chaque configuration dans chaque pli ;
- `oof_predictions.csv` : prédictions hors pli des 85 pistes de développement ;
- `smoothing_cv.csv` : comparaison des réglages de lissage ;
- `test_predictions.csv` : prédictions sur les 15 pistes de test ;
- `metrics.json` et `model.joblib` : métriques et modèle final.

Le test avait déjà été consulté lors d'expériences précédentes. Les nouveaux
scores de test doivent donc être considérés comme exploratoires.

## XGBoost et LightGBM

Installer les dépendances puis lancer les mêmes cinq plis groupés par piste :

```powershell
.\.venv\Scripts\python.exe -m pip install -r training\requirements-boosting.txt
.\.venv\Scripts\python.exe -m training.train_sklearn_cv --folds 5 --models xgboost,lightgbm --feature-sets classical,mert,combined --threads 4 --output-dir training\boosting_cv_results
```

La grille teste deux profondeurs d'arbre pour XGBoost (`max_depth=3,5`) et
deux nombres de feuilles pour LightGBM (`num_leaves=7,15`), avec 160 arbres
et un taux d'apprentissage de 0,05. Cela représente 60 entraînements, puis
un entraînement final sur les 85 pistes de développement. Les valeurs manquantes
sont imputées et les variables normalisées dans chaque pli, uniquement à partir
de son ensemble d'entraînement. La sortie a le même format que la CV linéaire.

Sur l'exécution locale à cinq plis, les meilleurs scores CV sont :

| Modèle | Variables | Réglage | AP moyenne CV |
| --- | --- | --- | ---: |
| XGBoost | MERT | profondeur 5 | 0,6006 |
| LightGBM | MERT | 15 feuilles | 0,5972 |

XGBoost est retenu parmi les modèles à arbres par la CV. Sur les 15 pistes de
test, il obtient une AP de 0,6495 et un F1 de 0,6360 après lissage. Parmi les
modèles linéaires, la régression logistique sur MERT obtient une AP moyenne CV
de 0,6358 et reste préférable selon le critère de sélection fixé avant le test.
Ses résultats de test sont AP=0,6012 et F1=0,6532 après lissage. Le test ayant
déjà servi à comparer des variantes, ces scores restent exploratoires.

Ces chiffres utilisent l'annotation corrigée de `Mystic Woman (Part 2)` :
solo de guitare de 0 à 231 secondes. Les anciens chiffres ne sont plus
comparables pli par pli car la stratification a changé.
