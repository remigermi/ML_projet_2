# Entraînement MERT sur MJF et JSIR

## Dataset préparé

Depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe -m data.build_combined_mert
```

La commande lit les **100 morceaux MJF** dans `data/mert_layer_parts/`, les **265 morceaux JSIR** dans `JSIR/parts_all_layers/`, leurs annotations et les 12 couches MERT. Elle écrit dans `data/combined_mert/` :

- `tracks.csv` : les 365 morceaux, leur origine, le chemin de leur NPZ et le nombre de fenêtres étiquetées ;
- `labels.csv` : les fenêtres utilisables pour l'entraînement, avec leur origine et leur groupe de validation ;
- `split.json` : répartition fixe entre développement et test ;
- `manifest.json` : dimensions et effectifs du dataset ;
- `jsir_solo_labels.csv` et son résumé : annotations JSIR de toutes les fenêtres, y compris celles sans étiquette.

Les NPZ ne sont pas copiés : le dataset référence les fichiers déjà présents. Les tableaux `features` de ces NPZ ont la forme `(12, fenêtres, 1536)`. L'index comprend **53 740 fenêtres**, dont **51 499 étiquetées**. Les **2 241 fenêtres JSIR sans étiquette** (sections `trade`, avant la première annotation ou structure vide) sont exclues de la CV. Les six morceaux dont la structure est vide sont conservés dans `tracks.csv`, avec zéro fenêtre d'entraînement.

Les 15 morceaux MJF du test initial restent dans le test. Les morceaux JSIR sont séparés par **standard musical** : plusieurs versions du même standard restent ensemble dans le développement ou dans le test. La validation croisée utilise ensuite des groupes MJF par morceau et JSIR par standard. L'imputation et la normalisation sont ajustées uniquement sur la partie entraînement de chaque pli.

Les variables classiques n'ont pas été extraites pour JSIR ; cette expérience utilise donc les mêmes **1536 variables MERT** pour les deux sources et pour tous les modèles. L'évaluation sur le test MJF reste exploratoire car ses résultats ont déjà été consultés dans le projet.

## Comparer les 12 couches et tous les modèles

Installer les dépendances des modèles à arbres si nécessaire :

```powershell
.\.venv\Scripts\python.exe -m pip install -r training\requirements-boosting.txt
```

Lancer la comparaison complète :

```powershell
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --folds 5 --epochs 20 --threads 4 --device cpu
```

La grille teste, pour **chacune des 12 couches**, la régression logistique, Ridge, GaussianNB, XGBoost, LightGBM, le MLP et le CNN temporel. Les modèles linéaires et à arbres ont plusieurs réglages. Cela représente **13 configurations par couche**, **780 entraînements de pli** et un entraînement final. C'est un calcul long ; commencer par une sélection de modèles ou de couches si nécessaire :

```powershell
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --layers 5,6,7 --models logistic,xgboost,lightgbm,mlp,temporal_cnn --folds 5 --epochs 20 --output-dir training\combined_mert_selected_results
```

Pour utiliser un GPU CUDA disponible, remplacer `--device cpu` par `--device cuda`. Ce réglage accélère le MLP et le CNN ; les modèles scikit-learn, XGBoost et LightGBM restent sur CPU dans ce script.

Les résultats sont écrits dans `training/combined_mert_cv_results/`. Chaque entraînement de pli est sauvegardé dans `cache/` : relancer **la même commande avec le même dossier de sortie** pour reprendre après une interruption. Changer la grille ou les données nécessite un nouveau dossier de sortie.

- `cv_results.csv` : comparaison de toutes les couches, modèles et réglages selon l'Average Precision moyenne des plis ;
- `cv_fold_results.csv` : métriques de chaque pli ;
- `layer_summary.csv` : meilleur candidat pour chaque couche ;
- `oof_predictions.csv` et `test_predictions.csv` : prédictions du modèle retenu ;
- `smoothing_cv.csv`, `metrics.json` et `model.joblib` : seuil, lissage, métriques et modèle final. `metrics.json` donne aussi les scores du test séparément pour MJF et JSIR.

Le modèle et la couche sont choisis en CV ; le test est évalué une seule fois pour le gagnant. Le CNN et le lissage respectent les coupures créées par les fenêtres JSIR sans étiquette.

## Google Colab

Préparer les deux ZIP à envoyer sur Drive :

```powershell
.\.venv\Scripts\python.exe -m cloud.prepare_combined_training
```

Dans `Mon Drive/JSIR_MERT/`, déposer les deux fichiers de `.tmp/combined_mert_colab/` : `combined_mert_training_project.zip` et `combined_mert_mjf_parts.zip` (environ 0,58 Go). Les 265 NPZ JSIR doivent déjà être dans `Mon Drive/JSIR_MERT/parts_all_layers/` ; ils n'ont pas besoin d'être transférés une seconde fois.

Ouvrir [le notebook d'entraînement Colab](../cloud/colab_combined_mert_training.ipynb), activer le GPU et exécuter les cellules dans l'ordre. Le notebook copie les NPZ en stockage local Colab pour accélérer leur lecture, puis écrit les caches et les résultats dans `Mon Drive/JSIR_MERT/combined_mert_cv_results/`. Après une déconnexion, relancer les cellules : les entraînements de pli terminés sont repris depuis les caches. La comparaison complète est volumineuse ; elle peut nécessiter plusieurs sessions Colab.

L'expérience supplémentaire **BiGRU contre CNN sur la couche 6** dispose d'une [procédure séparée](README_BIGRU.md) et d'un dossier de résultats distinct.
