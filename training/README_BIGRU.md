# Comparer un BiGRU au CNN temporel

Cette expérience utilise le dataset combiné **MJF + JSIR**, la **couche MERT 6** et les mêmes **cinq plis groupés** pour les deux modèles. Le CNN temporel sert de référence. Chaque modèle est entraîné pendant **20 époques fixes** avec le même prétraitement et le même schéma de pondération des classes. La couche et le nombre d'époques sont fixés avant la comparaison.

Le BiGRU projette les 1536 variables MERT vers 128 dimensions, puis applique un GRU bidirectionnel d'une couche avec 64 unités par direction. Une tête linéaire produit un score de solo pour chaque fenêtre. Les séquences de longueurs différentes sont empaquetées ; les fenêtres JSIR sans étiquette coupent les séquences. La perte ignore le remplissage et les gradients du GRU sont limités à une norme de 1.

Le seuil et le lissage sont choisis sur les prédictions hors pli du meilleur modèle en Average Precision moyenne. **Seul ce gagnant est évalué sur le test**. Les métriques de test sont également séparées pour MJF et JSIR.

## Exécution locale

Depuis la racine du dépôt, après `python -m data.build_combined_mert` :

```powershell
.\.venv\Scripts\python.exe -m training.train_combined_mert_cv --layers 6 --models temporal_cnn,bigru --folds 5 --epochs 20 --threads 4 --device cpu --output-dir training\bigru_layer6_cv_results
```

Si un GPU CUDA local est disponible, remplacer `--device cpu` par `--device cuda`.

## Google Colab

Préparer le nouveau ZIP de code et d'index, sans recopier les 100 NPZ MJF :

```powershell
.\.venv\Scripts\python.exe -m cloud.prepare_combined_training --project-filename combined_mert_bigru_project.zip --skip-mjf-archive
```

Déposer `.tmp/combined_mert_colab/combined_mert_bigru_project.zip` dans **`Mon Drive/JSIR_MERT/`**. Le fichier `combined_mert_mjf_parts.zip` et le dossier `parts_all_layers/` utilisés pour l'entraînement précédent restent dans ce dossier Drive.

Ouvrir [colab_bigru_layer6.ipynb](../cloud/colab_bigru_layer6.ipynb), activer le GPU et exécuter les cellules dans l'ordre. Les résultats sont enregistrés dans `Mon Drive/JSIR_MERT/bigru_layer6_cv_results/`, séparément de l'entraînement en cours sur les 12 couches. Les caches de chaque pli permettent de reprendre après une interruption.

Consulter `cv_results.csv` pour comparer les deux Average Precision moyennes sur les cinq plis. `cv_fold_results.csv` détaille les plis ; `metrics.json` et `model.joblib` décrivent le gagnant. Une différence faible ou variable selon les plis ne justifie pas d'adopter le BiGRU.
