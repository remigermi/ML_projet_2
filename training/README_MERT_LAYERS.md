# Comparer les 12 couches de MERT

L'extraction des couches 1 à 12 se fait en **un seul passage de MERT** par
fenêtre de cinq secondes. Chaque piste est enregistrée dans un fichier NPZ
reprenable (`data/mert_layer_parts/`). Les valeurs sont stockées en `float16`
pour limiter l'espace sur Google Drive, puis converties en `float32` pour les
entraînements. La couche 12 a été comparée au CSV existant sur quatre fenêtres :
les écarts observés après conversion `float16` sont au plus de l'ordre de
`6e-5` sur les dimensions vérifiées.

Chaque couche est testée avec les **mêmes cinq plis groupés par piste** :

- régression logistique avec `alpha` égal à 1, 10 ou 100 ;
- MLP avec 20 époques fixes ;
- CNN temporel avec 20 époques fixes.

Cela donne 60 configurations et 300 entraînements de pli. Le choix de la
couche et du modèle utilise uniquement l'Average Precision moyenne en CV.
Le seuil et le lissage sont choisis sur les prédictions hors pli. Le modèle
retenu est ensuite réentraîné sur les 85 pistes de développement et évalué
sur les 15 pistes de test. Les résultats de chaque couche sont sauvegardés
sur Drive et la CV reprend à la dernière couche complète après interruption.

## Google Colab GPU

1. À la racine du dépôt, lancer :

   ```powershell
   .\.venv\Scripts\python.exe -m cloud.prepare_layer_comparison
   ```

2. Déposer `.tmp/colab_mert_audio.zip` et
   `.tmp/colab_mert_layers_project.zip` dans `Mon Drive/MERT_ML_projet_2/`.
   Si l'archive audio est déjà dans ce dossier, seul le nouveau ZIP du projet
   doit être transféré.
3. Importer [cloud/colab_mert_layers.ipynb](../cloud/colab_mert_layers.ipynb)
   dans Colab, activer le GPU, puis exécuter les six cellules dans l'ordre.
4. Placer le ZIP téléchargé `mert_layers_results.zip` dans `training/` et
   l'ouvrir pour lire `layer_summary.csv` et `metrics.json`.

Les NPZ de chaque piste restent dans
`Mon Drive/MERT_ML_projet_2/data/mert_layer_parts/` pour éviter de refaire
l'extraction si Colab s'interrompt. En cas de mémoire GPU insuffisante, réduire
`--batch-size 8` à `--batch-size 4` dans la cellule d'extraction. Le ZIP final
contient les résultats et le modèle retenu, sans les NPZ volumineux.

## Exécution locale

L'extraction CPU est possible mais longue : le test local a pris 4 à 6 secondes
pour quatre fenêtres. Les commandes sont :

```powershell
.\.venv\Scripts\python.exe -m feature.extract_mert_layers --audio-dir data/audio_pcm --output-dir data/mert_layer_parts --device cpu
.\.venv\Scripts\python.exe -m training.compare_mert_layers --parts-dir data/mert_layer_parts --labels data/solo_labels.csv --split data/split.json --output-dir training/layer_cv_results --device cpu
```

Les résultats de test déjà consultés dans ce projet restent exploratoires.

## Résultats obtenus

Les résultats reçus sont dans `results/layer_cv_results/`. Le tableau donne
l'Average Precision moyenne sur les cinq plis. Pour la régression logistique,
la meilleure valeur de `alpha` parmi 1, 10 et 100 est affichée pour chaque
couche.

| Couche | Logistique | MLP | CNN temporel |
| ---: | ---: | ---: | ---: |
| 1 | 0,6308 | 0,6575 | 0,7011 |
| 2 | 0,6430 | 0,6485 | 0,6777 |
| 3 | 0,6477 | 0,6501 | 0,7210 |
| 4 | 0,6692 | 0,6754 | 0,7237 |
| 5 | **0,6924** | 0,6907 | 0,7463 |
| 6 | 0,6857 | **0,7034** | **0,7578** |
| 7 | 0,6755 | 0,6884 | 0,7409 |
| 8 | 0,6816 | 0,6890 | 0,7293 |
| 9 | 0,6481 | 0,6509 | 0,6841 |
| 10 | 0,6406 | 0,6492 | 0,7374 |
| 11 | 0,6233 | 0,6352 | 0,6438 |
| 12 | 0,6359 | 0,6322 | 0,6730 |

La couche 6 avec le CNN est retenue par la CV. Son AP sur le test est 0,7288 ;
après lissage, le F1 est 0,6873, la précision 0,5656 et le rappel 0,8757.
À modèle égal, la couche 6 dépasse la couche 12 sur les cinq plis, avec un
gain moyen de 0,0848 AP. Les couches 5 et 7 sont proches de la couche 6.
Le test a déjà servi aux expériences précédentes ; l'écart de test avec ces
anciens modèles est donc exploratoire.
