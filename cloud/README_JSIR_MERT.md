# Extraire les 12 couches MERT sur JSIR avec Google Colab

`JSIR/audio/` contient **265 WAV** pour 267 entrées dans `JSIR/metadata.json`. Les deux fichiers manquants sont `MdM7fRE44kE.wav` et `lEIhNZd9xEE.wav`. Les WAV disponibles totalisent environ 17,6 Go et 25,5 h. Six des 265 enregistrements ont un fichier `structure/*.csv` vide : leurs caractéristiques seront extraites, mais leurs fenêtres resteront sans étiquette de solo.

Le workflow utilise `m-a-p/MERT-v1-95M` et extrait ses **12 couches en un seul passage** par fenêtre de **5 s** espacée de **2,5 s**. Pour chaque couche, il conserve la moyenne et l'écart type des 768 dimensions, soit 1536 valeurs. Chaque NPZ contient un tableau `features` de forme `(12, fenêtres, 1536)` en `float16`. La première dimension correspond aux couches 1 à 12 dans cet ordre.

## 1. Préparer les archives sur le PC

Depuis la racine du projet, dans PowerShell :

```powershell
.\.venv\Scripts\python.exe -m cloud.prepare_jsir_colab
```

Le script convertit chaque WAV en FLAC mono 24 kHz, puis crée dans `.tmp/jsir_mert/` :

- `jsir_mert_project.zip` : code, manifeste, métadonnées et annotations de structure ;
- `jsir_audio_001.zip` à `jsir_audio_005.zip` : les audios convertis, environ **2,85 Go** au total ;
- `jsir_manifest.json` : liste des morceaux et archives, nombre attendu de fenêtres et identifiants manquants.

La préparation actuelle compte **36 307 fenêtres**. Si les archives audio ont déjà été préparées, la commande les réutilise. Les ZIP audio n'ont pas changé depuis la version « couche 6 » ; **remplacer en revanche `jsir_mert_project.zip`** par la nouvelle version. Le sous-dossier `flac/` reste sur le PC.

## 2. Envoyer les ZIP sur Google Drive

Créer `Mon Drive/JSIR_MERT/`, puis y déposer le nouveau `jsir_mert_project.zip` et tous les `jsir_audio_*.zip`. Si les cinq ZIP audio s'y trouvent déjà, inutile de les transférer une seconde fois. Attendre la fin des transferts avant de lancer Colab.

## 3. Extraire sur Colab

Importer [colab_jsir_mert.ipynb](colab_jsir_mert.ipynb) dans Google Colab. Choisir **Exécution > Modifier le type d'exécution > GPU**, puis exécuter les cellules dans l'ordre. Utiliser le notebook mis à jour : l'ancien notebook extrait seulement la couche 6.

Chaque morceau produit `Mon Drive/JSIR_MERT/parts_all_layers/{id}.npz`. Si Colab s'interrompt, relancer les cellules : les NPZ terminés sont vérifiés et sautés. Si la mémoire GPU est insuffisante, remplacer `--batch-size 8` par `--batch-size 4` dans la cellule d'extraction.

Une fois les 265 morceaux traités, le notebook crée `Mon Drive/JSIR_MERT/jsir_solo_labels.csv` et son résumé JSON. Une fenêtre est positive si son **centre** tombe dans une section `solo:*`. Les sections `head`, `intro`, `interlude` et `outro` sont négatives. Les sections `trade`, les instants avant la première annotation et les six fichiers de structure vides gardent une étiquette vide et doivent être exclus de l'entraînement.

Les NPZ occupent approximativement **1,3 Go** au total avant compression, en plus des **2,85 Go** d'audio sur Drive. La dernière cellule permet de créer une archive supplémentaire de résultats ; elle est désactivée par défaut pour économiser l'espace. Pour l'activer, mettre `CREATE_RESULTS_ZIP = True` après l'extraction.

## Vérification locale rapide

Pour tester la préparation sur deux morceaux dans un dossier distinct :

```powershell
.\.venv\Scripts\python.exe -m cloud.prepare_jsir_colab --max-tracks 2 --output-dir .tmp/jsir_mert_smoke
```

Le dépôt `JSIR/` et les WAV d'origine ne sont pas modifiés.
