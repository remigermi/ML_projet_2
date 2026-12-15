# MERT sur Google Colab gratuit

Le calcul local continue pendant que vous préparez Colab. Vérifiez d'abord si
`data/mert_features.csv` existe déjà : dans ce cas, aucun transfert n'est utile.

## Préparer les fichiers sur Windows

Dans PowerShell, à la racine du projet :

```powershell
.venv\Scripts\python.exe -m cloud.prepare_colab
```

Cette commande crée deux fichiers dans `.tmp/` :

- `colab_mert_audio.zip` : les 100 WAV décodés, environ 1,94 Go ;
- `colab_mert_project.zip` : le code et les CSV MERT déjà terminés.

L'archive audio est réutilisée si elle existe. Relancez la commande juste avant
le transfert pour actualiser l'archive du projet, car le calcul local avance.
Les vidéos MP4 et les faux WAV de `data/audio/` ne sont pas nécessaires.

## Lancer Colab

1. Créez le dossier `MERT_ML_projet_2` dans **Mon Drive**. Déposez-y les deux
   archives de `.tmp/`.
2. Ouvrez [colab_mert.ipynb](colab_mert.ipynb) dans Google Colab via **Fichier >
   Importer un notebook**.
3. Choisissez **Exécution > Modifier le type d'exécution > GPU**, puis exécutez
   les cellules dans l'ordre. N'autorisez l'accès à Drive que pour votre propre
   notebook.
4. Le résultat sera dans `Mon Drive/MERT_ML_projet_2/data/mert_features.csv`.
   Téléchargez-le et placez-le dans le dossier local `data/`.

Le notebook copie les WAV sur le disque temporaire Colab, puis sauvegarde
chaque piste terminée dans `Mon Drive/MERT_ML_projet_2/data/mert_parts/`. Si la
session s'interrompt, relancez le notebook : il saute les pistes déjà présentes
sur Drive. Le modèle MERT est téléchargé à la première exécution. L'accès GPU
gratuit et la durée de la session ne sont pas garantis.

Le notebook vérifie que le CSV final contient les 17 433 fenêtres attendues.
