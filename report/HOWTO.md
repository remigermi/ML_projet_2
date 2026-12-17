# Figures automatiques pour le rapport

La [synthèse des expériences et des résultats](SYNTHESE_EXPERIENCES.md) rassemble les chiffres et les figures à utiliser pour rédiger le rapport final.

Le [catalogue des figures](README.md) pointe vers les PNG prêts à insérer dans un document et les SVG vectoriels. Les figures sont regroupées par **dossier d'expérience** dans `report/figures/` ; les résultats MJF et MJF + JSIR ne sont pas classés ensemble, car leurs jeux de données diffèrent.

## Actualisation

Les scripts d'entraînement du projet régénèrent les figures après une exécution terminée : `train_sklearn_cv`, `train_sklearn_gpu`, `train_neural_cv`, `compare_mert_layers`, `train_combined_mert_cv` et `cluster_instruments_cv`. Le générateur ne refait que les expériences dont les CSV ou JSON ont changé. Un dossier passé avec `--output-dir` est également pris en compte, même s'il est hors de `training/` et `results/`.

Après avoir copié des résultats depuis Colab, ou après une expérience produite par un autre script, lancer depuis la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe -m report.generate_plots
```

Pour détecter automatiquement les **nouveaux dossiers** et les résultats qui évoluent pendant un entraînement, garder cette commande ouverte dans un terminal distinct :

```powershell
.\.venv\Scripts\python.exe -m report.generate_plots --watch
```

La surveillance vérifie les dossiers `training/` et `results/` toutes les 30 secondes. `Ctrl+C` l'arrête. Les répertoires contenant `smoke` ou `synthetic` sont ignorés. Pour un dossier situé ailleurs, ajouter `--extra-dir CHEMIN` à la commande.

Si Matplotlib manque dans l'environnement Python :

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib
```

## Figures produites

- **Modèles supervisés** : classement par Average Precision de validation, scores par pli, courbes précision–rappel hors pli et sur test, morceaux les plus erronés, frises des erreurs et effet du lissage. Les expériences qui comparent les 12 couches ajoutent un graphique par couche. Les expériences MJF + JSIR distinguent les deux sources dans les courbes et les frises.
- **Clustering** : comparaison à la prévalence et à la régression logistique, scores par pli, courbes précision–rappel et confusions entre instruments.
- **Dataset combiné** : effectifs et prévalence des solos pour MJF et JSIR.

Le fichier `erreurs_par_morceau.csv` dans chaque dossier de figures conserve les noms complets des morceaux et les nombres de faux solos et de solos manqués.

Les barres d'erreur du classement montrent **l'écart type entre plis** ; elles ne représentent pas un intervalle de confiance. La précision–rappel du test décrit le modèle choisi en validation. Les anciens résultats de `training/sklearn_gpu_results/` utilisent des étiquettes antérieures à la correction de *Mystic Woman (Part 2)* et sont signalés comme historiques dans le catalogue.
