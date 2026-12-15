# Clustering MERT et instrument soliste

L'expérience compare K-means à un classifieur supervisé sur les représentations
MERT. Elle utilise les 85 morceaux de développement et cinq plis séparés par
morceau. Les 15 morceaux de test restent hors de l'expérience. Les plis sont
identiques à ceux de la comparaison des couches MERT.

## Lancer en local (CPU)

Depuis la racine du dépôt, après avoir copié les 100 fichiers `.npz` dans
`data/mert_layer_parts/` :

```powershell
.\.venv\Scripts\python.exe -m training.cluster_instruments_cv --source parts --layer 6
```

Le script peut aussi utiliser le CSV déjà présent, qui contient uniquement la
couche 12 :

```powershell
.\.venv\Scripts\python.exe -m training.cluster_instruments_cv --source csv
```

Avec `--source auto` (valeur par défaut), les fichiers des 12 couches sont
utilisés s'ils sont présents. Les sorties sont écrites dans
`results/clustering_mert_layer6/` ou `results/clustering_mert_layer12/` :
`summary.csv`, `fold_metrics.csv`, les prédictions hors pli, les profils des
groupes et `instrument_report.json`.

## Méthode

- Chaque fenêtre de 5 s, décalée de 2,5 s, est décrite par 1536 valeurs MERT.
  La standardisation et la projection PCA à 64 dimensions sont ajustées
  uniquement sur les morceaux d'entraînement de chaque pli.
- Pour les solos, K-means utilise 2, 4 ou 8 groupes. Chaque groupe reçoit un
  score égal à sa proportion de solos dans le pli d'entraînement (avec un
  léger lissage). L'Average Precision est calculée sur les morceaux de
  validation. La prévalence des solos sert de référence.
- Pour les instruments, seules les fenêtres situées au centre d'un solo
  annoté et possédant un instrument non ambigu sont évaluées. Les classes sont
  `guitare`, `saxophone`, `piano` et `autre`. Les mentions mixtes comme
  `piano / synthé` et les passages portant plusieurs instruments distincts
  sont exclus. K-means est évalué avec 4 ou 8 groupes ; le nom de chaque
  groupe est appris par vote majoritaire sur le pli d'entraînement. Une
  régression logistique et une référence « classe majoritaire » sont aussi
  évaluées. Le F1 macro donne le même poids aux quatre classes.

La mesure d'instrument suppose que l'emplacement du solo est connu. Elle ne
mesure pas encore la chaîne complète « détecter le solo puis nommer
l'instrument ».

## Résultats obtenus

Les valeurs ci-dessous sont les moyennes des cinq plis sur les mêmes 14 848
fenêtres de développement. Parmi les 5 699 fenêtres de solo, 5 652 ont une
classe d'instrument exploitable.

| Couche | Tâche | Méthode | Mesure moyenne |
| --- | --- | --- | ---: |
| 6 | Solo | Prévalence (référence AP) | 0,384 |
| 6 | Solo | K-means, 8 groupes (AP) | 0,569 |
| 6 | Solo | CNN temporel du projet (AP) | 0,758 |
| 6 | Instrument | Classe majoritaire (F1 macro) | 0,122 |
| 6 | Instrument | K-means, 8 groupes (F1 macro) | 0,489 |
| 6 | Instrument | Régression logistique (F1 macro) | 0,704 |
| 12 | Solo | K-means, 4 groupes (AP) | 0,412 |
| 12 | Instrument | Régression logistique (F1 macro) | 0,558 |

Le clustering capte une partie du signal musical dans la couche 6, mais reste
moins précis pour les solos que le CNN temporel. Pour nommer l'instrument
soliste, le classifieur supervisé est nettement meilleur que le regroupement
non supervisé. Le modèle d'instrument n'a pas encore été évalué sur les solos
prédits par le détecteur ; sa performance en utilisation réelle sera donc
probablement inférieure à son F1 conditionnel ci-dessus.
