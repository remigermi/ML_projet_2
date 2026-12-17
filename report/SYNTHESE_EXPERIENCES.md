# Synthèse des expériences pour le rapport final

État des expériences au **17 décembre 2026**. Ce document résume les méthodes effectivement exécutées et leurs résultats vérifiés dans les CSV/JSON du dépôt. Le [catalogue des figures](README.md) contient toutes les versions PNG et SVG ; les liens ci-dessous pointent vers les PNG. Les pistes multimodales discutées mais non entraînées sont indiquées séparément.

## 1. Question, données et protocole

L'objectif principal retenu est de **localiser les solos instrumentaux dans les morceaux du Montreux Jazz Festival (MJF)**. Chaque enregistrement est découpé en fenêtres audio de **5 s**, avec un pas de **2,5 s**. Une fenêtre est positive si son centre tombe dans un intervalle de solo annoté. Les 12 couches de MERT donnent chacune **1 536 variables** par fenêtre. Les premiers essais utilisaient également **69 variables acoustiques classiques**, seules ou concaténées à MERT (1 605 variables). [Étiquetage MJF](../data/README_LABELS.md) · [Composition des données](figures/overview/composition_dataset.png)

| Jeu | Morceaux indexés | Fenêtres annotées | Développement | Test conservé |
| --- | ---: | ---: | ---: | ---: |
| MJF | 100 | 17 433 | 85 morceaux, 14 848 fenêtres | 15 morceaux, 2 585 fenêtres |
| JSIR | 265, dont 6 sans étiquette exploitable | 34 066 | 214 morceaux, 28 039 fenêtres | 45 morceaux, 6 027 fenêtres |
| MJF + JSIR | 365, dont 359 avec étiquettes | 51 499 | 299 morceaux, 42 887 fenêtres | 60 morceaux, 8 612 fenêtres |

Les 2 241 fenêtres JSIR non étiquetées sont exclues de l'entraînement et de l'évaluation. Les partitions MJF évitent qu'un morceau apparaisse dans deux parties d'un pli. Dans les expériences combinées, les versions d'un même **standard JSIR** restent dans le même groupe ; les morceaux MJF sont groupés individuellement. L'imputation et la normalisation sont ajustées sur la partie entraînement de chaque pli. Les modèles neuronaux comparés ci-dessous utilisent **20 époques fixes**. [Préparation MJF + JSIR](../training/README_COMBINED_MERT.md)

**Lecture des mesures.** L'**Average Precision (AP, plus haut = mieux)** résume la courbe précision–rappel sans choisir de seuil ; sa référence naïve est la proportion de fenêtres solo dans la population évaluée. Le **F1 (plus haut = mieux)** est calculé après choix d'un seuil et, lorsque précisé, après lissage temporel. Sauf indication contraire, « CV » désigne la **moyenne des cinq AP des plis**, critère de choix des modèles ; l'AP calculée en regroupant toutes les prédictions hors pli peut être différente. Le seuil et le lissage sont choisis sur ces mêmes prédictions hors pli : leur F1 « CV » décrit le réglage choisi, sans être une nouvelle estimation indépendante. Les métriques sont **par fenêtre**, pas une mesure directe de la précision des débuts et fins de solo. Le test MJF a été consulté au fil des expériences : ses chiffres sont **exploratoires** et ne doivent plus servir à choisir un modèle.

Les annotations ont été corrigées après les premiers essais : *Mystic Woman (Part 2)* possède un solo de guitare de **0:00 à 3:51**, tandis que *Catfish Blues* n'a pas de solo dans l'extrait. Les résultats de `training/sklearn_gpu_results/`, `results/local_mert_smoothed/` et `results/local_cv/` sont historiques. Une vérification des prédictions montre notamment **92 fenêtres dont l'étiquette diffère** entre `results/local_cv/` et le jeu MJF actuel. Les comparaisons principales ci-dessous privilégient les expériences réentraînées après la correction. [Historique des étiquettes](../data/README_LABELS.md)

## 2. Modèles supervisés sur MJF seul

### 2.1. Premiers modèles et représentations

Les premiers essais ont comparé les variables classiques, MERT et leur concaténation avec une **régression logistique**, un **RidgeClassifier** et un **GaussianNB**. L'essai initial sur une seule validation avait retenu la régression logistique sur MERT (AP validation **0,7373**, AP test **0,6204**) ; il précède la correction des étiquettes et n'est pas retenu dans le classement final. Un lissage local ultérieur obtenait un F1 test de **0,6363** avec cette famille de modèles. [Ancienne courbe précision–rappel](figures/training__sklearn_gpu_results/precision_rappel.png) · [Effet du lissage initial](figures/results__local_mert_smoothed/effet_lissage.png)

Après correction, une **validation croisée groupée à cinq plis** a comparé 21 combinaisons modèle–variables–réglage :

| Modèle | Meilleures variables | AP moyenne CV | Commentaire |
| --- | --- | ---: | --- |
| Régression logistique | MERT | **0,6358** | Meilleur modèle de cette grille ; AP test 0,6012, F1 test lissé 0,6532. |
| RidgeClassifier | MERT | 0,6319 | Très proche de la logistique en CV. |
| GaussianNB | Classiques | 0,4791 | Nettement moins précis. |

[Classement de la grille linéaire](figures/training__cv_results/classement_modeles.png) · [Scores par pli](figures/training__cv_results/scores_par_pli.png) · [Courbes précision–rappel](figures/training__cv_results/precision_rappel.png) · [Résultats CSV](../training/cv_results/cv_results.csv)

Avec la régression logistique, le meilleur score des **variables classiques seules** est **0,5758 AP CV**, contre **0,6358** pour MERT seul et **0,6334** pour leur concaténation. Ajouter les variables classiques à MERT n'a donc pas apporté de gain dans cette grille.

Les méthodes non linéaires **XGBoost** et **LightGBM** ont ensuite été testées sur les mêmes familles de variables et les mêmes plis : XGBoost sur MERT atteint **0,6006 d'AP CV**, LightGBM sur MERT **0,5972**. XGBoost obtient **0,6495 d'AP test**, mais son AP CV reste inférieure à celle de la régression logistique ; le test, déjà consulté, ne renverse pas le choix fait en CV. [Classement des arbres](figures/training__boosting_cv_results/classement_modeles.png) · [Courbes](figures/training__boosting_cv_results/precision_rappel.png) · [Résultats CSV](../training/boosting_cv_results/cv_results.csv)

Sur les 1 605 variables classiques + MERT, un **MLP** fenêtre par fenêtre et un **CNN temporel** ont donné respectivement **0,6346** et **0,6332 d'AP CV**. Le MLP retenu dans cet essai atteint **0,6207 d'AP test** et **0,6563 de F1 test lissé**. À ce stade, les réseaux ne dépassaient pas clairement la référence linéaire. [Comparaison MLP/CNN](figures/training__neural_cv_results/classement_modeles.png) · [Scores par pli](figures/training__neural_cv_results/scores_par_pli.png)

### 2.2. Douze couches MERT : logistique, MLP et CNN

Une extraction ultérieure de **toutes les couches MERT** a permis de comparer 60 configurations : trois réglages de régression logistique, un MLP et un CNN temporel sur chacune des douze couches, toujours avec cinq plis groupés. Les meilleurs scores par famille sont :

| Modèle | Couche retenue | AP moyenne CV |
| --- | ---: | ---: |
| Régression logistique | 5 | 0,6924 |
| MLP | 6 | 0,7034 |
| CNN temporel | **6** | **0,7578** |

Pour le CNN, les couches 5 (**0,7463**) et 7 (**0,7409**) sont proches de la 6 ; la couche 12 descend à **0,6730**. Le CNN couche 6 obtient **0,7288 d'AP test** et **0,6873 de F1 test lissé**. Cette expérience change la représentation MERT par rapport aux premiers CSV ; l'écart avec les essais de la section 2.1 ne peut pas être attribué au seul choix du modèle. [Comparaison des 12 couches](figures/results__layer_cv_results/comparaison_couches.png) · [Classement modèle–couche](figures/results__layer_cv_results/classement_modeles.png) · [Courbes](figures/results__layer_cv_results/precision_rappel.png) · [Résultats CSV locaux](../results/layer_cv_results/layer_cv_results.csv)

### 2.3. BiGRU sur les douze couches MJF

Un **GRU bidirectionnel (BiGRU)** a été entraîné sur chacune des douze couches, avec les mêmes plis MJF et 20 époques. Il projette les 1 536 variables en 128 dimensions, puis utilise 64 unités récurrentes par direction. La **couche 8** obtient la meilleure AP moyenne CV : **0,7655** ; les couches 5 et 6 atteignent **0,7584** et **0,7526**. Le modèle retenu obtient **0,6189 d'AP test** et **0,6811 de F1 test lissé**. [Comparaison des couches BiGRU](figures/training__mjf_bigru_all_layers_cv_results/comparaison_couches.png) · [Scores par pli](figures/training__mjf_bigru_all_layers_cv_results/scores_par_pli.png) · [Courbes](figures/training__mjf_bigru_all_layers_cv_results/precision_rappel.png) · [Résultats](../training/mjf_bigru_all_layers_cv_results/metrics.json)

Le BiGRU couche 8 dépasse le CNN couche 6 de **0,0077 AP moyenne CV**, un petit écart devant les écarts types des plis (**0,0904** et **0,0816**). Le CNN obtient en revanche la meilleure AP sur le test MJF (**0,7288 contre 0,6189**). Les plis MJF sont les mêmes, mais le CNN a été entraîné sur CUDA et le BiGRU sur CPU. Cette comparaison ne démontre pas une supériorité générale du BiGRU sur MJF. Le choix pour le rapport doit être justifié d'abord par la CV, puis discuté à la lumière de cette instabilité sur le test exploratoire. [Frise d'erreurs CNN](figures/results__layer_cv_results/chronologie_erreurs.png) · [Frise d'erreurs BiGRU](figures/training__mjf_bigru_all_layers_cv_results/chronologie_erreurs.png)

### 2.4. Lissage temporel et analyse des erreurs

Après le seuil choisi sur les prédictions hors pli, le lissage **comble les trous internes de 0 à 2 fenêtres**, puis **supprime les séquences de solo de moins de 1 à 3 fenêtres**. Il est appliqué séparément à chaque morceau et respecte les coupures dues aux fenêtres JSIR non étiquetées. Il ne s'agit pas d'une simple moyenne mobile ni d'une érosion–dilatation générale : ce sont deux règles explicites sur les séries binaires.

| Expérience MJF seule | F1 CV avant | F1 CV après | Figure |
| --- | ---: | ---: | --- |
| Logistique MERT, grille corrigée | 0,6586 | 0,6828 | [Effet du lissage](figures/training__cv_results/effet_lissage.png) |
| XGBoost MERT | 0,6195 | 0,6371 | [Effet du lissage](figures/training__boosting_cv_results/effet_lissage.png) |
| MLP classiques + MERT | 0,6553 | 0,6786 | [Effet du lissage](figures/training__neural_cv_results/effet_lissage.png) |
| CNN couche 6 | 0,7211 | 0,7244 | [Effet du lissage](figures/results__layer_cv_results/effet_lissage.png) |
| BiGRU couche 8 | 0,7341 | 0,7341 | [Effet du lissage](figures/training__mjf_bigru_all_layers_cv_results/effet_lissage.png) |

Le gain du lissage est surtout visible pour les premiers classifieurs ; il devient faible pour les modèles temporels. Le [notebook d'analyse des erreurs](../notebooks/analyse_erreurs_solos.ipynb) et les figures [erreurs par morceau](figures/results__layer_cv_results/erreurs_par_morceau.png) et [chronologie vraie/prédite](figures/results__layer_cv_results/chronologie_erreurs.png) aident à inspecter les faux solos et les solos manqués. Les classements du notebook utilisent séparément **CV** et **test** ; le second reste exploratoire.

### 2.5. Clustering K-means et instrument soliste

Une expérience non supervisée a standardisé les embeddings MERT, appliqué une **PCA à 64 dimensions**, puis testé **K-means avec 2, 4 ou 8 groupes**. Les groupes reçoivent un score de solo selon la proportion de fenêtres positives dans le pli d'entraînement. Pour les instruments, un vote majoritaire associe chaque groupe à `guitare`, `saxophone`, `piano` ou `autre`, uniquement sur les fenêtres de solo dont l'instrument est connu.

| Tâche MJF | Couche 6 | Couche 12 | Référence |
| --- | ---: | ---: | --- |
| Solo, meilleure AP K-means | **0,5690** (8 groupes) | 0,4117 (4 groupes) | Prévalence : 0,3840 ; CNN couche 6 : 0,7578 |
| Instrument, meilleur F1 macro K-means | **0,4895** (8 groupes) | 0,3626 (4 groupes) | Logistique supervisée : 0,7038 couche 6 ; classe majoritaire : 0,1219 |

Le clustering détecte une structure utile dans la couche 6, mais ne remplace pas les modèles supervisés pour localiser les solos ou reconnaître leur instrument. Le F1 instrument est **conditionné à la connaissance du vrai solo**. [Comparaison couche 6](figures/results__clustering_mert_layer6/comparaison_methodes.png) · [Confusions instrumentales](figures/results__clustering_mert_layer6/confusion_instruments.png) · [Comparaison couche 12](figures/results__clustering_mert_layer12/comparaison_methodes.png)

## 3. Expériences MJF + JSIR

JSIR apporte 265 enregistrements avec embeddings MERT sur les douze couches, dont **259 avec fenêtres annotées**. Les expériences combinées utilisent les 1 536 variables MERT de la couche considérée, sans variables classiques JSIR. Cette population a une proportion de solos différente de MJF ; **ne pas comparer directement son AP globale à l'AP MJF seule**. [Composition MJF/JSIR](figures/overview/composition_dataset.png)

### 3.1. Grille multi-modèles partiellement exécutée

La grille prévoyait régression logistique, Ridge, GaussianNB, XGBoost, LightGBM, MLP et CNN temporel sur les douze couches. **Seules les couches 1 à 6 sont complètes** dans les CSV actuels : 13 configurations × 6 couches × 5 plis. La couche 7 n'a que deux plis entièrement calculés ; les couches 8 à 12 et l'évaluation finale de cette grille manquent.

Parmi les configurations complètes, le **CNN couche 6** est premier avec **0,8202 AP moyenne CV**, devant le CNN couche 3 (**0,8170**), le CNN couche 5 (**0,8138**), LightGBM couche 6 (**0,8085**) et XGBoost couche 6 (**0,8083**). L'écart entre CNN couches 6 et 3 est petit au regard de la variabilité entre plis. [Classement partiel](figures/results__combined_mert_cv_results/classement_modeles.png) · [Couches terminées](figures/results__combined_mert_cv_results/comparaison_couches.png) · [Scores par pli](figures/results__combined_mert_cv_results/scores_par_pli.png)

### 3.2. CNN contre BiGRU, couche 6

Une comparaison séparée, sur les **mêmes cinq plis, la même couche 6 et le même entraînement CPU**, donne **0,8200 AP CV au CNN** et **0,8568 au BiGRU**. Le BiGRU retenu obtient **0,9067 AP test** et **0,8467 F1 test lissé** sur les deux sources réunies. Ses AP test séparées sont **0,6728 sur MJF** et **0,9464 sur JSIR** : cette différence entre sources reflète notamment des prévalences et difficultés différentes, pas un gain apporté à MJF par JSIR. [Classement CNN/BiGRU](figures/training__bigru_layer6_cv_results/classement_modeles.png) · [Scores par pli](figures/training__bigru_layer6_cv_results/scores_par_pli.png) · [Courbes par source](figures/training__bigru_layer6_cv_results/precision_rappel.png) · [Résultats](../training/bigru_layer6_cv_results/metrics.json)

Une exploration du BiGRU sur les douze couches **combinées** a été arrêtée après deux couches complètes pour recentrer le calcul sur MJF. La couche 6 atteint **0,8568** et la couche 3 **0,8558 AP CV**. Il n'y a pas de classement fiable des douze couches combinées ni de test final pour cette exploration. [Comparaison partielle](figures/training__bigru_all_layers_cv_results/comparaison_couches.png)

### 3.3. Ablation : JSIR aide-t-il vraiment MJF ?

Pour isoler l'effet de JSIR, le CNN et le BiGRU ont été réentraînés **sur MJF seul**, avec exactement les **mêmes fenêtres MJF de validation**, la même couche 6 et les mêmes cinq plis que leurs références combinées. Les AP ci-dessous portent **uniquement sur MJF** :

| Modèle | Entraînement MJF seul | Entraînement MJF + JSIR | Variation moyenne par pli |
| --- | ---: | ---: | ---: |
| CNN temporel | 0,7702 | 0,7326 | **−0,0375** |
| BiGRU | 0,7399 | 0,7399 | **≈ 0,0000** |

Sur le test des **15 morceaux MJF**, le BiGRU couche 6 passe de **0,6079 AP** (MJF seul) à **0,6728** (MJF + JSIR), soit **+0,0648**. Mais un rééchantillonnage des morceaux donne un intervalle descriptif à 95 % de **−0,105 à +0,173** : le résultat est trop incertain pour conclure à un gain général, d'autant que ce test a déjà été consulté. La moyenne des cinq plis, critère principal, n'indique **aucune amélioration MJF pour le BiGRU** et une dégradation pour le CNN. [Effet de JSIR par pli](figures/training__jsir_transfer_ablation/impact_jsir_sur_mjf.png) · [Résumé chiffré](../training/jsir_transfer_ablation/summary.csv) · [Test et incertitude](../training/jsir_transfer_ablation/test_bootstrap.json)

### 3.4. Modèle conjoint « solo + instrument »

Un **BiGRU multitâche** partage son encodeur et sa sortie binaire « solo ». Deux têtes d'instrument distinctes sont entraînées sur les **vrais solos à instrument connu** : MJF (`guitare`, `saxophone`, `piano`, `autre`) et JSIR (`horn`, `piano`, `bass`, `guitar`, `other`). Les catégories ne sont pas entièrement harmonisées ; ce n'est donc pas un unique classifieur à neuf classes. Les fenêtres sans instrument fiable contribuent encore à la détection binaire. [Méthode détaillée](../training/README_SOLO_INSTRUMENT.md)

| Mesure | BiGRU binaire couche 6 | BiGRU solo + instrument |
| --- | ---: | ---: |
| AP solo moyenne CV | **0,8568** | 0,8498 |
| AP solo test | **0,9067** | 0,8991 |
| F1 solo CV après lissage | **0,8238** | 0,8137 |

Sur les vrais solos annotés, le **F1 macro conditionnel de l'instrument** vaut **0,8545 MJF** et **0,8718 JSIR en CV** ; sur le test, **0,8588** et **0,8409**. Le **F1 macro de bout en bout**, qui inclut la classe « aucun solo » et pénalise les solos manqués ainsi que les faux solos, vaut **0,6850 MJF / 0,7442 JSIR en CV** et **0,6238 / 0,7468 sur le test**. La classe JSIR `other` est difficile : son rappel sur le test est **0,508**. Le score test parfait du saxophone MJF couvre seulement **66 fenêtres d'un seul morceau**, donc ne démontre pas une généralisation. [Confusion MJF CV](figures/training__solo_instrument_cv_results/instruments_mjf_cv.png) · [Confusion JSIR CV](figures/training__solo_instrument_cv_results/instruments_jsir_cv.png) · [Confusion JSIR test](figures/training__solo_instrument_cv_results/instruments_jsir_test.png) · [Courbes solo](figures/training__solo_instrument_cv_results/precision_rappel.png) · [Métriques](../training/solo_instrument_cv_results/metrics.json)

Un **assemblage exploratoire sans nouvel entraînement** a aussi utilisé la sortie solo du BiGRU binaire et la sortie instrument du modèle multitâche, en alignant leurs prédictions hors pli et test. Son F1 macro de bout en bout est **0,6941 MJF / 0,7564 JSIR en CV**, contre **0,6850 / 0,7442** pour le modèle multitâche utilisé seul. Sur le test, l'assemblage donne **0,6528 / 0,7559**. Cette combinaison reste à intégrer dans un pipeline reproductible avant d'en faire le modèle final ; les chiffres proviennent des deux [fichiers de prédictions binaires](../training/bigru_layer6_cv_results/oof_predictions.csv) et [multitâches](../training/solo_instrument_cv_results/oof_predictions.csv).

## 4. Pistes discutées mais non évaluées

- **YOLO + MERT** : associer des indices visuels extraits des vidéos aux embeddings audio a été discuté, mais aucun score d'entraînement multimodal de ce projet n'est disponible. Le [README initial](../readme.md) décrit un plan vidéo plus large (YOLO, CLIP, flux optique) : il ne faut pas le présenter comme une expérience exécutée.
- **Instrument dominant puis un modèle de solo par instrument** : idée discutée, non entraînée. Les annotations MJF donnent l'instrument pendant les solos, pas systématiquement dans les passages sans solo ; elles ne suffisent pas à superviser directement un détecteur d'instrument dominant. Le nombre de morceaux par instrument est aussi limité. Une sortie partagée `pas de solo / solo guitare / solo piano / solo saxophone / solo autre` serait une expérience plus directement testable avec les étiquettes existantes.
- **Séparation de sources audio** : discutée comme possibilité pour mieux isoler le soliste, sans protocole ni résultat mesuré dans ce dépôt.

## 5. Messages à retenir pour le rapport

1. **MJF seul est le critère principal.** Sur les mêmes plis MJF, ajouter JSIR n'améliore pas l'AP moyenne du BiGRU et dégrade celle du CNN. Les excellents scores globaux combinés sont en partie portés par JSIR.
2. **La couche MERT compte.** Sur MJF, le CNN atteint son meilleur score à la couche 6, le BiGRU à la couche 8 ; les écarts entre couches voisines restent modestes au regard de la variation entre plis.
3. **Le contexte temporel aide**, mais le gagnant dépend de la représentation et du jeu évalué. La comparaison CNN/BiGRU combinée favorise nettement le BiGRU, tandis que la comparaison MJF seule est plus serrée et le test exploratoire favorise le CNN.
4. **Les instruments sont reconnaissables sur les vrais solos**, mais le score de bout en bout est plus bas. Une détection binaire solide couplée à une tête instrumentale est une piste pour le produit final.
5. **Ne pas mélanger les protocoles.** Les résultats historiques avant correction, les validations uniques, les plis MJF seuls et les plis combinés répondent à des questions différentes. L'AP test ne doit pas devenir un nouveau critère de sélection.

## 6. Traçabilité et mise à jour

Les résultats versionnés des expériences récentes se trouvent dans `training/*_results/` et `training/jsir_transfer_ablation/`. Les dossiers `results/` contiennent des sorties locales antérieures ou importées de Colab, ignorées par Git ; leurs figures PNG/SVG sont toutefois conservées dans `report/figures/`. Les poids `model.joblib`, les embeddings NPZ et les caches de plis restent locaux. [Catalogue des figures](README.md) · [Actualisation automatique](HOWTO.md)

Après un nouvel entraînement, actualiser les figures avec :

```powershell
.venv\Scripts\python.exe -m report.generate_plots
```

Si une métrique change, **mettre aussi à jour les tableaux et conclusions de ce document** après vérification du jeu, des étiquettes et des plis utilisés.
