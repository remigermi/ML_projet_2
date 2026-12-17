# Figures pour le rapport

Figures PNG et SVG générées depuis les résultats du projet. Les comparaisons entre expériences utilisant des jeux de données différents ne permettent pas d'attribuer un écart au seul modèle.

[Synthèse des expériences et résultats](SYNTHESE_EXPERIENCES.md) · [Mode d'emploi et actualisation](HOWTO.md)

Pour actualiser : `.\.venv\Scripts\python.exe -m report.generate_plots`. Pour surveiller les nouvelles expériences : ajouter `--watch`.

Les courbes « validation croisée » viennent des prédictions hors pli ; les courbes « test » décrivent le modèle retenu et restent exploratoires dans ce projet.

## results/clustering_mert_layer12

- [Comparaison methodes](figures/results__clustering_mert_layer12/comparaison_methodes.png) · [SVG](figures/results__clustering_mert_layer12/comparaison_methodes.svg)
- [Confusion instruments](figures/results__clustering_mert_layer12/confusion_instruments.png) · [SVG](figures/results__clustering_mert_layer12/confusion_instruments.svg)
- [Precision rappel solo](figures/results__clustering_mert_layer12/precision_rappel_solo.png) · [SVG](figures/results__clustering_mert_layer12/precision_rappel_solo.svg)
- [Scores par pli](figures/results__clustering_mert_layer12/scores_par_pli.png) · [SVG](figures/results__clustering_mert_layer12/scores_par_pli.svg)

## results/clustering_mert_layer6

- [Comparaison methodes](figures/results__clustering_mert_layer6/comparaison_methodes.png) · [SVG](figures/results__clustering_mert_layer6/comparaison_methodes.svg)
- [Confusion instruments](figures/results__clustering_mert_layer6/confusion_instruments.png) · [SVG](figures/results__clustering_mert_layer6/confusion_instruments.svg)
- [Precision rappel solo](figures/results__clustering_mert_layer6/precision_rappel_solo.png) · [SVG](figures/results__clustering_mert_layer6/precision_rappel_solo.svg)
- [Scores par pli](figures/results__clustering_mert_layer6/scores_par_pli.png) · [SVG](figures/results__clustering_mert_layer6/scores_par_pli.svg)

## results/combined_mert_cv_results

Expérience en cours : résultats de sélection disponibles, évaluation finale absente.

- [Classement modeles](figures/results__combined_mert_cv_results/classement_modeles.png) · [SVG](figures/results__combined_mert_cv_results/classement_modeles.svg)
- [Comparaison couches](figures/results__combined_mert_cv_results/comparaison_couches.png) · [SVG](figures/results__combined_mert_cv_results/comparaison_couches.svg)
- [Scores par pli](figures/results__combined_mert_cv_results/scores_par_pli.png) · [SVG](figures/results__combined_mert_cv_results/scores_par_pli.svg)

## results/layer_cv_results

- [Chronologie erreurs](figures/results__layer_cv_results/chronologie_erreurs.png) · [SVG](figures/results__layer_cv_results/chronologie_erreurs.svg)
- [Classement modeles](figures/results__layer_cv_results/classement_modeles.png) · [SVG](figures/results__layer_cv_results/classement_modeles.svg)
- [Comparaison couches](figures/results__layer_cv_results/comparaison_couches.png) · [SVG](figures/results__layer_cv_results/comparaison_couches.svg)
- [Effet lissage](figures/results__layer_cv_results/effet_lissage.png) · [SVG](figures/results__layer_cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/results__layer_cv_results/erreurs_par_morceau.png) · [SVG](figures/results__layer_cv_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/results__layer_cv_results/precision_rappel.png) · [SVG](figures/results__layer_cv_results/precision_rappel.svg)
- [Scores par pli](figures/results__layer_cv_results/scores_par_pli.png) · [SVG](figures/results__layer_cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/results__layer_cv_results/erreurs_par_morceau.csv)

## results/local_cv

**Historique : ces résultats utilisent les anciennes étiquettes.**

- [Chronologie erreurs](figures/results__local_cv/chronologie_erreurs.png) · [SVG](figures/results__local_cv/chronologie_erreurs.svg)
- [Classement modeles](figures/results__local_cv/classement_modeles.png) · [SVG](figures/results__local_cv/classement_modeles.svg)
- [Effet lissage](figures/results__local_cv/effet_lissage.png) · [SVG](figures/results__local_cv/effet_lissage.svg)
- [Erreurs par morceau](figures/results__local_cv/erreurs_par_morceau.png) · [SVG](figures/results__local_cv/erreurs_par_morceau.svg)
- [Precision rappel](figures/results__local_cv/precision_rappel.png) · [SVG](figures/results__local_cv/precision_rappel.svg)
- [Scores par pli](figures/results__local_cv/scores_par_pli.png) · [SVG](figures/results__local_cv/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/results__local_cv/erreurs_par_morceau.csv)

## results/local_mert_smoothed

**Historique : ces résultats utilisent les anciennes étiquettes.**

- [Chronologie erreurs](figures/results__local_mert_smoothed/chronologie_erreurs.png) · [SVG](figures/results__local_mert_smoothed/chronologie_erreurs.svg)
- [Classement modeles](figures/results__local_mert_smoothed/classement_modeles.png) · [SVG](figures/results__local_mert_smoothed/classement_modeles.svg)
- [Effet lissage](figures/results__local_mert_smoothed/effet_lissage.png) · [SVG](figures/results__local_mert_smoothed/effet_lissage.svg)
- [Erreurs par morceau](figures/results__local_mert_smoothed/erreurs_par_morceau.png) · [SVG](figures/results__local_mert_smoothed/erreurs_par_morceau.svg)
- [Precision rappel](figures/results__local_mert_smoothed/precision_rappel.png) · [SVG](figures/results__local_mert_smoothed/precision_rappel.svg)
- [Erreurs par morceau, noms complets](figures/results__local_mert_smoothed/erreurs_par_morceau.csv)

## training/bigru_all_layers_cv_results

Expérience en cours : résultats de sélection disponibles, évaluation finale absente.

- [Classement modeles](figures/training__bigru_all_layers_cv_results/classement_modeles.png) · [SVG](figures/training__bigru_all_layers_cv_results/classement_modeles.svg)
- [Comparaison couches](figures/training__bigru_all_layers_cv_results/comparaison_couches.png) · [SVG](figures/training__bigru_all_layers_cv_results/comparaison_couches.svg)
- [Scores par pli](figures/training__bigru_all_layers_cv_results/scores_par_pli.png) · [SVG](figures/training__bigru_all_layers_cv_results/scores_par_pli.svg)

## training/bigru_layer6_cv_results

- [Chronologie erreurs jsir](figures/training__bigru_layer6_cv_results/chronologie_erreurs_jsir.png) · [SVG](figures/training__bigru_layer6_cv_results/chronologie_erreurs_jsir.svg)
- [Chronologie erreurs mjf](figures/training__bigru_layer6_cv_results/chronologie_erreurs_mjf.png) · [SVG](figures/training__bigru_layer6_cv_results/chronologie_erreurs_mjf.svg)
- [Classement modeles](figures/training__bigru_layer6_cv_results/classement_modeles.png) · [SVG](figures/training__bigru_layer6_cv_results/classement_modeles.svg)
- [Effet lissage](figures/training__bigru_layer6_cv_results/effet_lissage.png) · [SVG](figures/training__bigru_layer6_cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/training__bigru_layer6_cv_results/erreurs_par_morceau.png) · [SVG](figures/training__bigru_layer6_cv_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/training__bigru_layer6_cv_results/precision_rappel.png) · [SVG](figures/training__bigru_layer6_cv_results/precision_rappel.svg)
- [Scores par pli](figures/training__bigru_layer6_cv_results/scores_par_pli.png) · [SVG](figures/training__bigru_layer6_cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/training__bigru_layer6_cv_results/erreurs_par_morceau.csv)

## training/boosting_cv_results

- [Chronologie erreurs](figures/training__boosting_cv_results/chronologie_erreurs.png) · [SVG](figures/training__boosting_cv_results/chronologie_erreurs.svg)
- [Classement modeles](figures/training__boosting_cv_results/classement_modeles.png) · [SVG](figures/training__boosting_cv_results/classement_modeles.svg)
- [Effet lissage](figures/training__boosting_cv_results/effet_lissage.png) · [SVG](figures/training__boosting_cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/training__boosting_cv_results/erreurs_par_morceau.png) · [SVG](figures/training__boosting_cv_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/training__boosting_cv_results/precision_rappel.png) · [SVG](figures/training__boosting_cv_results/precision_rappel.svg)
- [Scores par pli](figures/training__boosting_cv_results/scores_par_pli.png) · [SVG](figures/training__boosting_cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/training__boosting_cv_results/erreurs_par_morceau.csv)

## training/cv_results

- [Chronologie erreurs](figures/training__cv_results/chronologie_erreurs.png) · [SVG](figures/training__cv_results/chronologie_erreurs.svg)
- [Classement modeles](figures/training__cv_results/classement_modeles.png) · [SVG](figures/training__cv_results/classement_modeles.svg)
- [Effet lissage](figures/training__cv_results/effet_lissage.png) · [SVG](figures/training__cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/training__cv_results/erreurs_par_morceau.png) · [SVG](figures/training__cv_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/training__cv_results/precision_rappel.png) · [SVG](figures/training__cv_results/precision_rappel.svg)
- [Scores par pli](figures/training__cv_results/scores_par_pli.png) · [SVG](figures/training__cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/training__cv_results/erreurs_par_morceau.csv)

## training/jsir_transfer_ablation

- [Impact jsir sur mjf](figures/training__jsir_transfer_ablation/impact_jsir_sur_mjf.png) · [SVG](figures/training__jsir_transfer_ablation/impact_jsir_sur_mjf.svg)

## training/mjf_bigru_all_layers_cv_results

- [Chronologie erreurs](figures/training__mjf_bigru_all_layers_cv_results/chronologie_erreurs.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/chronologie_erreurs.svg)
- [Classement modeles](figures/training__mjf_bigru_all_layers_cv_results/classement_modeles.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/classement_modeles.svg)
- [Comparaison couches](figures/training__mjf_bigru_all_layers_cv_results/comparaison_couches.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/comparaison_couches.svg)
- [Effet lissage](figures/training__mjf_bigru_all_layers_cv_results/effet_lissage.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/training__mjf_bigru_all_layers_cv_results/erreurs_par_morceau.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/training__mjf_bigru_all_layers_cv_results/precision_rappel.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/precision_rappel.svg)
- [Scores par pli](figures/training__mjf_bigru_all_layers_cv_results/scores_par_pli.png) · [SVG](figures/training__mjf_bigru_all_layers_cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/training__mjf_bigru_all_layers_cv_results/erreurs_par_morceau.csv)

## training/neural_cv_results

- [Chronologie erreurs](figures/training__neural_cv_results/chronologie_erreurs.png) · [SVG](figures/training__neural_cv_results/chronologie_erreurs.svg)
- [Classement modeles](figures/training__neural_cv_results/classement_modeles.png) · [SVG](figures/training__neural_cv_results/classement_modeles.svg)
- [Effet lissage](figures/training__neural_cv_results/effet_lissage.png) · [SVG](figures/training__neural_cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/training__neural_cv_results/erreurs_par_morceau.png) · [SVG](figures/training__neural_cv_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/training__neural_cv_results/precision_rappel.png) · [SVG](figures/training__neural_cv_results/precision_rappel.svg)
- [Scores par pli](figures/training__neural_cv_results/scores_par_pli.png) · [SVG](figures/training__neural_cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/training__neural_cv_results/erreurs_par_morceau.csv)

## training/sklearn_gpu_results

**Historique : ces résultats utilisent les anciennes étiquettes.**

- [Chronologie erreurs](figures/training__sklearn_gpu_results/chronologie_erreurs.png) · [SVG](figures/training__sklearn_gpu_results/chronologie_erreurs.svg)
- [Classement modeles](figures/training__sklearn_gpu_results/classement_modeles.png) · [SVG](figures/training__sklearn_gpu_results/classement_modeles.svg)
- [Erreurs par morceau](figures/training__sklearn_gpu_results/erreurs_par_morceau.png) · [SVG](figures/training__sklearn_gpu_results/erreurs_par_morceau.svg)
- [Precision rappel](figures/training__sklearn_gpu_results/precision_rappel.png) · [SVG](figures/training__sklearn_gpu_results/precision_rappel.svg)
- [Erreurs par morceau, noms complets](figures/training__sklearn_gpu_results/erreurs_par_morceau.csv)

## training/solo_instrument_cv_results

- [Chronologie erreurs jsir](figures/training__solo_instrument_cv_results/chronologie_erreurs_jsir.png) · [SVG](figures/training__solo_instrument_cv_results/chronologie_erreurs_jsir.svg)
- [Chronologie erreurs mjf](figures/training__solo_instrument_cv_results/chronologie_erreurs_mjf.png) · [SVG](figures/training__solo_instrument_cv_results/chronologie_erreurs_mjf.svg)
- [Classement modeles](figures/training__solo_instrument_cv_results/classement_modeles.png) · [SVG](figures/training__solo_instrument_cv_results/classement_modeles.svg)
- [Effet lissage](figures/training__solo_instrument_cv_results/effet_lissage.png) · [SVG](figures/training__solo_instrument_cv_results/effet_lissage.svg)
- [Erreurs par morceau](figures/training__solo_instrument_cv_results/erreurs_par_morceau.png) · [SVG](figures/training__solo_instrument_cv_results/erreurs_par_morceau.svg)
- [Instruments jsir cv](figures/training__solo_instrument_cv_results/instruments_jsir_cv.png) · [SVG](figures/training__solo_instrument_cv_results/instruments_jsir_cv.svg)
- [Instruments jsir test](figures/training__solo_instrument_cv_results/instruments_jsir_test.png) · [SVG](figures/training__solo_instrument_cv_results/instruments_jsir_test.svg)
- [Instruments mjf cv](figures/training__solo_instrument_cv_results/instruments_mjf_cv.png) · [SVG](figures/training__solo_instrument_cv_results/instruments_mjf_cv.svg)
- [Instruments mjf test](figures/training__solo_instrument_cv_results/instruments_mjf_test.png) · [SVG](figures/training__solo_instrument_cv_results/instruments_mjf_test.svg)
- [Precision rappel](figures/training__solo_instrument_cv_results/precision_rappel.png) · [SVG](figures/training__solo_instrument_cv_results/precision_rappel.svg)
- [Scores par pli](figures/training__solo_instrument_cv_results/scores_par_pli.png) · [SVG](figures/training__solo_instrument_cv_results/scores_par_pli.svg)
- [Erreurs par morceau, noms complets](figures/training__solo_instrument_cv_results/erreurs_par_morceau.csv)

## Composition du dataset

- [MJF et JSIR](figures/overview/composition_dataset.png) · [SVG](figures/overview/composition_dataset.svg)
