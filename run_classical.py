import json
import joblib
import numpy as np
import pandas as pd
from data.prepare_data import *
from pathlib import Path

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    confusion_matrix
)

from models.classical import get_models


PARAM_GRIDS = {

    "LogisticRegression": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "SVM_linear": {
        "model__C": [0.01, 0.1, 1, 10]
    },

    "SVM_RBF": {
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", 0.01, 0.1]
    },

    "RandomForest": {
        "model__n_estimators": [300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5]
    },

    "ExtraTrees": {
        "model__n_estimators": [300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", 0.5]
    }
}

def tune_model(
    model,
    param_grid,
    X_train,
    y_train,
    groups,
    n_splits=4,
    random_state=0
):
    """
    Recherche les meilleurs hyperparamètres avec
    une validation croisée groupée par morceau.

    Le score utilisé est l'Average Precision (PR-AUC).
    """

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
        error_score="raise"
    )

    search.fit(
        X_train,
        y_train,
        groups=groups
    )

    print("\nMeilleurs paramètres :")
    print(search.best_params_)

    print(
        "Meilleure PR-AUC moyenne en CV :",
        round(search.best_score_, 3)
    )

    return search.best_estimator_, search.best_params_, search.best_score_



def smooth_predictions(
    predictions,
    meta,
    max_gap_windows=0,
    min_run_windows=1
):
    """
    Postprocessing par morceau.

    1. Comble les petits intervalles négatifs entre deux
       séquences positives.
    2. Supprime les séquences positives trop courtes.
    """

    predictions = np.asarray(predictions).copy()

    result = predictions.copy()

    # Traiter chaque morceau indépendamment
    for _, indices in meta.groupby("track").groups.items():

        indices = np.asarray(list(indices))

        # Ordonner les fenêtres temporellement
        order = np.argsort(
            meta.loc[indices, "start_time"].to_numpy()
        )

        indices = indices[order]

        p = predictions[indices].copy()

        # --------------------------------
        # 1. Combler les petits trous
        # --------------------------------

        if max_gap_windows > 0:

            i = 0

            while i < len(p):

                if p[i] == 0:

                    start = i

                    while i < len(p) and p[i] == 0:
                        i += 1

                    gap_length = i - start

                    # Trou entouré de deux séquences positives
                    if (
                        start > 0
                        and i < len(p)
                        and p[start - 1] == 1
                        and p[i] == 1
                        and gap_length <= max_gap_windows
                    ):
                        p[start:i] = 1

                else:
                    i += 1

        # --------------------------------
        # 2. Supprimer les séquences courtes
        # --------------------------------

        i = 0

        while i < len(p):

            if p[i] == 1:

                start = i

                while i < len(p) and p[i] == 1:
                    i += 1

                run_length = i - start

                if run_length < min_run_windows:
                    p[start:i] = 0

            else:
                i += 1

        result[indices] = p

    return result


def tune_threshold_and_postprocessing(
    y_val,
    probabilities,
    meta_val
):
    """
    Optimise conjointement le seuil de classification
    et les paramètres du postprocessing sur la validation.
    """

    thresholds = np.linspace(0.05, 0.95, 37)

    gap_values = [0, 1, 2]
    min_run_values = [1, 2, 3]

    best_score = -1
    best_params = None
    best_predictions = None

    for threshold in thresholds:

        raw_predictions = (
            probabilities >= threshold
        ).astype(int)

        for max_gap in gap_values:

            for min_run in min_run_values:

                predictions = smooth_predictions(
                    raw_predictions,
                    meta_val,
                    max_gap_windows=max_gap,
                    min_run_windows=min_run
                )

                score = f1_score(
                    y_val,
                    predictions,
                    zero_division=0
                )

                if score > best_score:

                    best_score = score

                    best_params = {
                        "threshold": float(threshold),
                        "max_gap_windows": max_gap,
                        "min_run_windows": min_run
                    }

                    best_predictions = predictions.copy()

    return best_params, best_score, best_predictions



def calculate_metrics(y_true, predictions, probabilities):

    return {
        "F1": float(f1_score(
            y_true, predictions, zero_division=0
        )),
        "Precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),
        "Recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),
        "PR_AUC": float(average_precision_score(
            y_true, probabilities
        )),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist()
    }


def run_experiment(
    df,
    feature_columns,
    experiment_name,
    model_name,
    split_path="data/split.json",
    results_dir="results",
    n_splits=4,
    random_state=0
):
    """
    Exécute une expérience complète :
    - recherche d'hyperparamètres par CV groupée ;
    - entraînement ;
    - choix du seuil et du postprocessing sur validation ;
    - évaluation finale sur test ;
    - sauvegarde des résultats.
    """

    print("\n" + "=" * 60)
    print(f"Expérience : {experiment_name}")
    print(f"Modèle : {model_name}")
    print("=" * 60)

    # ------------------------------------------------
    # 1. Charger le split existant
    # ------------------------------------------------

    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    # ------------------------------------------------
    # 2. Préparer les données
    # ------------------------------------------------

    data = prepare_classical_data(
        df,
        split,
        feature_columns
    )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    meta_train = data["meta_train"]
    meta_val = data["meta_val"]
    meta_test = data["meta_test"]

    # Les groupes sont les identifiants des morceaux
    groups_train = meta_train["track"].to_numpy()

    # Vérifications
    if len(np.unique(y_train)) < 2:
        raise ValueError("Le train ne contient pas les deux classes.")

    if len(np.unique(y_val)) < 2:
        raise ValueError("La validation ne contient pas les deux classes.")

    # ------------------------------------------------
    # 3. Recherche des hyperparamètres
    # ------------------------------------------------

    all_models = get_models()

    model = all_models[model_name]

    best_model, best_params, cv_score = tune_model(
        model=model,
        param_grid=PARAM_GRIDS[model_name],
        X_train=X_train,
        y_train=y_train,
        groups=groups_train,
        n_splits=n_splits,
        random_state=random_state
    )

    # ------------------------------------------------
    # 4. Prédictions sur validation
    # ------------------------------------------------

    val_probabilities = best_model.predict_proba(X_val)[:, 1]
    post_cv_results = cross_validate_postprocessing(
        y=y_val,
        probabilities=val_probabilities,
        meta=meta_val,
        n_splits=3
    )
    # ------------------------------------------------
    # 5. Choix du seuil et du postprocessing
    # ------------------------------------------------

    post_params, val_f1, val_predictions = (
        tune_threshold_and_postprocessing(
            y_val,
            val_probabilities,
            meta_val
        )
    )

    threshold = post_params["threshold"]

    print("\nParamètres de postprocessing :")
    print(post_params)

    print("Validation F1 après postprocessing :", round(val_f1, 3))

    # ------------------------------------------------
    # 6. Evaluation finale sur test
    # ------------------------------------------------

    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_raw_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    test_predictions = smooth_predictions(
        test_raw_predictions,
        meta_test,
        max_gap_windows=post_params["max_gap_windows"],
        min_run_windows=post_params["min_run_windows"]
    )

    val_raw_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    val_metrics = calculate_metrics(
        y_val,
        val_predictions,
        val_probabilities
    )

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
        test_probabilities
    )

    # Métriques avant postprocessing, pour comparaison
    test_raw_metrics = calculate_metrics(
        y_test,
        test_raw_predictions,
        test_probabilities
    )

    # ------------------------------------------------
    # 7. Sauvegarder les résultats
    # ------------------------------------------------

    model_dir = (
        Path(results_dir)
        / experiment_name
        / model_name
    )

    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        model_dir / "model.joblib"
    )

    # Prédictions validation
    val_output = meta_val.copy()

    val_output["y_true"] = y_val
    val_output["probability"] = val_probabilities
    val_output["y_pred_raw"] = val_raw_predictions
    val_output["y_pred"] = val_predictions

    val_output.to_csv(
        model_dir / "validation_predictions.csv",
        index=False
    )

    # Prédictions test
    test_output = meta_test.copy()

    test_output["y_true"] = y_test
    test_output["probability"] = test_probabilities
    test_output["y_pred_raw"] = test_raw_predictions
    test_output["y_pred"] = test_predictions

    test_output.to_csv(
        model_dir / "test_predictions.csv",
        index=False
    )

    # Métriques
    results = {
        "experiment": experiment_name,
        "model": model_name,
        "best_params": best_params,
        "cv_PR_AUC": float(cv_score),
        "postprocessing": post_params,
        "postprocessing_cv": post_cv_results,
        "validation": val_metrics,
        "test_before_postprocessing": test_raw_metrics,
        "test_after_postprocessing": test_metrics
    }

    with open(
        model_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nRésultats :")
    print("CV PR-AUC :", round(cv_score, 3))
    print("Validation F1 :", round(val_metrics["F1"], 3))
    print("Test F1 avant postprocessing :", round(test_raw_metrics["F1"], 3))
    print("Test F1 après postprocessing :", round(test_metrics["F1"], 3))

    return results



def run_experiments(
    df,
    experiments,
    models,
    split_path="data/split.json",
    results_dir="results"
):
    """
    Lance plusieurs expériences et plusieurs modèles.

    experiments :
        dictionnaire {nom_experience: liste_caracteristiques}

    models :
        liste des modèles à entraîner
    """

    all_results = []

    for experiment_name, feature_columns in experiments.items():

        for model_name in models:

            result = run_experiment(
                df=df,
                feature_columns=feature_columns,
                experiment_name=experiment_name,
                model_name=model_name,
                split_path=split_path,
                results_dir=results_dir
            )

            all_results.append({
                "experiment": experiment_name,
                "model": model_name,
                "cv_PR_AUC": result["cv_PR_AUC"],
                "validation_F1": result["validation"]["F1"],
                "test_F1": result["test_after_postprocessing"]["F1"],
                "test_PR_AUC": result["test_after_postprocessing"]["PR_AUC"]
            })

    summary_df = pd.DataFrame(all_results)

    Path(results_dir).mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(
        Path(results_dir) / "comparison_all.csv",
        index=False
    )

    return summary_df



def cross_validate_postprocessing(
    y,
    probabilities,
    meta,
    n_splits=3,
    random_state=0
):
    """
    Evalue la stabilité du choix du seuil et du postprocessing
    avec une CV groupée par morceau.

    Les probabilités sont déjà calculées par le modèle.
    """

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    groups = meta["track"].to_numpy()

    scores = []
    selected_params = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(probabilities, y, groups)
    ):

        print(f"\nPostprocessing CV - Fold {fold + 1}")

        # Partie utilisée pour choisir les paramètres
        y_fit = y[train_idx]
        prob_fit = probabilities[train_idx]
        meta_fit = meta.iloc[train_idx].reset_index(drop=True)

        # Partie utilisée pour évaluer les paramètres
        y_test_fold = y[test_idx]
        prob_test_fold = probabilities[test_idx]
        meta_test_fold = meta.iloc[test_idx].reset_index(drop=True)

        # Choisir les paramètres sur la partie fit
        params, _, _ = tune_threshold_and_postprocessing(
            y_fit,
            prob_fit,
            meta_fit
        )

        # Appliquer ces paramètres sur la partie test du fold
        raw_predictions = (
            prob_test_fold >= params["threshold"]
        ).astype(int)

        predictions = smooth_predictions(
            raw_predictions,
            meta_test_fold,
            max_gap_windows=params["max_gap_windows"],
            min_run_windows=params["min_run_windows"]
        )

        score = f1_score(
            y_test_fold,
            predictions,
            zero_division=0
        )

        scores.append(score)
        selected_params.append(params)

        print("Paramètres :", params)
        print("F1 :", round(score, 3))

    print("\nRésultat de la CV du postprocessing")
    print("F1 moyen :", round(np.mean(scores), 3))
    print("F1 écart-type :", round(np.std(scores), 3))

    return {
        "fold_scores": scores,
        "mean_F1": float(np.mean(scores)),
        "std_F1": float(np.std(scores)),
        "selected_params": selected_params
    }