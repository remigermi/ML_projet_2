"""Refresh report figures from completed and in-progress experiment folders.

Run ``python -m report.generate_plots`` once, or add ``--watch`` to discover
new result folders and update figures while experiments are running.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report/figures"
INDEX = ROOT / "report/README.md"
COLORS = ["#245A81", "#E68A2E", "#2B8C75", "#A34D69", "#8172B3", "#73983C", "#B36A36", "#666666"]
SKIP_PARTS = {"cache", "layer_cache", "__pycache__"}
INPUT_NAMES = {
    "cv_results.csv", "layer_cv_results.csv", "cv_fold_results.csv", "layer_fold_results.csv",
    "validation_results.csv", "oof_predictions.csv", "test_predictions.csv", "metrics.json",
    "smoothing_cv.csv", "smoothing_validation.csv", "summary.csv", "fold_metrics.csv",
    "oof_solo.csv", "oof_instrument.csv", "fold_results.csv", "test_summary.csv", "solo_cluster_profiles.csv",
    "instrument_cluster_profiles.csv", "run.json", "manifest.json", "labels.csv", "tracks.csv",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
    "axes.labelsize": 10, "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.2,
})


def discover(extra_dirs: tuple[Path, ...] = ()) -> list[tuple[Path, str]]:
    folders: set[Path] = set()
    for base in (ROOT / "training", ROOT / "results", *extra_dirs):
        if not base.is_dir():
            continue
        if base in extra_dirs:
            folders.add(base.resolve())
        for pattern in ("cv_results.csv", "layer_cv_results.csv", "validation_results.csv",
                        "summary.csv", "metrics.json"):
            folders.update(path.parent.resolve() for path in base.rglob(pattern))
    found = []
    for folder in sorted(folders):
        if any(part in SKIP_PARTS or "smoke" in part.lower() or "synthetic" in part.lower()
               for part in folder.parts):
            continue
        names = {path.name for path in folder.iterdir() if path.is_file()}
        kind = "clustering" if "summary.csv" in names and "fold_metrics.csv" in names else "classification"
        if kind == "classification" and not names & {"cv_results.csv", "layer_cv_results.csv",
                                                         "validation_results.csv", "test_predictions.csv"}:
            continue
        found.append((folder, kind))
    return found


def slug_for(folder: Path) -> str:
    try:
        relative = folder.relative_to(ROOT).parts
        value = "__".join(relative)
    except ValueError:
        value = "external__" + folder.name
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)


def fingerprint(folder: Path) -> str:
    code = Path(__file__).stat()
    pieces = [f"generator:{code.st_size}:{code.st_mtime_ns}"]
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name in INPUT_NAMES:
            stat = path.stat()
            pieces.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(pieces)


def read_csv(folder: Path, name: str) -> pd.DataFrame | None:
    path = folder / name
    return pd.read_csv(path) if path.is_file() else None


def read_json(folder: Path, name: str) -> dict:
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save_figure(fig: plt.Figure, directory: Path, name: str) -> list[str]:
    fig.tight_layout(pad=1.3)
    files = []
    for suffix, dpi in (("png", 190), ("svg", 130)):
        path = directory / f"{name}.{suffix}"
        temporary = path.with_suffix(path.suffix + ".tmp")
        fig.savefig(temporary, format=suffix, dpi=dpi, bbox_inches="tight")
        os.replace(temporary, path)
        files.append(path.name)
    plt.close(fig)
    return files


def candidate_label(row: pd.Series) -> str:
    parts = [str(row["model"])]
    if "layer" in row and pd.notna(row["layer"]):
        parts.append(f"couche {int(row['layer'])}")
    if "feature_set" in row and pd.notna(row["feature_set"]):
        parts.append(str(row["feature_set"]))
    if "parameter" in row and pd.notna(row["parameter"]):
        parts.append(f"réglage {float(row['parameter']):g}")
    return " · ".join(parts)


def rank_table(folder: Path) -> tuple[pd.DataFrame | None, str]:
    for name, score in (("cv_results.csv", "mean_fold_average_precision"),
                        ("layer_cv_results.csv", "mean_fold_average_precision"),
                        ("validation_results.csv", "val_average_precision")):
        frame = read_csv(folder, name)
        if frame is not None and score in frame:
            frame = frame.dropna(subset=[score]).copy()
            if frame.empty:
                continue
            frame["candidate"] = frame.apply(candidate_label, axis=1)
            return frame, score
    return None, ""


def plot_ranking(folder: Path, out: Path, outputs: list[str]) -> None:
    table, metric = rank_table(folder)
    if table is None or table.empty:
        return
    ranked = table.sort_values(metric, ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.43 * len(ranked) + 1.8)))
    error = (ranked["std_fold_average_precision"].fillna(0).to_numpy()
             if "std_fold_average_precision" in ranked else None)
    ax.barh(ranked.candidate, ranked[metric], xerr=error, color=COLORS[0], alpha=0.88,
            error_kw={"capsize": 3, "elinewidth": 1})
    ax.set_xlim(0, min(1, max(0.7, float((ranked[metric] + (0 if error is None else error)).max()) + 0.07)))
    ax.set_xlabel("Average Precision (plus haut = mieux)")
    ax.set_title("Meilleures configurations en validation croisée" if metric.startswith("mean")
                 else "Meilleures configurations sur une validation unique")
    ax.grid(axis="x")
    outputs.extend(save_figure(fig, out, "classement_modeles"))


def plot_folds(folder: Path, out: Path, outputs: list[str]) -> None:
    table, _ = rank_table(folder)
    folds = read_csv(folder, "cv_fold_results.csv")
    if folds is None:
        folds = read_csv(folder, "layer_fold_results.csv")
    if table is None or folds is None or "val_average_precision" not in folds:
        return
    folds = folds.copy()
    folds["candidate"] = folds.apply(candidate_label, axis=1)
    # Neural CV rows omit a parameter; the labels still match exactly.
    candidates = table.sort_values("mean_fold_average_precision", ascending=False).candidate.drop_duplicates().head(5)
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    for index, label in enumerate(candidates):
        group = folds.loc[folds.candidate == label].sort_values("fold")
        if not group.empty:
            ax.plot(group.fold, group.val_average_precision, marker="o", linewidth=2,
                    color=COLORS[index % len(COLORS)], label=label)
    ax.set_xticks(sorted(folds.fold.dropna().unique()))
    ax.set_ylim(0, 1)
    ax.set_xlabel("Pli de validation croisée")
    ax.set_ylabel("Average Precision")
    ax.set_title("Variabilité des meilleurs modèles entre plis")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=8)
    outputs.extend(save_figure(fig, out, "scores_par_pli"))


def plot_layers(folder: Path, out: Path, outputs: list[str]) -> None:
    table, metric = rank_table(folder)
    if table is None or "layer" not in table or table.layer.nunique() < 2:
        return
    best = table.sort_values(metric, ascending=False).drop_duplicates(["layer", "model"])
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for index, (model, group) in enumerate(best.groupby("model", sort=True)):
        group = group.sort_values("layer")
        color = COLORS[index % len(COLORS)]
        ax.plot(group.layer, group[metric], marker="o", linewidth=1.9, color=color, label=model)
        if "std_fold_average_precision" in group:
            ax.fill_between(group.layer, group[metric] - group.std_fold_average_precision,
                            group[metric] + group.std_fold_average_precision, color=color, alpha=0.10)
    ax.set_xticks(range(1, 13))
    ax.set_xlim(0.7, 12.3)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Couche MERT")
    ax.set_ylabel("Average Precision moyenne ± écart type des plis")
    ax.set_title("Effet de la couche MERT par modèle")
    ax.grid(axis="y")
    ax.legend(ncol=2, fontsize=9)
    outputs.extend(save_figure(fig, out, "comparaison_couches"))


def pr_lines(ax: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    groups = [("Tous", frame)]
    if "source" in frame and frame.source.nunique() > 1:
        groups += [(str(source).upper(), group) for source, group in frame.groupby("source")]
    for index, (name, group) in enumerate(groups):
        labels = group.label.to_numpy(dtype=np.int8)
        scores = group.score.to_numpy(dtype=np.float64)
        if set(labels) != {0, 1} or not np.isfinite(scores).all():
            continue
        precision, recall, _ = precision_recall_curve(labels, scores)
        sample = np.linspace(0, len(precision) - 1, min(1500, len(precision)), dtype=int)
        ap = average_precision_score(labels, scores)
        ax.plot(recall[sample], precision[sample], color=COLORS[index], linewidth=1.8,
                label=f"{name} : AP {ap:.3f} (n={len(group):,})")
        ax.axhline(labels.mean(), color=COLORS[index], linestyle=":", alpha=0.55)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Précision")
    ax.set_title(title)
    ax.grid()
    ax.legend(fontsize=8, loc="lower left")


def plot_pr(folder: Path, out: Path, outputs: list[str]) -> None:
    pairs = [("Validation croisée hors pli", read_csv(folder, "oof_predictions.csv")),
             ("Test (exploratoire)", read_csv(folder, "test_predictions.csv"))]
    pairs = [(name, frame) for name, frame in pairs
             if frame is not None and {"label", "score"}.issubset(frame)]
    if not pairs:
        return
    fig, axes = plt.subplots(1, len(pairs), figsize=(7.1 * len(pairs), 5.4), squeeze=False)
    for ax, (name, frame) in zip(axes[0], pairs):
        pr_lines(ax, frame, name)
    fig.suptitle("Détection des solos : précision–rappel", fontsize=14)
    outputs.extend(save_figure(fig, out, "precision_rappel"))


def jsir_names() -> dict[str, str]:
    path = ROOT / "JSIR/metadata.json"
    if not path.is_file():
        return {}
    return {f"jsir::{entry['yt_id']}": f"{entry['standard']} — {entry['artist']}"
            for entry in json.loads(path.read_text(encoding="utf-8"))}


def display_track(track: str, names: dict[str, str], maximum: int = 55) -> str:
    label = names.get(track, track.removeprefix("mjf::"))
    return label if len(label) <= maximum else label[:maximum - 1] + "…"


def plot_errors(folder: Path, out: Path, outputs: list[str]) -> None:
    frame = read_csv(folder, "test_predictions.csv")
    if frame is None or not {"track", "label", "prediction", "start_time", "end_time"}.issubset(frame):
        return
    frame = frame.copy()
    frame["false_positive"] = ((frame.label == 0) & (frame.prediction == 1)).astype(int)
    frame["false_negative"] = ((frame.label == 1) & (frame.prediction == 0)).astype(int)
    grouped = frame.groupby("track", sort=False).agg(
        windows=("label", "size"), false_positive=("false_positive", "sum"),
        false_negative=("false_negative", "sum"),
    ).reset_index()
    grouped["errors"] = grouped.false_positive + grouped.false_negative
    grouped["error_rate"] = grouped.errors / grouped.windows
    if "source" in frame:
        grouped["source"] = grouped.track.map(frame.drop_duplicates("track").set_index("track").source)
    grouped = grouped.sort_values(["errors", "error_rate"], ascending=False)
    grouped.to_csv(out / "erreurs_par_morceau.csv", index=False)
    multiple_sources = "source" in grouped and grouped.source.nunique() > 1
    if multiple_sources:
        top = pd.concat([group.head(6) for _, group in grouped.groupby("source", sort=True)])
        top = top.sort_values("errors").iloc[::-1]
    else:
        top = grouped.head(12).iloc[::-1]
    names = jsir_names()
    fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.49 * len(top) + 1.5)))
    labels = [f"{str(row.source).upper()} · {display_track(str(row.track), names, 48)}"
              if multiple_sources else display_track(str(row.track), names)
              for row in top.itertuples(index=False)]
    ax.barh(labels, top.false_positive, color=COLORS[1], label="Faux solos")
    ax.barh(labels, top.false_negative, left=top.false_positive, color=COLORS[0],
            label="Solos manqués")
    ax.set_xlabel("Fenêtres mal classées sur le test")
    ax.set_title("Morceaux avec le plus d'erreurs" + (" par source" if multiple_sources else ""))
    ax.grid(axis="x")
    ax.legend()
    outputs.extend(save_figure(fig, out, "erreurs_par_morceau"))
    examples = ([(str(source), group.iloc[0].track) for source, group in grouped.groupby("source")]
                if multiple_sources else [("", grouped.iloc[0].track)])
    for source, track in examples:
        piece = frame.loc[frame.track == track].sort_values("start_time")
        centers = (piece.start_time.to_numpy() + piece.end_time.to_numpy()) / 120
        true = piece.label.to_numpy(dtype=int)
        predicted = piece.prediction.to_numpy(dtype=int)
        fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.5), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1.3]})
        axes[0].step(centers, true, where="mid", linewidth=2.2, color=COLORS[2], label="Solo annoté")
        axes[0].step(centers, predicted + 0.08, where="mid", linewidth=1.8,
                     color=COLORS[3], alpha=0.85, label="Solo prédit")
        axes[0].set_yticks([0, 1], ["Non", "Oui"])
        axes[0].set_ylim(-0.15, 1.25)
        axes[0].legend(loc="upper right")
        axes[0].grid(axis="x")
        if "score" in piece:
            axes[1].plot(centers, piece.score, color=COLORS[0], linewidth=1.3, label="Score de solo")
            threshold = read_json(folder, "metrics.json").get("threshold")
            if threshold is not None:
                axes[1].axhline(threshold, color=COLORS[1], linestyle="--",
                                label=f"Seuil {threshold:.3f}")
            axes[1].legend(loc="upper right")
        wrong = true != predicted
        if wrong.any():
            axes[1].scatter(centers[wrong], np.asarray(piece.score)[wrong] if "score" in piece else
                            np.zeros(wrong.sum()), s=10, color=COLORS[3], zorder=4)
        axes[1].set_xlabel("Temps dans le morceau (minutes)")
        axes[1].set_ylabel("Score")
        axes[1].grid(axis="y")
        fig.suptitle("Exemple de morceau difficile : " + display_track(str(track), names, 85))
        suffix = f"_{source}" if multiple_sources else ""
        outputs.extend(save_figure(fig, out, "chronologie_erreurs" + suffix))


def plot_smoothing(folder: Path, out: Path, outputs: list[str]) -> None:
    frame = read_csv(folder, "smoothing_cv.csv")
    if frame is None:
        frame = read_csv(folder, "smoothing_validation.csv")
    if frame is None or not {"max_gap_windows", "min_run_windows", "validation_f1"}.issubset(frame):
        return
    matrix = frame.pivot(index="min_run_windows", columns="max_gap_windows", values="validation_f1")
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    image = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=max(0, matrix.min().min() - 0.01),
                      vmax=min(1, matrix.max().max() + 0.01))
    ax.set_xticks(np.arange(len(matrix.columns)), matrix.columns)
    ax.set_yticks(np.arange(len(matrix.index)), matrix.index)
    ax.set_xlabel("Trous comblés (fenêtres)")
    ax.set_ylabel("Durée minimale d'un solo (fenêtres)")
    ax.set_title("F1 après lissage, choisi en validation")
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.3f}", ha="center", va="center",
                    color="white" if matrix.iloc[i, j] > (matrix.max().max() + matrix.min().min()) / 2 else "#203040")
    fig.colorbar(image, ax=ax, label="F1")
    outputs.extend(save_figure(fig, out, "effet_lissage"))


def plot_instrument_confusions(folder: Path, out: Path, outputs: list[str]) -> None:
    metrics = read_json(folder, "metrics.json")
    classes_by_source = metrics.get("instrument_classes", {})
    if not classes_by_source:
        return
    for split, filename in (("cv", "oof_predictions.csv"), ("test", "test_predictions.csv")):
        frame = read_csv(folder, filename)
        if frame is None or not {"source", "instrument_true", "instrument_prediction"}.issubset(frame):
            continue
        for source, classes in classes_by_source.items():
            subset = frame.loc[frame.source.eq(source) & frame.instrument_true.notna()].copy()
            if subset.empty:
                continue
            names = list(classes) + ["aucun solo"]
            predicted = subset.instrument_prediction.fillna("").replace("", "aucun solo")
            matrix = confusion_matrix(subset.instrument_true, predicted, labels=names)
            matrix = matrix[:len(classes), :]
            row_totals = matrix.sum(axis=1, keepdims=True)
            normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float),
                                   where=row_totals > 0)
            fig, ax = plt.subplots(figsize=(8.5, 5.5))
            image = ax.imshow(normalized, vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
            ax.set_yticks(range(len(classes)), classes)
            ax.set_xlabel("Instrument prédit")
            ax.set_ylabel("Instrument annoté")
            ax.set_title(f"{source.upper()} : instruments des solos ({split.upper()})")
            for row in range(len(classes)):
                for col in range(len(names)):
                    ax.text(col, row, f"{normalized[row, col]:.0%}", ha="center", va="center",
                            color="white" if normalized[row, col] > 0.5 else "#203040", fontsize=8)
            fig.colorbar(image, ax=ax, label="Part des fenêtres annotées")
            outputs.extend(save_figure(fig, out, f"instruments_{source}_{split}"))


def plot_transfer_ablation(folder: Path, out: Path, outputs: list[str]) -> None:
    folds = read_csv(folder, "fold_results.csv")
    required = {"model", "fold", "mjf_only_ap", "combined_ap", "delta_ap"}
    if folds is None or not required.issubset(folds.columns):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for index, (model, group) in enumerate(folds.groupby("model", sort=True)):
        group = group.sort_values("fold")
        color = COLORS[index % len(COLORS)]
        axes[0].plot(group.fold, group.mjf_only_ap, marker="o", color=color,
                     label=f"{model} : MJF seul")
        axes[0].plot(group.fold, group.combined_ap, marker="s", linestyle="--",
                     color=color, label=f"{model} : MJF + JSIR")
        axes[1].plot(group.fold, group.delta_ap, marker="o", color=color,
                     label=f"{model} ({group.delta_ap.mean():+.3f})")
    axes[0].set_title("AP sur les morceaux MJF de validation")
    axes[0].set_ylabel("Average Precision")
    axes[0].set_ylim(0, 1)
    axes[1].set_title("Effet de l'ajout de JSIR")
    axes[1].set_ylabel("AP combiné moins AP MJF seul")
    axes[1].axhline(0, color="#666666", linewidth=1, linestyle=":")
    for ax in axes:
        ax.set_xticks(sorted(folds.fold.unique()))
        ax.set_xlabel("Pli MJF")
        ax.grid(axis="y")
        ax.legend(fontsize=8)
    outputs.extend(save_figure(fig, out, "impact_jsir_sur_mjf"))


def plot_classification(folder: Path, out: Path) -> list[str]:
    outputs: list[str] = []
    for plot in (plot_ranking, plot_folds, plot_layers, plot_pr, plot_errors, plot_smoothing,
                 plot_instrument_confusions, plot_transfer_ablation):
        plot(folder, out, outputs)
    return outputs


def plot_clustering(folder: Path, out: Path) -> list[str]:
    outputs: list[str] = []
    summary = read_csv(folder, "summary.csv")
    if summary is None or not {"task", "method"}.issubset(summary):
        return outputs
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    for ax, task, metric, title in zip(
        axes, ("solo", "instrument"), ("average_precision", "macro_f1"),
        ("Détection de solo", "Instrument soliste"),
    ):
        data = summary.loc[(summary.task == task) & summary[metric].notna()].sort_values(metric)
        ax.barh(data.method, data[metric], color=COLORS[0] if task == "solo" else COLORS[2])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Average Precision" if task == "solo" else "F1 macro")
        ax.set_title(title)
        ax.grid(axis="x")
    fig.suptitle("Clustering et références supervisées")
    outputs.extend(save_figure(fig, out, "comparaison_methodes"))
    folds = read_csv(folder, "fold_metrics.csv")
    if folds is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, task, metric, title in zip(
            axes, ("solo", "instrument"), ("average_precision", "macro_f1"),
            ("Solo : AP par pli", "Instrument : F1 macro par pli"),
        ):
            data = folds.loc[(folds.task == task) & folds[metric].notna()]
            for index, (method, group) in enumerate(data.groupby("method")):
                group = group.sort_values("fold")
                ax.plot(group.fold, group[metric], marker="o", color=COLORS[index % len(COLORS)],
                        label=method)
            ax.set_xticks(sorted(data.fold.unique()))
            ax.set_ylim(0, 1)
            ax.set_xlabel("Pli")
            ax.set_title(title)
            ax.grid(axis="y")
            ax.legend(fontsize=8)
        outputs.extend(save_figure(fig, out, "scores_par_pli"))
    solo = read_csv(folder, "oof_solo.csv")
    if solo is not None and "label" in solo:
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        labels = solo.label.to_numpy(dtype=np.int8)
        for index, column in enumerate(("k2_score", "k4_score", "k8_score")):
            if column not in solo:
                continue
            scores = solo[column].to_numpy(dtype=np.float64)
            if not np.isfinite(scores).all():
                continue
            precision, recall, _ = precision_recall_curve(labels, scores)
            ax.plot(recall, precision, color=COLORS[index], linewidth=1.7,
                    label=f"{column.split('_')[0]} : AP {average_precision_score(labels, scores):.3f}")
        ax.axhline(labels.mean(), color="#777777", linestyle="--",
                   label=f"Prévalence {labels.mean():.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Rappel")
        ax.set_ylabel("Précision")
        ax.set_title("Clustering solo : précision–rappel hors pli")
        ax.legend()
        ax.grid()
        outputs.extend(save_figure(fig, out, "precision_rappel_solo"))
    instruments = read_csv(folder, "oof_instrument.csv")
    if instruments is not None and "instrument" in instruments:
        classes = [value for value in ("guitare", "saxophone", "piano", "autre")
                   if value in set(instruments.instrument)]
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
        for ax, column, title in zip(axes, ("k8_prediction", "logistic_prediction"),
                                     ("K-means, 8 groupes", "Régression logistique")):
            if column not in instruments:
                continue
            matrix = confusion_matrix(instruments.instrument, instruments[column], labels=classes)
            normalised = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
            ax.imshow(normalised, vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
            ax.set_yticks(range(len(classes)), classes)
            ax.set_xlabel("Prédit")
            ax.set_ylabel("Annoté")
            ax.set_title(title)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, f"{normalised[i, j]:.2f}", ha="center", va="center",
                            color="white" if normalised[i, j] > 0.5 else "#203040")
        fig.suptitle("Confusions entre instruments solistes")
        outputs.extend(save_figure(fig, out, "confusion_instruments"))
    return outputs


def plot_dataset(out: Path) -> list[str]:
    path = ROOT / "data/combined_mert/manifest.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = [name for name in ("mjf", "jsir") if name in data.get("windows", {})]
    if not sources:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.5))
    counts = [data["labeled_windows"][name] for name in sources]
    solo = [data["solo_windows"][name] / data["labeled_windows"][name] for name in sources]
    axes[0].bar([name.upper() for name in sources], counts, color=COLORS[:len(sources)])
    axes[0].set_ylabel("Fenêtres étiquetées")
    axes[0].set_title("Taille du dataset")
    axes[0].grid(axis="y")
    axes[1].bar([name.upper() for name in sources], solo, color=COLORS[:len(sources)])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Part des fenêtres solo")
    axes[1].set_title("Prévalence des solos")
    axes[1].grid(axis="y")
    fig.suptitle("Deux sources aux distributions différentes")
    return save_figure(fig, out, "composition_dataset")


def write_if_changed(path: Path, content: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def refresh_report(output: Path = OUTPUT, extra_dirs: tuple[Path, ...] = (), force: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / ".manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    current = {}
    for folder, kind in discover(extra_dirs):
        slug = slug_for(folder)
        destination = output / slug
        if not destination.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Unsafe plot directory: {destination}")
        signature = fingerprint(folder)
        old = previous.get(slug, {})
        if not force and old.get("fingerprint") == signature and all(
            (destination / name).is_file() for name in old.get("files", [])
        ):
            current[slug] = old
            continue
        destination.mkdir(exist_ok=True)
        for file in destination.iterdir():
            if file.is_file() and file.suffix in {".png", ".svg", ".csv"}:
                file.unlink()
        try:
            files = plot_clustering(folder, destination) if kind == "clustering" else plot_classification(folder, destination)
        except Exception as exc:
            print(f"Skipping incomplete experiment {folder}: {type(exc).__name__}: {exc}", flush=True)
            continue
        if (destination / "erreurs_par_morceau.csv").is_file():
            files.append("erreurs_par_morceau.csv")
        current[slug] = {"source": str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
                         "kind": kind, "fingerprint": signature, "files": files}
        print(f"Updated {slug}: {len(files)} files", flush=True)
    dataset_dir = output / "overview"
    dataset_dir.mkdir(exist_ok=True)
    dataset_signature = fingerprint(ROOT / "data/combined_mert") if (ROOT / "data/combined_mert").is_dir() else ""
    if dataset_signature and (force or previous.get("overview", {}).get("fingerprint") != dataset_signature):
        files = plot_dataset(dataset_dir)
        current["overview"] = {"source": "data/combined_mert/manifest.json", "kind": "dataset",
                               "fingerprint": dataset_signature, "files": files}
    elif "overview" in previous:
        current["overview"] = previous["overview"]
    lines = ["# Figures pour le rapport", "",
             "Figures PNG et SVG générées depuis les résultats du projet. Les comparaisons entre expériences utilisant des jeux de données différents ne permettent pas d'attribuer un écart au seul modèle.", "",
             "[Synthèse des expériences et résultats](SYNTHESE_EXPERIENCES.md) · [Mode d'emploi et actualisation](HOWTO.md)", "",
             "Pour actualiser : `.\\.venv\\Scripts\\python.exe -m report.generate_plots`. Pour surveiller les nouvelles expériences : ajouter `--watch`.", "",
             "Les courbes « validation croisée » viennent des prédictions hors pli ; les courbes « test » décrivent le modèle retenu et restent exploratoires dans ce projet.", ""]
    for slug, entry in sorted(current.items()):
        if slug == "overview":
            continue
        source = entry["source"].replace("\\", "/")
        lines.extend([f"## {source}", ""])
        if source in {"training/sklearn_gpu_results", "results/local_mert_smoothed", "results/local_cv"}:
            lines.extend(["**Historique : ces résultats utilisent les anciennes étiquettes.**", ""])
        has_final_evaluation = any((ROOT / source / name).is_file() for name in ("metrics.json", "test_summary.csv"))
        if not has_final_evaluation and entry["kind"] != "clustering":
            lines.extend(["Expérience en cours : résultats de sélection disponibles, évaluation finale absente.", ""])
        names = {name[:-4] for name in entry["files"] if name.endswith(".png")}
        for stem in sorted(names):
            pretty = stem.replace("_", " ").capitalize()
            lines.append(f"- [{pretty}](figures/{slug}/{stem}.png) · [SVG](figures/{slug}/{stem}.svg)")
        if "erreurs_par_morceau.csv" in entry["files"]:
            lines.append(f"- [Erreurs par morceau, noms complets](figures/{slug}/erreurs_par_morceau.csv)")
        lines.append("")
    if "overview" in current:
        lines.extend(["## Composition du dataset", "",
                      "- [MJF et JSIR](figures/overview/composition_dataset.png) · [SVG](figures/overview/composition_dataset.svg)", ""])
    write_if_changed(INDEX, "\n".join(lines))
    write_if_changed(manifest_path, json.dumps(current, ensure_ascii=False, indent=2) + "\n")
    return current


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh when outputs change")
    parser.add_argument("--interval", type=int, default=30, help="Watch interval in seconds")
    parser.add_argument("--force", action="store_true", help="Regenerate unchanged figures")
    parser.add_argument("--extra-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("--interval must be at least 5 seconds")
    extra = tuple(path.resolve() for path in args.extra_dir)
    while True:
        refresh_report(extra_dirs=extra, force=args.force)
        if not args.watch:
            break
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
