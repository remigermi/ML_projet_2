# Détection et Localisation Multimodale de Solos Musicaux en Concert Live

Ce projet vise à détecter automatiquement les instants de début et de fin (`tc_in`, `tc_out`) des solos instrumentaux dans des enregistrements de concerts live du **Montreux Jazz Festival (MJF)**, à identifier l'instrument soliste, et à évaluer **dans quelle mesure l'information vidéo améliore la localisation temporelle et la classification par rapport à l'audio seul**.

---

## Table des Matières

1. [Diagnostic et Structure du Dataset](#1-diagnostic-et-structure-du-dataset)
2. [Architecture du Dépôt](#2-architecture-du-dépôt)
3. [Installation](#3-installation)
4. [Méthodologie Complète](#4-méthodologie-complète)
5. [Feuille de Route (Sprint de 3 Semaines)](#5-feuille-de-route-sprint-de-3-semaines)
6. [Protocole d&#39;Évaluation et Métriques](#6-protocole-dévaluation-et-métriques)
7. [Analyse d&#39;Erreurs et Étude d&#39;Ablation](#7-analyse-derreurs-et-étude-dablation)
8. [Exécution Rapide](#8-exécution-rapide)

---

## 1. Diagnostic et Structure du Dataset

L'analyse exploratoire du fichier d'annotations `MJF_Solo_Indexed_by_ Maguette_Diouf.csv` met en évidence les caractéristiques suivantes :

| Caractéristique               | Détail / Valeur                                                                                                                                       |
| :----------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Volumétrie globale**  | **210 segments de solos** répartis sur **99 paires vidéo/audio** (`.mp4` / `.wav`) issues de **88 concerts** (1972–2024)      |
| **Densité par extrait** | De **1 à 7 solos** par morceau (moyenne : **2,12**, médiane : **2**) — aucun chevauchement intra-vidéo                           |
| **Durées des solos**    | Total : **274,4 min (~4,57 h)** · Médiane : **57,0 s** · Moyenne : **78,4 s** · Min : **7,0 s** · Max : **542,0 s** |
| **Format des timecodes** | `HH:MM:SS:FF` à la seconde près (`FF = 00` sur l'intégralité du fichier)                                                                       |

### Regroupement des 23 libellés bruts en 5 macro-classes

Pour éviter la dispersion sur des classes trop rares tout en conservant la finesse musicale, les 23 libellés de `recording_instrument` sont regroupés en **5 macro-classes** :

| Macro-classe              | Nombre de segments | Libellés bruts inclus                                                                                                                                                                               |
| :------------------------ | :----------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`guitar`**      |    **68**    | *guitare électrique* (65), *guitare* (2), *guitare folk* (1)                                                                                                                                  |
| **`winds_brass`** |    **59**    | *saxophone* (34), *trompette* (10), *flûte traversière* (4), *trombone* (3), *clarinette* (2), *saxophone soprano* (2), *harmonica* (2), *bugle* (1), *saxophone; trompette* (1) |
| **`keyboards`**   |    **44**    | *piano* (32), *synthé* (7), *piano / synthé* (3), *orgue* (1), *clavier* (1)                                                                                                             |
| **`bass`**        |    **18**    | *basse* (11), *contrebasse* (7)                                                                                                                                                                  |
| **`drums_perc`**  |    **17**    | *batterie* (13), *percussions* (3), *congas* (1)                                                                                                                                               |

### Points d'attention et cas particuliers à traiter

1. **Absence de solos vocaux purs (`vocals`) :** Bien que l'énoncé mentionne la voix, le CSV ne contient aucun solo vocal en tant que classe cible (la voix n'apparaît que ponctuellement en accompagnement dans `recording_comment`, ex. *"voix au dessus quelques fois"*). Les **4 segments de `violon`** sont trop peu nombreux pour constituer une classe dédiée et sont écartés ou regroupés en `other`.
2. **Annotations couvrant toute la vidéo :** 4 lignes (*Blues No. 3*, *Drum Solo*, *Sakura Sakura*) correspondent à des morceaux entiers (`00:00:00:00` jusqu'à la fin). Leur durée exacte doit être extraite directement depuis les métadonnées des fichiers `.wav`/`.mp4` (`ffprobe` ou `soundfile`).
3. **Indices sur l'intérêt et les pièges de la vidéo :** Les commentaires manuels soulignent l'importance du cadrage caméra en concert live (ex. *"gros plan video sur piano"*, *"image focus sur la flute"*, *"beaucoup de focus sur guitare"*), mais aussi ses limites (ex. *"applaudissement tout le long, pas de focus sur le piano"*).

---

## 2. Architecture du Dépôt

```text
mjf-solo-detection/
├── data/
│   ├── raw/                  # Fichiers .mp4, .wav et MJF_Solo_Indexed_by_ Maguette_Diouf.csv
│   ├── processed/            # CSV nettoyé, splits train/val/test, matrices cibles (.npy)
│   └── features/             # Embeddings audio et vidéo pré-extraits (.npy)
├── src/
│   ├── prepare_data.py       # Nettoyage, conversion timecodes, mapping classes, split stratifié
│   ├── extract_audio.py      # Extraction d'embeddings musicaux (MERT-v1-95M) + descripteurs acoustiques
│   ├── extract_video.py      # Extraction cadrage (YOLOv8) + visuel/mouvement (CLIP / Optical Flow)
│   ├── models.py             # Réseaux séquentiels (BiGRU / TCN) et modules de fusion multimodale
│   ├── train.py              # Boucle d'entraînement, pondération des classes et checkpoints
│   └── evaluate.py           # Post-traitement (conversion en timecodes) et calcul F1 / mAP@tIoU
├── notebooks/
│   └── error_analysis.ipynb  # Visualisation des timelines et étude d'ablation Audio vs Vidéo
├── checkpoints/              # Poids des meilleurs modèles sauvegardés (.pt)
├── results/                  # Tables de métriques, timecodes prédits (.csv) et figures
├── requirements.txt
└── README.md
```

---

## 3. Installation

```bash
python -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate
pip install torch torchaudio transformers ultralytics opencv-python-headless soundfile librosa pandas numpy scikit-learn matplotlib tqdm
```

---

## 4. Méthodologie Complète

### Étape A : Préparation des données et prévention des fuites (*Data Leakage*)

* **Conversion des timecodes :** Transformation de `HH:MM:SS:FF` en secondes flottantes (`tc_in_sec`, `tc_out_sec`).
* **Découpage par concert (`recording_key`) :** Les ensembles **Train (70 %)**, **Validation (15 %)** et **Test (15 %)** sont construits via `StratifiedGroupKFold` en groupant par `recording_key` (88 concerts). Un même concert n'apparaît jamais simultanément en entraînement et en évaluation afin d'empêcher le modèle de mémoriser l'acoustique d'une salle ou le décor scénique.
* **Discrétisation temporelle :** Chaque morceau est découpé sur une grille régulière de pas **$\Delta t = 0.5\text{ s}$** (2 trames par seconde). La vérité terrain d'un morceau de $T$ trames est encodée sous forme d'une matrice binaire $Y \in \{0, 1\}^{T \times C}$ ($C = 5$ classes ; une ligne nulle correspond à un segment hors-solo).

### Étape B : Extraction des représentations (Encodeurs pré-entraînés figés)

Pour garantir un entraînement rapide et reproductible dans le délai imparti, les encodeurs lourds sont figés et exécutés **une seule fois** pour sauvegarder les séquences de features en `.npy` :

1. **Modalité Audio (`extract_audio.py`) :**

   * **Représentation principale :** Extraction d'embeddings musicaux par fenêtre glissante de **$2.0\text{ s}$** (pas de **$0.5\text{ s}$**) via **MERT-v1-95M** (modèle de fondation pré-entraîné sur la musique).
   * **Descripteurs acoustiques complémentaires (optionnel) :** Énergie RMS par bande spectrale et densité d'attaques (*onset strength* via `librosa`) pour renforcer la détection des solos percussifs et de basse.
2. **Modalité Vidéo (`extract_video.py`) :**

   * Échantillonnage synchronisé à **2 fps** (1 frame toutes les **$0.5\text{ s}$**, calé sur la grille audio).
   * **Descripteurs de cadrage caméra (YOLOv8n) :**
     * *Ratio de gros plan :* aire relative de la plus grande boîte englobante `person` détectée dans l'image (un cadrage serré sur un musicien est un indicateur fort de solo).
     * *Densité scénique :* nombre total de personnes détectées (distinction entre gros plan sur soliste et plan large sur l'ensemble du groupe).
   * **Descripteurs visuels et moteurs :**
     * Embeddings sémantiques par frame via **CLIP (ViT-B/32)** (capture la présence visuelle de l'instrument à l'image : guitare, clavier, cuivres, batterie).
     * Norme moyenne du flux optique dense (**OpenCV Farneback**) à l'intérieur de la boîte du musicien principal (capture l'intensité gestuelle, particulièrement discriminante pour la batterie, le piano et la guitare).

### Étape C : Modélisation séquentielle et fusion multimodale (`models.py`)

Un réseau séquentiel léger (**BiGRU à 2 couches** ou **TCN** — *Temporal Convolutional Network*) modélise le contexte temporel avant et après chaque instant $t$ pour prédire les probabilités $\hat{P} \in [0, 1]^{T \times C}$.

* **Fonction de perte :** `BCEWithLogitsLoss` avec pondération positive (`pos_weight`) calculée sur le jeu d'entraînement pour compenser le déséquilibre entre classes fréquentes (`guitar`, `winds_brass`) et minoritaires (`bass`, `drums_perc`), ainsi que la proportion de trames hors-solo.
* **Architectures comparées :**
  1. **Audio seul (Baseline)** : séquence d'embeddings MERT $\rightarrow$ BiGRU $\rightarrow$ classification par pas de $0.5\text{ s}$.
  2. **Vidéo seule** : séquence de features YOLO + CLIP/Optical Flow $\rightarrow$ BiGRU $\rightarrow$ classification par pas de $0.5\text{ s}$.
  3. **Multimodal — Fusion tardive (*Late Fusion*)** : combinaison linéaire des probabilités issues des deux modèles unimodaux :
     $$
     \hat{P}_{\text{multi}} = \alpha \hat{P}_{\text{audio}} + (1 - \alpha) \hat{P}_{\text{video}}, \quad \alpha \in [0, 1] \text{ optimisé sur la validation}
     $$
  4. **Multimodal — Fusion intermédiaire (*Feature Fusion*)** : projection linéaire des vecteurs audio et vidéo vers une dimension latente commune ($d = 128$), normalisation (`LayerNorm`), concaténation, puis passage dans le BiGRU partagé.

### Étape D : Post-traitement — Conversion des probabilités en timecodes (`evaluate.py`)

Pour transformer les courbes de probabilités trame par trame en paires d'intervalles propres `[tc_in, tc_out]` :

1. **Lissage temporel :** Application d'un filtre médian sur **3 à 5 trames** ($1.5\text{ s}$ à $2.5\text{ s}$) afin d'éliminer les micro-oscillations isolées.
2. **Seuillage par hystérésis :** Déclenchement du début d'un solo lorsque $\hat{P}_{t,c} > \theta_{\text{high}}$ (ex. $0.55$) et maintien tant que $\hat{P}_{t,c} > \theta_{\text{low}}$ (ex. $0.35$). Ce double seuil évite de fragmenter un même solo lors d'une courte pause musicale.
3. **Filtrage morphologique :**
   * Fusion de deux segments du même instrument séparés par un silence inférieur à **$2.0\text{ s}$**.
   * Suppression de toute détection de durée inférieure à **$4.0\text{ s}$** (le solo le plus court du dataset dure $7.0\text{ s}$).

---

## 5. Feuille de Route (Sprint de 3 Semaines)

### Semaine 1 : Préparation des Données & Baseline Audio

* **Jours 1–2 — Nettoyage & Split sans fuite (`prepare_data.py`) :**
  * Convertir les timecodes en secondes, résoudre les 4 entrées *"Vidéo entière"* via la durée réelle des fichiers audio/vidéo, et mapper les 23 libellés vers les 5 macro-classes.
  * Générer le split **Train (70 %) / Val (15 %) / Test (15 %)** groupé par `recording_key` et construire les matrices cibles $Y \in \{0, 1\}^{T \times 5}$ au pas de $0.5\text{ s}$.
* **Jours 3–4 — Extraction des features Audio (`extract_audio.py`) :**
  * Extraire et sauvegarder en `.npy` les séquences d'embeddings **MERT-v1-95M** pour les 99 fichiers `.wav`.
* **Jours 5–7 — Baseline Audio & Métriques (`train.py`, `evaluate.py`) :**
  * Entraîner le modèle **Audio seul** (BiGRU), implémenter le post-traitement par hystérésis et valider le calcul automatisé de **F1-score** et **mAP @ tIoU**.

### Semaine 2 : Extraction Vidéo Légère & Étude d'Ablation Multimodale

* **Jours 8–10 — Extraction des features Vidéo à 2 fps (`extract_video.py`) :**
  * Extraire à $0.5\text{ s}$ d'intervalle les métriques de cadrage **YOLOv8n** (taille relative de la plus grande boîte `person`, nombre de personnes) et les features visuelles/motrices (**CLIP ViT-B/32** + flux optique).
* **Jours 11–14 — Entraînement Comparatif (`models.py`, `train.py`) :**
  * Entraîner sur exactement le même split les modèles **Vidéo seule**, **Fusion tardive** et **Fusion intermédiaire**.
  * Optimiser les hyperparamètres de post-traitement ($\theta_{\text{high}}$, $\theta_{\text{low}}$, $\alpha$) exclusivement sur l'ensemble de validation.

### Semaine 3 : Analyse d'Erreurs, Visualisations & Rapport Final

* **Jours 15–17 — Quantification de l'apport vidéo (`error_analysis.ipynb`) :**
  * Comparer les performances **par macro-classe d'instrument** pour déterminer quels instruments bénéficient le plus du signal vidéo.
  * Comparer l'erreur moyenne de bordure (en secondes) sur `tc_in` et `tc_out` entre l'audio seul et le multimodal.
  * Documenter 2 études de cas illustrées : un cas où la vidéo corrige une erreur audio (gros plan caméra sur le soliste) et un cas où elle dégrade la prédiction (plan sur le public ou sur le chanteur).
* **Jours 18–21 — Finalisation du Livrable :**
  * Générer les figures de timelines comparatives (vérité terrain vs courbes de probabilité Audio et Audio+Vidéo) et rédiger le rapport final.

---

## 6. Protocole d'Évaluation et Métriques

Les modèles sont évalués sur le jeu de test tenu à l'écart selon deux axes complémentaires :

1. **Évaluation au niveau trame (pas de $0.5\text{ s}$) :**
   * **F1-score par classe** et **F1-score macro** (mesure la qualité de reconnaissance de l'instrument à chaque instant).
2. **Évaluation au niveau segment (localisation des timecodes) :**
   * **tIoU (*temporal Intersection over Union*)** entre chaque segment prédit $[t_{\text{in}}, t_{\text{out}}]$ et la vérité terrain $[g_{\text{in}}, g_{\text{out}}]$ :
     $$
     \text{tIoU} = \frac{\max(0, \min(t_{\text{out}}, g_{\text{out}}) - \max(t_{\text{in}}, g_{\text{in}}))}{\max(t_{\text{out}}, g_{\text{out}}) - \min(t_{\text{in}}, g_{\text{in}})}
     $$
   * **mAP @ tIoU** aux seuils **$0.3$** (détection souple), **$0.5$** (standard) et **$0.7$** (localisation stricte).
   * **MAE de bordure (en secondes) :** erreur absolue moyenne sur le début ($|t_{\text{in}} - g_{\text{in}}|$) et la fin ($|t_{\text{out}} - g_{\text{out}}|$) pour les solos correctement appariés ($\text{tIoU} \ge 0.5$).

| Configuration                                 | F1 Macro (Trame) | mAP @ tIoU=0.3 | mAP @ tIoU=0.5 | mAP @ tIoU=0.7 | MAE bordure (s) |
| :-------------------------------------------- | :--------------: | :------------: | :------------: | :------------: | :-------------: |
| **Audio seul** (BiGRU + MERT)           |        —        |       —       |       —       |       —       |       —       |
| **Vidéo seule** (BiGRU + YOLO/CLIP)    |        —        |       —       |       —       |       —       |       —       |
| **Multimodal — Fusion tardive**        |        —        |       —       |       —       |       —       |       —       |
| **Multimodal — Fusion intermédiaire** |        —        |       —       |       —       |       —       |       —       |

---

## 7. Analyse d'Erreurs et Étude d'Ablation

Pour répondre précisément à la problématique *"dans quelle mesure l'information vidéo aide-t-elle ?"*, l'analyse finale s'articule autour de trois questions :

1. **Gain par famille d'instruments :** La vidéo améliore-t-elle davantage les instruments harmoniques/mélodiques souvent noyés dans le mix (`guitar`, `keyboards`) que les instruments à forte signature transitoire (`drums_perc`) ?
2. **Précision des frontières temporelles (`tc_in` / `tc_out`) :** Le changement de plan caméra (coupure vers un gros plan sur le soliste) précède-t-il ou suit-il le début musical réel du solo ?
3. **Limites de la réalisation live :** Quantification des faux positifs générés par la vidéo lorsque le réalisateur filme un musicien qui n'est pas en train de jouer en solo (plan de coupe sur le batteur, réaction d'un musicien ou plan sur le public).

---

## 8. Exécution Rapide

```bash
# 1. Nettoyer les annotations et générer les splits Train / Val / Test
python src/prepare_data.py \
  --csv "data/raw/MJF_Solo_Indexed_by_ Maguette_Diouf.csv" \
  --media_dir data/raw/ \
  --out data/processed/

# 2. Extraire les features audio (MERT) et vidéo (YOLO + CLIP) une seule fois
python src/extract_audio.py --splits data/processed/splits.csv --out data/features/audio/
python src/extract_video.py --splits data/processed/splits.csv --out data/features/video/

# 3. Entraîner les modèles unimodaux et multimodaux
python src/train.py --modality audio --epochs 30
python src/train.py --modality video --epochs 30
python src/train.py --modality multimodal --fusion intermediate --epochs 30

# 4. Évaluer sur le jeu de test et exporter les timecodes prédits
python src/evaluate.py --checkpoint checkpoints/multimodal_best.pt --split test --out results/predictions.csv
```
