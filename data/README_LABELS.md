# Étiquettes des solos

`MJF_Solo_cleaned.csv` contient les intervalles de solo par piste. Le début est
inclus et la fin exclue. Une fenêtre reçoit `label=1` si son centre se trouve
dans un intervalle annoté. `no_solo_tracks.csv` liste les pistes vérifiées sans
solo. `python -m data.label_solos` refuse désormais de générer des étiquettes
si une piste est absente de ces deux sources : une annotation manquante ne doit
pas être interprétée comme une absence de solo. Il refuse aussi les pistes
annotées dont aucun intervalle ne produit de fenêtre positive.

Corrections vérifiées par l'utilisateur :

- `Mystic Woman (Part 2)` : solo de guitare de 0:00 à 3:51 (231 secondes).
- `Catfish Blues` : aucun solo dans l'extrait disponible. Les deux anciens
  intervalles, situés après la fin de l'extrait de 100 secondes, ont été retirés.

Après chaque modification des sources, relancer `python -m data.label_solos`,
puis les entraînements. Les anciens scores ne sont plus comparables si la
stratification des plis change avec les étiquettes.
