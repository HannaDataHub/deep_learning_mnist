## 4.3 Analyse qualitative — matrices de confusion

La Figure 8 compare les matrices de confusion moyennées sur cinq seeds : la meilleure baseline supervisée (RandAugment `rich`, 9,25 ± 2,02 % d'erreur) et UDA avec le schedule TSA logarithmique (3,66 ± 0,49 %). Les lignes sont normalisées ; chaque case indique le pourcentage d'images de la classe réelle attribuées à la classe prédite.

La baseline confond surtout les chiffres 5 et 3 : 6,6 % des 5 sont prédits comme des 3. Les chiffres 2 sont également parfois confondus avec des 8 (5,3 %) ou des 3 (4,8 %). Avec UDA, ces confusions diminuent ; les erreurs les plus visibles concernent les 7 prédits comme des 3 (2,4 %) ou des 2 (2,3 %), ainsi que les 4 prédits comme des 9 (2,3 %). Les matrices montrent donc moins de confusion pour UDA sur ces exemples, tout en conservant quelques erreurs entre chiffres de forme proche.

**Figure 8 — Matrices de confusion de la meilleure baseline supervisée et d'UDA (% par ligne, moyenne sur cinq seeds).**

![Figure 8 — Matrices de confusion](figures/figure8_matrices_confusion.png)

La figure est produite à partir des matrices finales déjà enregistrées dans les JSON avec : `python -m src.plot_confusions --root results`.
