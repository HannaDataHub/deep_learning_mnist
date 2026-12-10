# Suivi de mon travail — P1

Je m'occupe des données, du modèle et des baselines. Ce journal résume ce que j'ai fait et où retrouver les résultats.

| Étape | Action et résultat |
|---|---|
| 0 — Tests | Environnement installé ; 5 tests réussis. |
| 0 — Données | MNIST chargé : 60 000 images d'entraînement et 10 000 de test. Split seed 0 vérifié : 100 images étiquetées (10 par chiffre) et 59 900 non étiquetées, reproductible et sans chevauchement. |
| 0 — Modèle | `SmallCNN` vérifié : 10 scores par image et 56 714 paramètres entraînables. |
| 1 — Baselines | Sans augmentation : **30,87 ± 2,77 %** ; augmentation faible : **15,14 ± 1,97 %** ; RandAugment default actuel : **10,85 ± 1,14 %** (5 seeds). Ancienne configuration : **11,71 ± 1,41 %**, avec l'ancien jeu d'operations. |
| 1 — Borne haute | Entraînement sur les 60 000 labels, seed 0 : erreur test finale **1,44 %**. Le split a été adapté dans `src/data.py` pour prendre toutes les images, car MNIST n'a pas exactement le même nombre d'exemples dans chaque classe. |
| 1 — Comparaison | Graphiques régénérés par `src.plot_baselines.py` avec les runs RandAugment default actuels. Brouillon de la section 3 mis à jour dans `report/section_baselines.md`. |
| 5 — Analyse | Matrices de confusion UDA logarithmique et baseline RandAugment rich, moyenne sur 5 seeds : `report/figures/figure8_matrices_confusion.png`. |
| 7 — Reproductibilité | README et script de baselines complétés pour PowerShell ; architecture et matrice de confusion documentées dans le code ; 63 tests réussis. |

## Code exécuté et résultats

Les entraînements ont utilisé le programme existant `src/train_baseline.py` :

```powershell
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=none
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=weak
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=randaugment
```

Les mêmes commandes ont été lancées avec les seeds 1 à 4 pour chaque augmentation. La borne haute a utilisé `--seed 0 --set n_labeled=60000 aug=none out_dir=results/upper_bound`.

La baseline RandAugment du rapport utilise le jeu `default` actuel :

```powershell
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=randaugment ra_ops=default out_dir=results/aug_sets/default
```

Cette commande a ?t? ex?cut?e avec les seeds 0 ? 4.

```powershell
.venv\Scripts\python.exe -m src.aggregate --root results --csv results/summary.csv
.venv\Scripts\python.exe -m src.plot_baselines --root results
```

- Résultats : `results/baseline/`, `results/aug_sets/default/` (RandAugment default actuel) et `results/upper_bound/`.
- Tableau : `results/summary.csv`, généré par `src.aggregate`.
- Figures : `results/figures/baseline_learning_curves.png` et `results/figures/baseline_final_comparison.png`, générées par `src.plot_baselines.py`.


---
## Suivi de mon travail — P2
Je m'occupe des augmentations (RandAugment adapté à MNIST, bruit gaussien, figures). Ce journal résume ce que j'ai fait et où retrouver les résultats.

> **Attention P1 :** `ra_ops=default` a changé (rotation ±20°, translation 0,2, cutout 0,25, contraste/luminosité 0,5). Ta baseline RandAugment (11,71 ± 1,41 %) vient de l'ancien `default` : à relancer sur les seeds 0 à 4 après merge de la PR `eva`.

| Étape | Action et résultat |
|---|---|
| 2 — Tests | `tests/test_augmentations.py` créé ; 56 tests réussis (`pytest -q`). |
| 2 — Visualisation | Notebook `notebooks/02_augmentations_visualisation.ipynb` ; 4 figures dans `report/figures/` (grilles simple, default, rich, par opération). |
| 2 — Décisions | Color, Solarize et Invert exclues des jeux. Amplitudes réduites : rotation ±20°, translation 20 %, contraste/luminosité 0,5, cutout 25 %. Décision prise sur les images, pas sur l'erreur test. |
| 2 — Jeux figés | `simple` = rotate, translate_x/y. `default` = simple + shear_x/y, sharpness, contrast, brightness, autocontrast, cutout. `rich` = default + equalize, posterize. |
| 2 — Limites connues | Cutout peut parfois changer la classe (un 9 ressemble à un 4) ; `simple` peut sortir un chiffre du cadre (cumul rotation + translation). Risques acceptés. |
| 2 — Mini-test supervisé | À compléter après le bloc F. |

Code exécuté et résultats

Commandes : `python -m src.train_baseline --config configs/baseline.yaml --seed S --set aug=randaugment ra_ops=JEU out_dir=results/aug_sets/JEU`
Résultats : `results/aug_sets/`. Figures : `report/figures/`.
