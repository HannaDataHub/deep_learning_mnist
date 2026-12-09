# Suivi de mon travail — P1

Je m'occupe des données, du modèle et des baselines. Ce journal résume mes actions et leurs résultats pour l'équipe.

| Date | Étape | Action et résultat |
|---|---|---|
| 2026-12-09 | Étape 0 — tests | Installation de l'environnement terminée. Les 5 tests du dépôt passent. |
| 2026-12-09 | Étape 0 — données | MNIST téléchargé : 60 000 images d'entraînement et 10 000 images de test. |
| 2026-12-09 | Étape 0 — split | Split vérifié avec la seed 0 : 100 images étiquetées (10 par chiffre) et 59 900 non étiquetées. Il est reproductible et les deux groupes ne se chevauchent pas. |
| 2026-12-09 | Étape 0 — modèle | `SmallCNN` vérifié : pour chaque image, il produit 10 scores, un par chiffre. Il comporte 56 714 paramètres entraînables. |
| 2026-12-09 | Étape 1 — baseline sans augmentation | Entraînement `none`, seed 0, terminé après 3 000 steps. Erreur test finale : 28,93 %. Durée : environ 4 min 45 s sur CPU. |
| 2026-12-09 | Étape 1 — baseline avec augmentation faible | Entraînement `weak`, seed 0, terminé après 3 000 steps. Erreur test finale : 13,90 %. |
| 2026-12-09 | Étape 1 — baseline RandAugment | Entraînement `randaugment`, seed 0, terminé après 3 000 steps. Erreur test finale : 12,84 %. |

Ces runs utilisent le programme déjà présent `src/train_baseline.py` ; aucun nouveau code d'entraînement n'a été créé. Commandes exécutées :

```powershell
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=none
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=weak
.venv\Scripts\python.exe -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=randaugment
```

Chaque commande enregistre son historique et son résultat final dans `results/baseline/` (`none_seed0.json`, `weak_seed0.json`, `randaugment_seed0.json`). Ces résultats sont pour l'instant locaux et ne sont pas encore poussés sur GitHub.

## État actuel

L'étape 0 de P1 est terminée. Les trois baselines de la seed 0 sont terminées ; il reste les quatre autres seeds de chaque baseline et la borne haute.

## À faire — Étape 1

- Lancer les trois baselines sur 100 labels : sans augmentation, augmentation faible et RandAugment, sur 5 seeds.
- Lancer la borne haute avec les 60 000 labels, sur 1 seed.
- Comparer les résultats et préparer le tableau et la section baseline du rapport.
