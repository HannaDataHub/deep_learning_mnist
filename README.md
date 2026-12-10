# MNIST avec 100 labels : Unsupervised Data Augmentation (UDA)

Projet de Master — prédiction des chiffres MNIST avec **100 exemples labellisés seulement**
(10 par classe), en s'appuyant sur l'article *Unsupervised Data Augmentation for Consistency Training*
(Xie et al., NeurIPS 2020, arXiv:1904.12848).

**Équipe** : P1 (Mariam N'DIAYE) · P2 Eva BERTRAND · P3 (Precy GASSAI LEPOMA) · P4 (Hanna SYSOIEVA)

## Installation
```bash
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # doit passer avant tout commit
```

## Reproduire les résultats
```bash
bash scripts/run_baselines.sh      # baselines 100 labels (none / weak / randaugment), 5 seeds
bash scripts/run_uda.sh            # UDA complet, 5 seeds
bash scripts/run_ablations.sh      # ablations (configs/ablations/*.yaml)
```
Un run isolé :
```bash
python -m src.train_uda --config configs/uda_default.yaml --seed 0 --set beta=0.9 tau=0.5
python -m src.train_uda --config configs/uda_default.yaml --ablation configs/ablations/no_tsa.yaml --seed 0
```
Chaque run écrit `results/<dossier>/<nom>_seed<k>.json` (config + historique + résultat final).
L'agrégation (moyenne ± écart-type) et les figures se font dans `notebooks/03_results_analysis.ipynb`.

## Structure
| Dossier | Contenu | Responsable |
|---|---|---|
| `src/data.py`, `models.py`, `evaluate.py`, `train_baseline.py` | données, splits, modèle, baselines | P1 |
| `src/augmentations.py` | RandAugment adapté MNIST, bruit gaussien | P2 |
| `src/uda.py`, `train_uda.py` | loss de consistance, masking, sharpening, TSA | P3 |
| `scripts/`, `notebooks/`, `results/`, `report/` | expériences, analyse, rapport | P4 |

## Règles de l'équipe
- Jamais de push direct sur `main` : branche `feat/...` + Pull Request relue par une autre personne.
- Le **test set n'est jamais utilisé pour choisir un hyperparamètre**. On rapporte l'erreur au dernier step.
- Même modèle (`SmallCNN`) pour toutes les méthodes. Tous les hyperparamètres sont dans `configs/`.
- Les splits dépendent uniquement de la seed (`split_labeled_unlabeled`) : ne pas modifier sans prévenir.
- Les données MNIST ne sont pas commitées (téléchargées automatiquement dans `data/`).
