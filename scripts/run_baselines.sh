#!/bin/bash
# Baselines sur 5 seeds : sans augmentation, augmentation faible et RandAugment default.
for seed in 0 1 2 3 4; do
  for aug in none weak; do
    python -m src.train_baseline --config configs/baseline.yaml --seed $seed --set aug=$aug
  done
  # Utilise le jeu default actuel pour les résultats RandAugment du rapport.
  python -m src.train_baseline --config configs/baseline.yaml --seed $seed \
    --set aug=randaugment ra_ops=default out_dir=results/aug_sets/default
done
