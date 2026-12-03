#!/bin/bash
# Baselines sur 5 seeds : sans aug, aug faible, RandAugment supervisé
for seed in 0 1 2 3 4; do
  for aug in none weak randaugment; do
    python -m src.train_baseline --config configs/baseline.yaml --seed $seed --set aug=$aug
  done
done
