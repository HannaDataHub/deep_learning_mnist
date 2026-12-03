#!/bin/bash
# UDA complet sur 5 seeds
for seed in 0 1 2 3 4; do
  python -m src.train_uda --config configs/uda_default.yaml --seed $seed
done
