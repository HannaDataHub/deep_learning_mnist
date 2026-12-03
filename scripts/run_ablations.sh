#!/bin/bash
# Ablations. 3 seeds par défaut (passer à 5 si le temps le permet).
SEEDS="0 1 2"

# 1) composants : no_masking, no_sharpening, no_tsa, gaussian_noise  (configs/ablations/*.yaml)
for abl in configs/ablations/*.yaml; do
  for seed in $SEEDS; do
    python -m src.train_uda --config configs/uda_default.yaml --ablation $abl --seed $seed
  done
done

# 2) jeu d'opérations RandAugment (équivalent Fig. 5 de l'article)
for ops in simple default rich; do
  for seed in $SEEDS; do
    python -m src.train_uda --seed $seed --set ra_ops=$ops out_dir=results/ablations/ra_$ops
  done
done

# 3) schedules TSA
for tsa in log linear exp; do
  for seed in $SEEDS; do
    python -m src.train_uda --seed $seed --set tsa=$tsa out_dir=results/ablations/tsa_$tsa
  done
done

# 4) quantité de données non labellisées (Table 6)
for n in 20000 10000 5000; do
  for seed in $SEEDS; do
    python -m src.train_uda --seed $seed --set n_unlabeled=$n out_dir=results/ablations/unlab_$n
  done
done
