"""Plot row-normalized confusion matrices from saved baseline and UDA runs.

Usage: python -m src.plot_confusions --root results
The default comparison uses the best supervised augmentation group and the
five complete UDA runs with the logarithmic TSA schedule.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_confusions(root: Path, group: str, run_name: str):
    """Load confusion counts and seed IDs for one result group."""
    paths = sorted((root / group).glob(f"{run_name}_seed*.json"))
    if not paths:
        raise FileNotFoundError(f"No runs found in {root / group}")

    matrices, seeds = [], []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            run = json.load(stream)
        confusion = run.get("final", {}).get("confusion")
        if confusion is None:
            raise ValueError(f"Missing final confusion matrix in {path}")
        matrices.append(np.asarray(confusion, dtype=float))
        seeds.append(int(path.stem.rsplit("_seed", 1)[1]))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds in {root / group}")

    # Match the report notebook: average seed-level counts, then normalize rows.
    mean_matrix = np.mean(matrices, axis=0)
    row_sums = mean_matrix.sum(axis=1, keepdims=True)
    if np.any(row_sums == 0):
        raise ValueError(f"Empty class row in confusion matrices for {group}")
    return mean_matrix / row_sums, sorted(seeds)


def draw_matrix(ax, matrix, title):
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for row in range(10):
        for col in range(10):
            if matrix[row, col] >= 0.005:
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col] * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[row, col] > 0.5 else "black",
                )
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--baseline-group", default="aug_sets/rich")
    parser.add_argument("--uda-group", default="uda/log")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("report/figures/figure8_matrices_confusion.png"),
    )
    args = parser.parse_args()

    baseline, baseline_seeds = load_confusions(
        args.root, args.baseline_group, "randaugment"
    )
    uda, uda_seeds = load_confusions(args.root, args.uda_group, "uda")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    draw_matrix(
        axes[0], baseline,
        f"Meilleure baseline\nRandAugment rich (n={len(baseline_seeds)})",
    )
    draw_matrix(
        axes[1], uda,
        f"UDA complet, TSA logarithmique (n={len(uda_seeds)})",
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)
    print(f"Matrice enregistrée : {args.output}")
    print(f"Seeds baseline : {baseline_seeds}; seeds UDA : {uda_seeds}")


if __name__ == "__main__":
    main()
