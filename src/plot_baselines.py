"""Trace les courbes et la comparaison finale des baselines P1.

Usage : python -m src.plot_baselines --root results
Les figures sont enregistrées dans results/figures/.
"""
import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = {
    "none": ("baseline", "Sans augmentation"),
    "weak": ("baseline", "Augmentation faible"),
    # La baseline RandAugment originale utilisait l'ancien jeu d'opérations.
    # Pour le rapport, on prend les runs à jour du jeu default défini par P2.
    "randaugment": ("aug_sets/default", "RandAugment (default actuel)"),
}


def load_runs(root: Path, folder: str, name: str):
    runs = []
    for path in sorted((root / folder).glob(f"{name}_seed*.json")):
        with path.open(encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    args = parser.parse_args()
    root = Path(args.root)
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_by_method = {
        name: load_runs(root, folder, name)
        for name, (folder, _) in METHODS.items()
    }
    missing = [name for name, runs in runs_by_method.items() if not runs]
    if missing:
        raise FileNotFoundError(f"Aucun résultat trouvé pour : {', '.join(missing)}")

    # Courbes d'erreur test aux points d'évaluation, moyenne +/- écart-type des seeds.
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"none": "#4C78A8", "weak": "#F58518", "randaugment": "#54A24B"}
    for name, runs in runs_by_method.items():
        curves = [
            {int(row["step"]): float(row["test_error"]) for row in run["history"]}
            for run in runs
        ]
        steps = sorted(set.intersection(*(set(curve) for curve in curves)))
        means = [statistics.mean(curve[step] for curve in curves) for step in steps]
        stds = [statistics.stdev(curve[step] for curve in curves) if len(curves) > 1 else 0.0
                for step in steps]
        mean_arr, std_arr = np.asarray(means), np.asarray(stds)
        ax.plot(steps, mean_arr, marker="o", label=METHODS[name][1], color=colors[name])
        ax.fill_between(steps, mean_arr - std_arr, mean_arr + std_arr,
                        color=colors[name], alpha=0.18)
    ax.set(title="Erreur test pendant l'entraînement (100 labels)",
           xlabel="Étapes d'entraînement", ylabel="Erreur test (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    curve_path = out_dir / "baseline_learning_curves.png"
    fig.savefig(curve_path, dpi=160)
    plt.close(fig)

    # Comparaison des erreurs finales ; la borne haute n'a qu'une seed.
    names = list(METHODS)
    labels = [METHODS[name][1] for name in names]
    means = [statistics.mean(float(run["final"]["error"]) for run in runs_by_method[name])
             for name in names]
    stds = [statistics.stdev(float(run["final"]["error"]) for run in runs_by_method[name])
            if len(runs_by_method[name]) > 1 else 0.0 for name in names]

    upper_runs = load_runs(root, "upper_bound", "none")
    if upper_runs:
        labels.append("Borne haute (60 000 labels)")
        means.append(float(upper_runs[0]["final"]["error"]))
        stds.append(0.0)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=5,
                  color=[colors[name] for name in names] + (["#9D9DA1"] if upper_runs else []))
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(title="Erreur finale : baselines et borne haute",
           ylabel="Erreur test (%)")
    ax.set_ylim(0, max(means) + max(stds, default=0) + 6)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    final_path = out_dir / "baseline_final_comparison.png"
    fig.savefig(final_path, dpi=160)
    plt.close(fig)

    print(f"Courbes enregistrées : {curve_path}")
    print(f"Comparaison finale enregistrée : {final_path}")


if __name__ == "__main__":
    main()
