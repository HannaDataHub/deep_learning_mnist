"""Trace les courbes UDA et compare les schedules Training Signal Annealing.

Usage : python -m src.plot_uda --root results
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


SCHEDULES = {
    "log": "Logarithmique",
    "linear": "Linéaire",
    "exp": "Exponentiel",
}

COLORS = {
    "log": "#4C78A8",
    "linear": "#F58518",
    "exp": "#54A24B",
}


def load_schedule_runs(root: Path, schedule: str):
    folder = root / "uda" / schedule
    runs = []
    for path in sorted(folder.glob("*_seed*.json")):
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if data.get("config", {}).get("tsa") == schedule:
            runs.append(data)
    return runs


def mean_std(values):
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def french_percent(value: float) -> str:
    return f"{value:.2f}".replace(".", ",") + " %"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_by_schedule = {
        schedule: load_schedule_runs(root, schedule)
        for schedule in SCHEDULES
    }

    available = {
        schedule: runs
        for schedule, runs in runs_by_schedule.items()
        if runs
    }
    if not available:
        raise FileNotFoundError(
            "Aucun résultat TSA trouvé dans results/uda/{log,linear,exp}/"
        )

    # Courbes d'erreur test moyennes sur les seeds disponibles.
    fig, ax = plt.subplots(figsize=(8, 5))

    for schedule, runs in available.items():
        curves = [
            {int(row["step"]): float(row["test_error"])
             for row in run["history"]}
            for run in runs
        ]
        steps = sorted(set.intersection(*(set(curve) for curve in curves)))
        if not steps:
            continue

        means = [statistics.mean(curve[step] for curve in curves) for step in steps]
        stds = [
            statistics.stdev(curve[step] for curve in curves)
            if len(curves) > 1 else 0.0
            for step in steps
        ]

        mean_arr = np.asarray(means)
        std_arr = np.asarray(stds)
        ax.plot(
            steps,
            mean_arr,
            marker="o",
            ms=3,
            label=f"{SCHEDULES[schedule]} (n={len(runs)})",
            color=COLORS[schedule],
        )
        ax.fill_between(
            steps,
            mean_arr - std_arr,
            mean_arr + std_arr,
            color=COLORS[schedule],
            alpha=0.18,
        )

    ax.set(
        title="UDA — erreur test selon le schedule TSA",
        xlabel="Étapes d'entraînement",
        ylabel="Erreur test (%)",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    curve_path = out_dir / "uda_learning_curves.png"
    fig.savefig(curve_path, dpi=160)
    plt.close(fig)

    # Figure 6 : comparaison finale des schedules TSA.
    labels = []
    means = []
    stds = []
    colors = []

    for schedule, runs in available.items():
        final_errors = [float(run["final"]["error"]) for run in runs]
        mean, std = mean_std(final_errors)
        labels.append(SCHEDULES[schedule])
        means.append(mean)
        stds.append(std)
        colors.append(COLORS[schedule])

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        labels,
        means,
        yerr=stds,
        capsize=7,
        color=colors,
        alpha=0.88,
    )

    ax.set(
        title="Effet du schedule TSA sur l'erreur finale",
        xlabel="Schedule TSA",
        ylabel="Erreur test finale (%)",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    if means:
        upper = max(mean + std for mean, std in zip(means, stds))
        ax.set_ylim(0, upper * 1.25 if upper > 0 else 1)

    for bar, mean, std, schedule in zip(bars, means, stds, available):
        count = len(available[schedule])
        mean_text = f"{mean:.2f}".replace(".", ",")
        if count > 1:
            std_text = f"{std:.2f}".replace(".", ",")
            label = f"{mean_text} ± {std_text} %"
        else:
            label = f"{mean_text} %"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.35,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    schedule_path = out_dir / "figure6_tsa_schedules.png"
    fig.savefig(schedule_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Courbes enregistrées : {curve_path}")
    print(f"Comparaison TSA enregistrée : {schedule_path}")


if __name__ == "__main__":
    main()
