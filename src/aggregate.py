"""Agrège tous les results/**/*.json -> tableau moyenne ± écart-type par configuration.
Responsable : P4.   Usage : python -m src.aggregate [--root results] [--csv results/summary.csv]
Convention : un fichier = <nom>_seed<k>.json ; les runs d'un même dossier + même <nom> sont regroupés."""
import argparse
import glob
import json
import os
import re

import pandas as pd


def collect(root: str = "results") -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        with open(path) as f:
            d = json.load(f)
        m = re.match(r"(.*)_seed(\d+)\.json", os.path.basename(path))
        if not m or "final" not in d:
            continue
        rows.append({"group": os.path.relpath(os.path.dirname(path), root) + "/" + m.group(1),
                     "seed": int(m.group(2)), "error": d["final"]["error"]})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    g = df.groupby("group")["error"].agg(["mean", "std", "count"]).reset_index()
    g["résumé"] = g.apply(lambda r: f"{r['mean']:.2f} ± {0 if pd.isna(r['std']) else r['std']:.2f} (n={int(r['count'])})", axis=1)
    return g.sort_values("mean")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    table = summarize(collect(a.root))
    print(table[["group", "résumé"]].to_string(index=False) if not table.empty else "Aucun résultat trouvé.")
    if a.csv and not table.empty:
        table.to_csv(a.csv, index=False)
