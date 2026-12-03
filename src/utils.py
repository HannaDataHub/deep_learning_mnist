"""Utilitaires communs : seeds, config YAML, EMA, sauvegarde des résultats.
Responsable : P3 (EMA) / P4 (sauvegarde résultats)."""
import copy
import json
import os
import random

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Fixe toutes les seeds pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str, overrides=None) -> dict:
    """Charge un YAML. `overrides` = liste de 'clé=valeur' (ex: ['seed=3', 'beta=0.9'])."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)  # convertit '0.9' -> float, 'true' -> bool
    return cfg


def merge_configs(base_path: str, override_path=None, overrides=None) -> dict:
    """base.yaml + (optionnel) yaml d'ablation + overrides CLI. Priorité : CLI > ablation > base."""
    cfg = load_config(base_path)
    if override_path:
        cfg.update(load_config(override_path))
    for item in overrides or []:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    return cfg


class EMA:
    """Moyenne mobile exponentielle des poids (l'article utilise decay=0.9999 sur CIFAR-10).
    Pour MNIST avec peu de steps, prendre plutôt 0.99 - 0.999."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)  # BatchNorm running stats copiées telles quelles


def save_results(out_dir: str, name: str, cfg: dict, history: list, final: dict) -> None:
    """Écrit <out_dir>/<name>.json avec config + historique + résultat final.
    Convention : 1 fichier par (config, seed) -> facile à agréger dans le notebook d'analyse."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump({"config": cfg, "history": history, "final": final}, f, indent=2)
