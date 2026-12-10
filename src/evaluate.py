"""Évaluation : accuracy / erreur et matrice de confusion. Responsable : P1."""
import numpy as np
import torch


@torch.no_grad()
def evaluate(model, loader, device):
    """Évalue le jeu complet et retourne les métriques finales.

    La matrice de confusion contient les comptes bruts : ligne = classe réelle,
    colonne = classe prédite. Sa normalisation par ligne est faite au moment
    de produire les figures, afin de comparer les taux entre classes.
    """
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(dim=1).cpu())
        targets.append(y)
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    acc = float((preds == targets).mean() * 100)
    conf = np.zeros((10, 10), dtype=int)
    for t, p in zip(targets, preds):
        conf[t, p] += 1
    return {"accuracy": acc, "error": 100 - acc, "confusion": conf.tolist()}
