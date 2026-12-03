"""Briques d'UDA : sharpening, confidence masking, perte de consistance, TSA.
Responsable : P3.  Référence : article Xie et al. (2020), Eq. 1, Section 2.4, Annexe A.1.
Tout est écrit en fonctions pures (testables sans entraînement)."""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Perte de consistance (partie non supervisée de l'Eq. 1)
# ---------------------------------------------------------------------------
def consistency_loss(logits_ori: torch.Tensor, logits_aug: torch.Tensor,
                     tau: float = 0.4, beta: float = 0.8,
                     use_sharpening: bool = True, use_masking: bool = True):
    """CE( p_theta~(y|x) || p_theta(y|x_aug) ) avec stop-gradient sur la branche originale.

    logits_ori : (B, K) logits sur l'image originale/faible  -> servent de CIBLE (pas de gradient)
    logits_aug : (B, K) logits sur l'image fortement augmentée -> reçoivent le gradient
    Retourne (loss scalaire, taux_exemples_non_masqués) -- le taux est à logger.

    NB : l'article écrit CE ; le code officiel UDA utilise la KL. Les deux ne diffèrent que par l'entropie
    de la cible (constante pour le gradient quand la cible est détachée) -> mêmes gradients.
    """
    with torch.no_grad():                                   # stop-gradient (theta~ = copie figée)
        probs_ori = F.softmax(logits_ori, dim=-1)
        target = F.softmax(logits_ori / tau, dim=-1) if use_sharpening else probs_ori
        if use_masking:
            mask = (probs_ori.max(dim=-1).values > beta).float()   # confiance mesurée SANS sharpening
        else:
            mask = torch.ones(logits_ori.size(0), device=logits_ori.device)

    log_p_aug = F.log_softmax(logits_aug, dim=-1)
    per_example = -(target * log_p_aug).sum(dim=-1)         # cross-entropy par exemple, shape (B,)
    loss = (per_example * mask).sum() / logits_ori.size(0)  # divisé par |B| (pas par nb de non-masqués), cf. article
    return loss, mask.mean().item()


# ---------------------------------------------------------------------------
# Training Signal Annealing (Annexe A.1)
# ---------------------------------------------------------------------------
def tsa_threshold(step: int, total_steps: int, n_classes: int, schedule: str) -> float:
    """eta_t = alpha_t * (1 - 1/K) + 1/K, avec alpha_t selon le schedule (Fig. 4 de l'article)."""
    r = step / total_steps
    if schedule == "log":
        alpha = 1 - math.exp(-r * 5)
    elif schedule == "linear":
        alpha = r
    elif schedule == "exp":
        alpha = math.exp((r - 1) * 5)
    else:
        raise ValueError(schedule)
    return alpha * (1 - 1 / n_classes) + 1 / n_classes


def supervised_loss(logits: torch.Tensor, labels: torch.Tensor, tsa_eta=None):
    """Cross-entropy sur les labellisés. Si tsa_eta est donné, on retire de la loss les exemples dont
    p(y*|x) > eta_t (déjà 'trop bien appris'). Retourne (loss, taux_exemples_gardés)."""
    ce = F.cross_entropy(logits, labels, reduction="none")
    if tsa_eta is None:
        return ce.mean(), 1.0
    with torch.no_grad():
        p_correct = F.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
        keep = (p_correct < tsa_eta).float()
    loss = (ce * keep).sum() / keep.sum().clamp(min=1.0)    # clamp : évite 0/0 si tout est retiré
    return loss, keep.mean().item()


# ---------------------------------------------------------------------------
# Learning rate : cosinus de l'article  lr * cos(7t / (8T) * pi/2)
# ---------------------------------------------------------------------------
def cosine_lr(base_lr: float, step: int, total_steps: int) -> float:
    return base_lr * math.cos(7 * step / (8 * total_steps) * math.pi / 2)
