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
    # torch.no_grad() transforme la branche originale en cible figée : aucune mise à
    # jour ne doit être produite par logits_ori. C'est le stop-gradient demandé par UDA.
    with torch.no_grad():
        probs_ori = F.softmax(logits_ori, dim=-1)

        # Le sharpening augmente la concentration de la distribution pseudo-étiquetée.
        # Pour tau plus petit, la classe prédite reçoit une masse de probabilité plus forte.
        target = F.softmax(logits_ori / tau, dim=-1) if use_sharpening else probs_ori

        # On conserve uniquement les prédictions dont la confiance dépasse beta.
        # Le seuil est mesuré sur les probabilités originales, avant sharpening.
        if use_masking:
            mask = (probs_ori.max(dim=-1).values > beta).float()
        else:
            mask = torch.ones(logits_ori.size(0), device=logits_ori.device)

    # Les augmentations doivent produire une distribution proche de cette cible.
    log_p_aug = F.log_softmax(logits_aug, dim=-1)
    # Une valeur de perte est calculée pour chaque exemple du batch.
    per_example = -(target * log_p_aug).sum(dim=-1)

    # Les exemples masqués sont retirés du calcul. On conserve toutefois la division
    # par la taille totale du batch : cela réduit la perte lorsqu'une fraction est masquée.
    loss = (per_example * mask).sum() / logits_ori.size(0)
    return loss, mask.mean().item()


# ---------------------------------------------------------------------------
# Training Signal Annealing (Annexe A.1)
# ---------------------------------------------------------------------------
def tsa_threshold(step: int, total_steps: int, n_classes: int, schedule: str) -> float:
    """eta_t = alpha_t * (1 - 1/K) + 1/K, avec alpha_t selon le schedule (Fig. 4 de l'article)."""
    # r passe progressivement de 0 à 1 entre le premier et le dernier entraînement.
    r = step / total_steps

    # Chaque schedule décrit une manière différente d'augmenter rapidement ou
    # progressivement la fraction des exemples supervisés autorisés.
    if schedule == "log":
        alpha = 1 - math.exp(-r * 5)
    elif schedule == "linear":
        alpha = r
    elif schedule == "exp":
        alpha = math.exp((r - 1) * 5)
    else:
        raise ValueError(schedule)

    # Le seuil commence près de 1/K et tend vers 1. Les classes difficiles au début
    # peuvent donc être mises à jour plus lentement que les classes déjà bien acquises.
    return alpha * (1 - 1 / n_classes) + 1 / n_classes


def supervised_loss(logits: torch.Tensor, labels: torch.Tensor, tsa_eta=None):
    """Cross-entropy sur les labellisés. Si tsa_eta est donné, on retire de la loss les exemples dont
    p(y*|x) > eta_t (déjà 'trop bien appris'). Retourne (loss, taux_exemples_gardés)."""
    # Calcule séparément la perte de chaque exemple labellisé afin de pouvoir appliquer TSA.
    ce = F.cross_entropy(logits, labels, reduction="none")
    if tsa_eta is None:
        return ce.mean(), 1.0

    # Un exemple est retiré lorsqu'il est déjà prédit correctement avec une confiance
    # supérieure au seuil TSA courant. kept.mean() donne ensuite le taux conservé.
    with torch.no_grad():
        p_correct = F.softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
        keep = (p_correct < tsa_eta).float()
    # Normaliser par le nombre d'exemples conservés évite une perte artificiellement
    # faible si TSA retire une grande partie du batch.
    # clamp(min=1.0) évite une division par zéro lorsque tous les exemples sont retirés.
    loss = (ce * keep).sum() / keep.sum().clamp(min=1.0)
    return loss, keep.mean().item()


# ---------------------------------------------------------------------------
# Learning rate : cosinus de l'article  lr * cos(7t / (8T) * pi/2)
# ---------------------------------------------------------------------------
def cosine_lr(base_lr: float, step: int, total_steps: int) -> float:
    """Learning rate selon le calendrier cosinus utilisé par le script UDA.

    Le ratio 7/8 laisse une décroissance lente au début puis plus rapide vers la fin.
    Le learning rate reste positif et devient proche de zéro au dernier step.
    """
    return base_lr * math.cos(7 * step / (8 * total_steps) * math.pi / 2)
