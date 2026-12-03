"""Augmentations pour MNIST : faible, RandAugment adapté, bruit gaussien (comparaison).
Responsable : P2.

Rappel de l'article (Annexe A.2) : RandAugment = n_ops opérations par image ; chaque opération est
tirée uniformément dans une liste, avec une magnitude dans [1, 10[ et une probabilité fixe de 0.5.
Compromis DIVERSITÉ vs VALIDITÉ : trop fort -> le chiffre change de classe (ex. 6 <-> 9 par rotation 180°).

TODO P2 :
  - vérifier visuellement la validité de chaque opération (notebook 02) et ajuster les amplitudes
  - décider quelles opérations sont retenues pour les jeux 'simple' / 'default' / 'rich'
"""
import random

from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from torchvision import transforms

import torch


# ---------------------------------------------------------------------------
# Opérations élémentaires : f(img PIL 'L', magnitude in [1, 10]) -> img PIL
# ---------------------------------------------------------------------------
def _sign(v: float) -> float:
    return v if random.random() < 0.5 else -v


def rotate(img, m):      return img.rotate(_sign(m / 10 * 30), fillcolor=0)               # ±30° max
def shear_x(img, m):     return img.transform(img.size, Image.AFFINE, (1, _sign(m / 10 * 0.3), 0, 0, 1, 0), fillcolor=0)
def shear_y(img, m):     return img.transform(img.size, Image.AFFINE, (1, 0, 0, _sign(m / 10 * 0.3), 1, 0), fillcolor=0)
def translate_x(img, m): return img.transform(img.size, Image.AFFINE, (1, 0, _sign(m / 10 * 0.3 * img.size[0]), 0, 1, 0), fillcolor=0)
def translate_y(img, m): return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, _sign(m / 10 * 0.3 * img.size[1])), fillcolor=0)
def sharpness(img, m):   return ImageEnhance.Sharpness(img).enhance(1 + _sign(m / 10 * 0.9))
def contrast(img, m):    return ImageEnhance.Contrast(img).enhance(1 + _sign(m / 10 * 0.9))
def brightness(img, m):  return ImageEnhance.Brightness(img).enhance(1 + _sign(m / 10 * 0.9))
def autocontrast(img, m): return ImageOps.autocontrast(img)
def equalize(img, m):    return ImageOps.equalize(img)
def posterize(img, m):   return ImageOps.posterize(img, int(8 - m / 10 * 4))              # 8 -> 4 bits
def solarize(img, m):    return ImageOps.solarize(img, int(256 - m / 10 * 256))
def invert(img, m):      return ImageOps.invert(img)                                       # RISQUÉ : change fond noir/blanc


def cutout(img, m):
    """Carré noir (fond de MNIST) de côté jusqu'à 40 % de l'image. RISQUÉ si trop grand."""
    img = img.copy()
    w, h = img.size
    s = int(m / 10 * 0.4 * w)
    x, y = random.randint(0, w - 1), random.randint(0, h - 1)
    ImageDraw.Draw(img).rectangle([x - s // 2, y - s // 2, x + s // 2, y + s // 2], fill=0)
    return img


# 'Color' (15e opération de l'article) n'a pas de sens en niveaux de gris -> exclue, à justifier dans le rapport.
OPS = {
    "simple":  [rotate, translate_x, translate_y],
    "default": [rotate, translate_x, translate_y, shear_x, shear_y, sharpness, contrast,
                brightness, autocontrast, cutout],
    "rich":    [rotate, translate_x, translate_y, shear_x, shear_y, sharpness, contrast,
                brightness, autocontrast, cutout, equalize, posterize, solarize, invert],
}


class RandAugmentMNIST:
    """RandAugment : n_ops opérations aléatoires, magnitude aléatoire dans [1, magnitude_max[, proba 0.5."""

    def __init__(self, n_ops: int = 2, magnitude_max: int = 10, ops: str = "default", p: float = 0.5,
                 custom_ops=None):
        self.n_ops, self.mag_max, self.p = n_ops, magnitude_max, p
        self.ops = custom_ops if custom_ops is not None else OPS[ops]

    def __call__(self, img):
        for _ in range(self.n_ops):
            op = random.choice(self.ops)
            if random.random() < self.p:
                img = op(img, random.randint(1, self.mag_max - 1))
        return img


class AddGaussianNoise:
    """Bruit gaussien sur le tenseur normalisé : le 'bruit simple' des méthodes antérieures (ablation)."""

    def __init__(self, std: float = 0.3):
        self.std = std

    def __call__(self, x):
        return x + torch.randn_like(x) * self.std


# ---------------------------------------------------------------------------
# Fabriques de transformations (utilisées par data.py)
# ---------------------------------------------------------------------------
def get_weak_transform(normalize):
    """Augmentation faible : petite translation (équivalent du crop/flip de l'article). Pas de flip sur des chiffres !"""
    return transforms.Compose([transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), normalize])


def get_strong_transform(kind: str, cfg: dict, normalize):
    """kind in {'randaugment', 'gaussian', 'weak'}."""
    if kind == "randaugment":
        ra = RandAugmentMNIST(cfg.get("ra_n_ops", 2), cfg.get("ra_magnitude_max", 10), cfg.get("ra_ops", "default"))
        return transforms.Compose([ra, normalize])
    if kind == "gaussian":
        return transforms.Compose([transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), normalize,
                                   AddGaussianNoise(cfg.get("gaussian_std", 0.3))])
    if kind == "weak":
        return get_weak_transform(normalize)
    raise ValueError(f"augmentation inconnue : {kind}")


def save_augmentation_grid(train_set, transform, path="results/figures/aug_grid.png", n=8, n_aug=6):
    """Figure type Fig. 2 de l'article : original + n_aug versions augmentées pour n images.
    `transform` doit renvoyer une IMAGE PIL (ex. RandAugmentMNIST(...)), pas un tenseur."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(n, n_aug + 1, figsize=(n_aug + 1, n))
    for i in range(n):
        img, y = train_set[i]
        axes[i, 0].imshow(img, cmap="gray"); axes[i, 0].set_title(f"{y}", fontsize=7)
        for j in range(n_aug):
            axes[i, j + 1].imshow(transform(img), cmap="gray")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
