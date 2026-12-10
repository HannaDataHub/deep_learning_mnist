"""Augmentations pour MNIST : faible, RandAugment adapté, bruit gaussien (comparaison).
Responsable : P2.

Rappel de l'article (Annexe A.2) : RandAugment = n_ops opérations par image ; chaque opération est
tirée uniformément dans une liste, avec une magnitude dans [1, 10[ et une probabilité fixe de 0.5.
Compromis DIVERSITÉ vs VALIDITÉ : trop fort -> le chiffre devient illisible ou change de classe.

Magnitude : m est tirée dans {1, ..., 9} (soit [1, 10[). L'amplitude réelle d'une
opération vaut m / 10 fois son amplitude maximale (ex. rotation : m = 9 -> 18°).
Chaque opération est appliquée avec probabilité 0.5, donc une image reçoit en
moyenne une opération (n_ops = 2 tirages, chacun appliqué une fois sur deux).

Choix figés après inspection visuelle (notebook 02_augmentations_visualisation) :
  - Color exclue (niveaux de gris, sans objet).
  - Solarize et Invert exclues des jeux : Solarize ne laisse que des contours, Invert change la
    distribution fond noir / trait blanc par rapport au test. Elles restent dans ALL_OPS pour
    l'inspection et la documentation.
  - Amplitudes réduites : rotation ±20°, translation 20 % de l'image, contraste / luminosité
    facteur 1 ± 0.5, cutout 25 % de l'image. Shear ±0.3 inchangé.
  - Jeux : 'simple' (3 opérations géométriques), 'default' (utilisé pour UDA), 'rich' (+ equalize,
    posterize).

Reproductibilité : les opérations PIL utilisent le module `random`, tandis que
transforms.RandomAffine et le bruit gaussien utilisent torch. Le script d'entraînement doit donc
fixer random.seed(seed) ET torch.manual_seed(seed).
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


def rotate(img, m):
    return img.rotate(_sign(m / 10 * 20), resample=Image.BILINEAR, fillcolor=0)               # ±20° max


def shear_x(img, m):  # ±0.3 max, lisible à toutes les magnitudes
    return img.transform(img.size, Image.AFFINE, (1, _sign(m / 10 * 0.3), 0, 0, 1, 0),
                         resample=Image.BILINEAR, fillcolor=0)


def shear_y(img, m):  # ±0.3 max, lisible à toutes les magnitudes
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, _sign(m / 10 * 0.3), 1, 0),
                         resample=Image.BILINEAR, fillcolor=0)


def translate_x(img, m):   # 20% max (5.6 px) ; à 30%, le chiffre sortait du cadre
    return img.transform(img.size, Image.AFFINE, (1, 0, _sign(m / 10 * 0.2 * img.size[0]), 0, 1, 0),
                         resample=Image.BILINEAR, fillcolor=0)


def translate_y(img, m):
    return img.transform(img.size, Image.AFFINE, (1, 0, 0, 0, 1, _sign(m / 10 * 0.2 * img.size[1])),
                         resample=Image.BILINEAR, fillcolor=0)


def sharpness(img, m):    return ImageEnhance.Sharpness(img).enhance(1 + _sign(m / 10 * 0.9))  # facteur 1 ± 0.9, lisible
def contrast(img, m):     return ImageEnhance.Contrast(img).enhance(1 + _sign(m / 10 * 0.5))    # 1 ± 0.5 (min 0.55 à m = 9) ; à 1 ± 0.9, trait quasi invisible
def brightness(img, m):   return ImageEnhance.Brightness(img).enhance(1 + _sign(m / 10 * 0.5))  # 1 ± 0.5 (min 0.55 à m = 9) ; à 1 ± 0.9, trait quasi invisible
def autocontrast(img, m): return ImageOps.autocontrast(img)                                     # sans paramètre (m ignoré), effet faible, lisible
def equalize(img, m):     return ImageOps.equalize(img)                                         # jeu rich seulement ; trait épaissi, parfois un peu bouché
def posterize(img, m):    return ImageOps.posterize(img, int(8 - m / 10 * 4))                   # jeu rich seulement ; 8 -> 4 bits, effet faible
def solarize(img, m):     return ImageOps.solarize(img, int(256 - m / 10 * 256))                # EXCLUE des jeux : ne laisse que des contours
def invert(img, m):       return ImageOps.invert(img)                                           # EXCLUE des jeux : fond blanc / trait noir, hors distribution


def cutout(img, m):
    """Carré noir (fond de MNIST), centré au hasard : côté s = int(m / 10 * 0.25 * w).
    Le rectangle PIL est inclusif, donc il couvre s + 1 px (7 px à m = 9, soit 25 % de 28).
    Risque résiduel : il peut effacer la boucle d'un 9, qui ressemble alors à un 4."""
    img = img.copy()
    w, h = img.size
    s = int(m / 10 * 0.25 * w)
    x, y = random.randint(0, w - 1), random.randint(0, h - 1)
    ImageDraw.Draw(img).rectangle([x - s // 2, y - s // 2, x + s // 2, y + s // 2], fill=0)
    return img


# 'Color' (15e opération de l'article) n'a pas de sens en niveaux de gris -> exclue.
OPS = {
    "simple":  [rotate, translate_x, translate_y],
    "default": [rotate, translate_x, translate_y, shear_x, shear_y, sharpness, contrast,
                brightness, autocontrast, cutout],
    "rich":    [rotate, translate_x, translate_y, shear_x, shear_y, sharpness, contrast,
                brightness, autocontrast, cutout, equalize, posterize],
}

# Toutes les opérations, par nom (inspection, tests, ablation « nombre de transformations »).
ALL_OPS = {f.__name__: f for f in [rotate, translate_x, translate_y, shear_x, shear_y, sharpness, contrast,
                                   brightness, autocontrast, cutout, equalize, posterize, solarize, invert]}


def ops_subset(k: int, seed: int = 0):
    """k opérations tirées avec une seed fixe (ablation Fig. 5). À passer en custom_ops=."""
    rng = random.Random(seed)
    return rng.sample(list(ALL_OPS.values()), k)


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


def save_augmentation_grid(train_set, transform, path="results/figures/aug_grid.png", n_aug=7):
    """Une ligne par chiffre 0-9 : original + n_aug versions augmentées.
    `transform` doit renvoyer une IMAGE PIL (ex. RandAugmentMNIST(...)), pas un tenseur."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = {}
    for img, y in train_set:
        first.setdefault(int(y), img)
        if len(first) == 10:
            break
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(10, n_aug + 1, figsize=(n_aug + 1, 10))
    for d in range(10):
        axes[d, 0].imshow(first[d], cmap="gray", vmin=0, vmax=255)
        axes[d, 0].set_title(str(d), fontsize=7)
        for j in range(n_aug):
            axes[d, j + 1].imshow(transform(first[d]), cmap="gray", vmin=0, vmax=255)
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()