"""Chargement de MNIST + splits labellisé / non labellisé reproductibles.
Responsable : P1.

Convention (à ne JAMAIS changer sans prévenir l'équipe) :
  - 100 labels = 10 par classe, tirés avec np.random.RandomState(seed) sur le TRAIN set
  - les 59 900 autres images du train = non labellisées (labels ignorés)
  - le TEST set (10 000) sert uniquement à l'évaluation finale
"""
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.augmentations import get_strong_transform, get_weak_transform

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
_normalize = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ]
)


def load_mnist(root: str = "data"):
    """Télécharge MNIST si nécessaire et retourne les jeux bruts (images PIL, labels)."""
    train = datasets.MNIST(root, train=True, download=True)
    test = datasets.MNIST(root, train=False, download=True)
    return train, test


def split_labeled_unlabeled(targets, n_labeled: int = 100, seed: int = 0, n_classes: int = 10):
    """Retourne (idx_labeled, idx_unlabeled).

    Pour un sous-ensemble, le split est équilibré par classe. Si toutes les données
    sont étiquetées (borne haute), elles sont toutes retournées : MNIST n'a pas
    exactement le même nombre d'exemples dans chaque classe.
    """
    targets = np.asarray(targets)
    if n_labeled == len(targets):
        return np.arange(len(targets)), np.array([], dtype=int)
    if n_labeled > len(targets):
        raise ValueError(f"n_labeled ({n_labeled}) dépasse la taille du jeu ({len(targets)})")
    per_class = n_labeled // n_classes
    rng = np.random.RandomState(seed)
    idx_l = []
    for c in range(n_classes):
        idx_c = np.where(targets == c)[0]
        idx_l.extend(rng.choice(idx_c, per_class, replace=False))
    idx_l = np.array(sorted(idx_l))
    idx_u = np.setdiff1d(np.arange(len(targets)), idx_l)
    return idx_l, idx_u


class LabeledDataset(Dataset):
    """(image transformée, label). `transform` est appliqué sur l'image PIL."""

    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, y = self.base[int(self.indices[i])]
        return self.transform(img), y


class UnlabeledDataset(Dataset):
    """(version faible, version augmentée forte). Le label n'est JAMAIS renvoyé."""

    def __init__(self, base, indices, weak_transform, strong_transform):
        self.base, self.indices = base, indices
        self.weak, self.strong = weak_transform, strong_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, _ = self.base[int(self.indices[i])]   # on jette le label
        return self.weak(img), self.strong(img)


def _infinite(loader):
    """Itérateur infini sur un DataLoader (on raisonne en steps, pas en epochs)."""
    while True:
        for batch in loader:
            yield batch


def get_test_loader(test_set, batch_size: int = 1000):
    """Construit un chargeur déterministe pour évaluer tout le jeu de test."""
    ds = LabeledDataset(test_set, np.arange(len(test_set)), _normalize)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def get_baseline_loader(train_set, idx_l, aug: str, batch_size: int, cfg: dict):
    """Construit les batches supervisés pour une baseline.

    `aug` vaut `none`, `weak` ou `randaugment`. Le loader mélange les exemples
    labellisés et `_infinite` permet de raisonner en steps plutôt qu'en epochs.
    """
    if aug == "none":
        tf = _normalize
    elif aug == "weak":
        tf = get_weak_transform(normalize=_normalize)
    elif aug == "randaugment":
        tf = get_strong_transform("randaugment", cfg, normalize=_normalize)
    else:
        raise ValueError(aug)
    ds = LabeledDataset(train_set, idx_l, tf)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    return _infinite(loader)


def get_uda_loaders(train_set, idx_l, idx_u, cfg: dict):
    """Retourne (iter_labeled, iter_unlabeled), deux itérateurs infinis.
    - labellisés : (x, y) avec augmentation faible (petite translation)
    - non labellisés : (x_weak, x_strong)
    """
    weak = get_weak_transform(normalize=_normalize)
    strong = get_strong_transform(cfg["strong_aug"], cfg, normalize=_normalize)
    ds_l = LabeledDataset(train_set, idx_l, weak)
    ds_u = UnlabeledDataset(train_set, idx_u, weak, strong)
    loader_l = DataLoader(
        ds_l,
        batch_size=cfg["batch_size_l"],
        shuffle=True,
        drop_last=False,
    )
    loader_u = DataLoader(
        ds_u,
        batch_size=cfg["batch_size_u"],
        shuffle=True,
        drop_last=True,
        num_workers=cfg.get("num_workers", 2),
    )
    it_l = _infinite(loader_l)
    it_u = _infinite(loader_u)
    return it_l, it_u
