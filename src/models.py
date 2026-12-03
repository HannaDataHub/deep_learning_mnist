"""Modèle commun à TOUTES les méthodes (baseline, UDA, ablations) -> comparaison équitable.
Responsable : P1."""
import torch.nn as nn


class SmallCNN(nn.Module):
    """Petit CNN pour MNIST 28x28 (1 canal), ~60k paramètres.
    L'article utilise WRN-28-2 (1.5M params) sur CIFAR-10 : surdimensionné pour MNIST."""

    def __init__(self, n_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 7x7
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),                           # 1x1
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x):
        """Retourne des LOGITS (pas de softmax)."""
        return self.classifier(self.features(x))
