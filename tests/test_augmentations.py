import random

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.augmentations import (ALL_OPS, OPS, AddGaussianNoise, RandAugmentMNIST,
                               get_strong_transform, ops_subset)

NORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])


def _img():
    rng = np.random.RandomState(0)
    return Image.fromarray((rng.rand(28, 28) * 255).astype(np.uint8), mode="L")


@pytest.mark.parametrize("name", list(ALL_OPS))
@pytest.mark.parametrize("m", [1, 5, 9])
def test_each_op_keeps_format(name, m):
    out = ALL_OPS[name](_img(), m)
    assert out.size == (28, 28) and out.mode == "L"


@pytest.mark.parametrize("ops", list(OPS))
def test_randaugment_keeps_format(ops):
    out = RandAugmentMNIST(ops=ops, p=1.0)(_img())
    assert out.size == (28, 28) and out.mode == "L"


def test_randaugment_reproducible():
    ra = RandAugmentMNIST(ops="rich", p=1.0)
    random.seed(1); a = np.array(ra(_img()))
    random.seed(1); b = np.array(ra(_img()))
    assert np.array_equal(a, b)


def test_ops_subset():
    assert len(ops_subset(5)) == 5


def test_gaussian_noise_shape():
    x = torch.zeros(1, 28, 28)
    assert AddGaussianNoise(0.3)(x).shape == x.shape


@pytest.mark.parametrize("kind", ["randaugment", "gaussian", "weak"])
def test_strong_transform_returns_tensor(kind):
    out = get_strong_transform(kind, {}, NORM)(_img())
    assert out.shape == (1, 28, 28)