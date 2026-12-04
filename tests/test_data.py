"""Tests rapides (pytest) : splits corrects, stop-gradient, TSA. Lancer : pytest -q"""
import numpy as np
import torch

from src.data import split_labeled_unlabeled
from src.uda import consistency_loss, supervised_loss, tsa_threshold


def test_split_balanced_and_disjoint():
    targets = np.random.RandomState(0).randint(0, 10, 60000)
    idx_l, idx_u = split_labeled_unlabeled(targets, 100, seed=0)
    assert len(idx_l) == 100 and len(idx_u) == 59900
    assert np.all(np.bincount(targets[idx_l], minlength=10) == 10)   # 10 par classe
    assert len(set(idx_l) & set(idx_u)) == 0                          # pas de fuite
    idx_l2, _ = split_labeled_unlabeled(targets, 100, seed=0)
    assert np.array_equal(idx_l, idx_l2)                              # reproductible


def test_consistency_no_grad_on_original_branch():
    lo = torch.randn(8, 10, requires_grad=True)
    la = torch.randn(8, 10, requires_grad=True)
    loss, _ = consistency_loss(lo, la, beta=0.0)
    loss.backward()
    assert lo.grad is None and la.grad is not None                    # stop-gradient OK


def test_masking_all_masked_gives_zero():
    lo = torch.zeros(8, 10)                                           # distribution uniforme : confiance 0.1
    la = torch.randn(8, 10, requires_grad=True)
    loss, rate = consistency_loss(lo, la, beta=0.8)
    assert rate == 0.0 and loss.item() == 0.0


def test_tsa_threshold_bounds():
    for sch in ["log", "linear", "exp"]:
        assert tsa_threshold(0, 1000, 10, sch) >= 0.1
        # log atteint 1 - e^-5 (soit eta ~ 0.994) à la fin, linear et exp atteignent 1 exactement
        assert tsa_threshold(1000, 1000, 10, sch) > 0.99
    assert abs(tsa_threshold(1000, 1000, 10, "linear") - 1.0) < 1e-6
    assert abs(tsa_threshold(1000, 1000, 10, "exp") - 1.0) < 1e-6


def test_supervised_loss_tsa_removes_confident():
    logits = torch.tensor([[10.0, 0, 0], [0, 0, 0.0]])
    y = torch.tensor([0, 0])
    _, kept = supervised_loss(logits, y, tsa_eta=0.5)
    assert kept == 0.5                                                # le 1er exemple (p~1) est retiré
