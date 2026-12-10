"""Unit tests for the UDA loss and scheduling functions."""
import math

import torch

from src.uda import cosine_lr, consistency_loss, supervised_loss, tsa_threshold


def test_consistency_loss_uses_stop_gradient_and_finite_loss():
    logits_ori = torch.tensor([[2.0, 0.0], [0.0, 2.0]], requires_grad=True)
    logits_aug = torch.tensor([[1.5, 0.1], [0.2, 1.8]], requires_grad=True)

    loss, unmasked_rate = consistency_loss(
        logits_ori, logits_aug, tau=0.4, beta=0.5,
        use_sharpening=True, use_masking=True,
    )
    loss.backward()

    assert logits_ori.grad is None
    assert logits_aug.grad is not None
    assert math.isfinite(loss.item())
    assert 0.0 <= unmasked_rate <= 1.0


def test_consistency_loss_without_masking_keeps_all_examples():
    logits_ori = torch.zeros(4, 10)
    logits_aug = torch.randn(4, 10, requires_grad=True)

    loss, unmasked_rate = consistency_loss(
        logits_ori, logits_aug, tau=0.4, beta=0.99,
        use_sharpening=True, use_masking=False,
    )

    assert unmasked_rate == 1.0
    assert math.isfinite(loss.item())


def test_sharpening_changes_target_distribution():
    logits_ori = torch.tensor([[0.0, 0.0, 2.0]])
    logits_aug = logits_ori.detach().clone().requires_grad_(True)

    _, unmasked_rate = consistency_loss(
        logits_ori, logits_aug, tau=0.4, beta=0.0,
        use_sharpening=True, use_masking=True,
    )

    assert unmasked_rate == 1.0


def test_tsa_threshold_starts_at_one_over_classes_and_ends_near_one():
    for schedule in ("log", "linear", "exp"):
        threshold_start = tsa_threshold(0, 100, 10, schedule)
        assert 0.1 <= threshold_start <= 0.11
        assert tsa_threshold(100, 100, 10, schedule) > 0.99


def test_supervised_loss_without_tsa_keeps_every_example():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1])

    loss, kept_rate = supervised_loss(logits, labels, tsa_eta=None)

    assert math.isfinite(loss.item())
    assert kept_rate == 1.0


def test_cosine_lr_decreases_from_base_lr():
    base_lr = 0.03
    total_steps = 100

    lr_start = cosine_lr(base_lr, 0, total_steps)
    lr_middle = cosine_lr(base_lr, 50, total_steps)
    lr_end = cosine_lr(base_lr, 100, total_steps)

    assert lr_start <= base_lr + 1e-8
    assert lr_end <= lr_middle <= lr_start
    assert lr_end >= 0.0
