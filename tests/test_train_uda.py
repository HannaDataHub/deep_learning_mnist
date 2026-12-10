"""Smoke test for the UDA training entry point."""
import json
import sys
from types import SimpleNamespace

import torch

import src.train_uda as train_uda


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = torch.nn.Flatten()
        self.linear = torch.nn.Linear(28 * 28, 10)

    def forward(self, x):
        return self.linear(self.flatten(x))


def test_train_uda_runs_two_steps_and_writes_result(tmp_path, monkeypatch):
    cfg = {
        "seed": 0,
        "n_labeled": 100,
        "n_unlabeled": None,
        "data_root": "data",
        "steps": 2,
        "batch_size_l": 4,
        "batch_size_u": 4,
        "lr": 0.03,
        "momentum": 0.9,
        "weight_decay": 5e-4,
        "cosine_schedule": True,
        "lambda_u": 1.0,
        "tau": 0.4,
        "beta": 0.8,
        "use_masking": True,
        "use_sharpening": True,
        "tsa": "exp",
        "ema_decay": 0.0,
        "eval_every": 1,
        "out_dir": str(tmp_path),
    }

    train_set = SimpleNamespace(targets=torch.tensor([0, 1, 2, 3]))
    test_set = object()

    monkeypatch.setattr(train_uda, "merge_configs", lambda *args: cfg.copy())
    monkeypatch.setattr(train_uda, "set_seed", lambda seed: None)
    monkeypatch.setattr(train_uda, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(train_uda, "load_mnist", lambda root: (train_set, test_set))
    monkeypatch.setattr(
        train_uda,
        "split_labeled_unlabeled",
        lambda targets, n_labeled, seed: (
            __import__("numpy").array([0, 1]),
            __import__("numpy").array([2, 3]),
        ),
    )
    monkeypatch.setattr(train_uda, "get_test_loader", lambda test_set: object())
    monkeypatch.setattr(train_uda, "SmallCNN", TinyModel)

    batch_l = (torch.randn(4, 1, 28, 28), torch.tensor([0, 1, 2, 3]))
    batch_u = (torch.randn(4, 1, 28, 28), torch.randn(4, 1, 28, 28))

    monkeypatch.setattr(
        train_uda,
        "get_uda_loaders",
        lambda train_set, idx_l, idx_u, config: (
            iter([batch_l, batch_l]),
            iter([batch_u, batch_u]),
        ),
    )
    monkeypatch.setattr(
        train_uda,
        "evaluate",
        lambda model, loader, device: {"error": 10.0},
    )

    monkeypatch.setattr(sys, "argv", ["train_uda", "--seed", "0"])

    train_uda.main()

    result_path = tmp_path / "uda_seed0.json"
    assert result_path.exists()

    with result_path.open() as result_file:
        result = json.load(result_file)

    assert len(result["history"]) == 2
    assert result["final"]["error"] == 10.0
    assert all(0.0 <= row["unmasked_rate"] <= 1.0 for row in result["history"])
