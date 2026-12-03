"""Baseline supervisé : réseau entraîné UNIQUEMENT sur les 100 exemples labellisés.
Responsable : P1.
Usage : python -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=weak
"""
import argparse

import torch
import torch.nn.functional as F

from src.data import get_baseline_loader, get_test_loader, load_mnist, split_labeled_unlabeled
from src.evaluate import evaluate
from src.models import SmallCNN
from src.uda import cosine_lr
from src.utils import get_device, merge_configs, save_results, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="surcharges clé=valeur")
    args = ap.parse_args()

    cfg = merge_configs(args.config, overrides=args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    device = get_device()

    train_set, test_set = load_mnist(cfg["data_root"])
    idx_l, _ = split_labeled_unlabeled(train_set.targets.numpy(), cfg["n_labeled"], cfg["seed"])
    it_l = get_baseline_loader(train_set, idx_l, cfg["aug"], cfg["batch_size"], cfg)
    test_loader = get_test_loader(test_set)

    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                          nesterov=True, weight_decay=cfg["weight_decay"])

    history = []
    for step in range(1, cfg["steps"] + 1):
        model.train()
        for g in opt.param_groups:
            g["lr"] = cosine_lr(cfg["lr"], step, cfg["steps"])
        x, y = next(it_l)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()

        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            res = evaluate(model, test_loader, device)
            history.append({"step": step, "loss": loss.item(), "test_error": res["error"]})
            print(f"[baseline aug={cfg['aug']} seed={cfg['seed']}] step {step} loss {loss.item():.3f} test_err {res['error']:.2f}%")

    # IMPORTANT : on rapporte l'erreur au DERNIER step (pas le meilleur step sur le test = fuite d'information)
    final = evaluate(model, test_loader, device)
    save_results(cfg["out_dir"], f"{cfg['aug']}_seed{cfg['seed']}", cfg, history, final)


if __name__ == "__main__":
    main()
