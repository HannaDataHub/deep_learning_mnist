"""Entraînement UDA (Eq. 1 de l'article) : perte supervisée (+TSA) + lambda * perte de consistance.
Responsable : P3.
Usage : python -m src.train_uda --config configs/uda_default.yaml --seed 0
        python -m src.train_uda --config configs/uda_default.yaml --ablation configs/ablations/no_tsa.yaml --seed 0
"""
import argparse

import numpy as np
import torch

from src.data import get_test_loader, get_uda_loaders, load_mnist, split_labeled_unlabeled
from src.evaluate import evaluate
from src.models import SmallCNN
from src.uda import consistency_loss, cosine_lr, supervised_loss, tsa_threshold
from src.utils import EMA, get_device, merge_configs, save_results, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/uda_default.yaml")
    ap.add_argument("--ablation", default=None, help="yaml de surcharge (configs/ablations/*.yaml)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="surcharges clé=valeur")
    args = ap.parse_args()

    cfg = merge_configs(args.config, args.ablation, args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg["seed"])
    device = get_device()

    # --- données ---
    train_set, test_set = load_mnist(cfg["data_root"])
    idx_l, idx_u = split_labeled_unlabeled(train_set.targets.numpy(), cfg["n_labeled"], cfg["seed"])
    if cfg.get("n_unlabeled"):   # ablation : réduire la quantité de non-labellisé (Table 6 de l'article)
        idx_u = np.random.RandomState(cfg["seed"]).choice(idx_u, cfg["n_unlabeled"], replace=False)
    it_l, it_u = get_uda_loaders(train_set, idx_l, idx_u, cfg)
    test_loader = get_test_loader(test_set)

    # --- modèle / optimiseur ---
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                          nesterov=True, weight_decay=cfg["weight_decay"])
    ema = EMA(model, cfg["ema_decay"]) if cfg["ema_decay"] > 0 else None

    history, T = [], cfg["steps"]
    for step in range(1, T + 1):
        model.train()
        if cfg["cosine_schedule"]:
            for g in opt.param_groups:
                g["lr"] = cosine_lr(cfg["lr"], step, T)

        # --- batch labellisé et batch non labellisé ---
        x_l, y_l = next(it_l)
        x_ori, x_aug = next(it_u)
        x_l, y_l = x_l.to(device), y_l.to(device)
        x_ori, x_aug = x_ori.to(device), x_aug.to(device)

        # --- perte supervisée (avec TSA optionnel) ---
        eta = tsa_threshold(step, T, 10, cfg["tsa"]) if cfg["tsa"] != "none" else None
        loss_sup, kept = supervised_loss(model(x_l), y_l, eta)

        # --- perte de consistance ---
        # TODO P3 : BatchNorm. Ici on fait 2 forward séparés (ori puis aug). Alternative : concaténer
        # [x_l, x_ori, x_aug] en un seul forward (comme le code officiel). A tester si instable.
        with torch.no_grad():
            logits_ori = model(x_ori)          # cible : sans gradient
        logits_aug = model(x_aug)
        loss_uda, unmasked = consistency_loss(
            logits_ori, logits_aug, cfg["tau"], cfg["beta"], cfg["use_sharpening"], cfg["use_masking"])

        loss = loss_sup + cfg["lambda_u"] * loss_uda
        opt.zero_grad(); loss.backward(); opt.step()
        if ema:
            ema.update(model)

        # --- logging / évaluation ---
        if step % cfg["eval_every"] == 0 or step == T:
            eval_model = ema.shadow if ema else model
            res = evaluate(eval_model, test_loader, device)
            row = {"step": step, "loss_sup": loss_sup.item(), "loss_uda": loss_uda.item(),
                   "unmasked_rate": unmasked, "tsa_kept_rate": kept, "test_error": res["error"]}
            history.append(row)
            print(f"[UDA seed={cfg['seed']}] " + " | ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    # IMPORTANT : erreur au DERNIER step (pas de sélection du meilleur step sur le test)
    final = evaluate(ema.shadow if ema else model, test_loader, device)
    name = (args.ablation.split("/")[-1].replace(".yaml", "") if args.ablation else "uda") + f"_seed{cfg['seed']}"
    save_results(cfg["out_dir"], name, cfg, history, final)


if __name__ == "__main__":
    main()
