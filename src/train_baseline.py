"""Baseline supervisé : réseau entraîné UNIQUEMENT sur les 100 exemples labellisés.
Responsable : P1.
Usage : python -m src.train_baseline --config configs/baseline.yaml --seed 0 --set aug=weak

Chronométrage (pour le budget de calcul) : chaque ligne de l'historique contient `train_time_s`
(temps d'entraînement cumulé, évaluations exclues) et `s_per_step`. Le résultat final contient
`setup_time_s`, `train_time_s`, `eval_time_s`, `total_time_s` et `s_per_step`.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from src.data import get_baseline_loader, get_test_loader, load_mnist, split_labeled_unlabeled
from src.evaluate import evaluate
from src.models import SmallCNN
from src.uda import cosine_lr
from src.utils import get_device, merge_configs, save_results, set_seed


def now(device) -> float:
    """Heure courante en secondes. Sur GPU on attend la fin des calculs en cours (asynchrones),
    sinon le chronomètre sous-estimerait le temps réel."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def main():
    """Entraîne une baseline, évalue le dernier step et sauvegarde le run."""
    t_script = time.perf_counter()          # début du script (pour mesurer la préparation)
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

    history, T = [], cfg["steps"]
    t0 = now(device)                         # début de la boucle d'entraînement
    setup_time = t0 - t_script               # chargement MNIST + création du modèle et du loader
    eval_time = 0.0                          # temps cumulé passé dans les évaluations
    for step in range(1, T + 1):
        model.train()
        for g in opt.param_groups:
            g["lr"] = cosine_lr(cfg["lr"], step, T)
        x, y = next(it_l)
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % cfg["eval_every"] == 0 or step == T:
            t_eval = now(device)
            train_time = (t_eval - t0) - eval_time        # temps d'entraînement cumulé, évaluations exclues
            res = evaluate(model, test_loader, device)
            eval_time += now(device) - t_eval
            history.append({"step": step, "loss": loss.item(), "test_error": res["error"],
                            "train_time_s": train_time, "s_per_step": train_time / step})
            print(f"[baseline aug={cfg['aug']} seed={cfg['seed']}] step {step} loss {loss.item():.3f} "
                  f"test_err {res['error']:.2f}% | {train_time / step * 1000:.1f} ms/step")

    # --- bilan du chronométrage ---
    total_loop = now(device) - t0
    train_time = total_loop - eval_time

    # IMPORTANT : on rapporte l'erreur au DERNIER step (pas le meilleur step sur le test = fuite d'information)
    final = evaluate(model, test_loader, device)
    final.update({"setup_time_s": setup_time, "train_time_s": train_time, "eval_time_s": eval_time,
                  "total_time_s": now(device) - t_script, "s_per_step": train_time / T})
    print(f"[baseline aug={cfg['aug']} seed={cfg['seed']}] temps : préparation {setup_time:.1f}s | "
          f"entraînement {train_time:.1f}s ({train_time / T * 1000:.1f} ms/step) | évaluations {eval_time:.1f}s | "
          f"total {final['total_time_s']:.1f}s")
    save_results(cfg["out_dir"], f"{cfg['aug']}_seed{cfg['seed']}", cfg, history, final)


if __name__ == "__main__":
    main()
