"""
train_ewc.py -- EWC baseline (Kirkpatrick et al., 2017, PNAS), original formulation:

  L(theta) = L_CE(theta) + sum_{k < t} (lambda/2) * sum_i F_i^(k) (theta_i - theta*_{k,i})^2

  * one SEPARATE quadratic penalty per previous task k, each with its own anchor
    theta*_k and its own Fisher F^(k) (the paper's multi-task form; NOT online-EWC)
  * F^(k): diagonal Fisher on task k's training set, labels SAMPLED from the model's
    predictive distribution p_theta(y|x) (true Fisher, Monte-Carlo, 1 sample per image)
  * CNN / ResNet50 baselines: "standard" recipe (no class weighting, no augmentation, no scheduler,
    no weight decay). ViM-EWC (BACKBONE=vim_base RECIPE=max, see run_vim.sh) uses the same tuned recipe
    as DyWM, so that only the regulariser differs.

Usage (one full sequence = all tasks of one case/order/seed):
  python train_ewc.py BACKBONE=cnn CASE=breast ORDER=1 SEED=0
  python train_ewc.py BACKBONE=resnet50 CASE=skin ORDER=2 SEED=2
  python train_ewc.py BACKBONE=vim_base RECIPE=max CASE=blood ORDER=1 SEED=0     # ViM-EWC

lambda: taken from configs/ewc_lambda.json (written by select_lambda.py) unless
EWC_LAMBDA=... is given. Grid runs: GRID=1 EWC_LAMBDA=100 (saved as ewc_grid_lam100).
"""
import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import common as C


class EWC(C.CLMethod):
    name = "ewc"

    def __init__(self, lam, fisher_max=0):
        self.lam = float(lam)
        self.fisher_max = int(fisher_max)   # 0 = use the whole training set
        # one (anchor, Fisher) pair per finished task: separate penalties (multi-task EWC)
        self.tasks = []                     # list of (theta_star, fisher)

    def hparams(self):
        return {"lambda": self.lam, "fisher": "true (sampled y ~ p(y|x))",
                "fisher_max_samples": self.fisher_max or "all", "penalty": "per-task (original)"}

    def penalty(self, model, images, labels, outputs):
        if not self.tasks or self.lam == 0:
            return None
        total = 0.0
        params = dict(model.named_parameters())
        # sum of the quadratic penalties of all previous tasks
        for star, fisher in self.tasks:
            for n, F in fisher.items():
                total = total + (F * (params[n] - star[n]) ** 2).sum()
        return (self.lam / 2.0) * total

    def end_task(self, model, t, domain, loaders, is_last):
        if is_last:
            return                           # no later task needs this Fisher
        t0 = time.time()
        # Fisher on the non-augmented training images, one image at a time
        ds = loaders.get("train_noaug", loaders["train"]).dataset   # never the augmented view
        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=C.NUM_WORKERS)
        model.eval()
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        fisher = {n: torch.zeros_like(p) for n, p in named}
        g = torch.Generator(device="cpu")
        g.manual_seed(1234 + t)
        n_seen = 0
        for x, _ in dl:
            x = x.to(C.DEVICE)
            model.zero_grad(set_to_none=True)
            logits = model(x)
            with torch.no_grad():
                probs = torch.softmax(logits, 1).cpu()
                # label sampled from the model's own prediction (Monte-Carlo true Fisher, 1 sample)
                y = torch.multinomial(probs, 1, generator=g).squeeze(1).to(C.DEVICE)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            for n, p in named:
                if p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2
            n_seen += 1
            if self.fisher_max and n_seen >= self.fisher_max:
                break
        for n in fisher:
            # average over images
            fisher[n] /= max(n_seen, 1)
        model.zero_grad(set_to_none=True)
        star = {n: p.detach().clone() for n, p in named}
        self.tasks.append((star, fisher))
        fmean = torch.cat([f.flatten() for f in fisher.values()]).mean().item()
        print(f"  [EWC] Fisher of task {t + 1} on {n_seen} samples "
              f"(mean F = {fmean:.3e}, {time.time() - t0:.1f}s)", flush=True)


# lambda from the command line, otherwise the locked value of select_lambda.py.
def resolve_lambda(cfg):
    if cfg["EWC_LAMBDA"] is not None:
        return float(cfg["EWC_LAMBDA"])
    path = os.path.join(C.CONFIG_DIR, "ewc_lambda.json")
    if not os.path.exists(path):
        raise SystemExit(f"No EWC_LAMBDA given and {path} not found. Run the lambda grid "
                         f"and select_lambda.py first (see run_ewc.sh).")
    table = json.load(open(path))
    try:
        return float(table[cfg["CASE"]][cfg["BACKBONE"]]["lambda"])
    except KeyError:
        raise SystemExit(f"{path} has no lambda for case={cfg['CASE']} backbone={cfg['BACKBONE']}")


if __name__ == "__main__":
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"EWC_LAMBDA": None, "FISHER_MAX": 0, "GRID": False})
    cfg = C.parse_cli(defaults)
    lam = resolve_lambda(cfg)
    # lambda-grid run: separate folder (ewc_grid_lam<lambda>), no checkpoints
    if cfg["GRID"]:
        cfg["TAG"] = f"grid_lam{lam:g}"
        cfg["SAVE_CKPT"] = False
    C.run_sequence(EWC(lam, cfg["FISHER_MAX"]), cfg)
