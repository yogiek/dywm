"""
train_dywm.py -- DyWM (proposed): Dynamics-Weighted Mamba regularisation for domain-incremental medical image classification.
Same splits / seeds / orders / evaluation as every method (common.py); performance recipe RECIPE=max.

Penalty while learning task t:
    L = L_task + (lambda/2) * sum_{k<t} sum_{i in Omega} w_i^(k) * F~_i^(k) * (theta_i - theta*_i)^2
  F~^(k) : class-balanced true Fisher of task k (exact expectation over classes, non-augmented images),
           normalised per parameter group (embed, in_proj, conv1d, x_proj, dt_proj, A_log, D, out_proj, norm)
  w^(k)  : memory-length weights from tau = 1 / (mean Delta * |A|) of task k (dywm_core.py), exponent GAMMA;
           w * F~ is normalised per group again, so tau only redistributes importance within a group
  scale  : with group-normalised Fisher (mean 1 per parameter) useful lambda is ~1e-3 .. 1e3
           (lambda = 1e4 froze the model in the smoke test: penalty 282 vs CE 0.69)
  theta* : weights after task t-1;  Fisher terms are accumulated (sum over k)

Variants (ablations use the SAME recipe / lambda as DyWM):
  DyWM            SCOPE=full GAMMA=<tuned>      method name "dywm"
  DyWM w/o tau    SCOPE=full GAMMA=0            "dywm_notau"
  ViM-SSM-EWC     SCOPE=ssm  GAMMA=0            "vim_ssm_ewc"   (conv1d + A, B, C, Delta)
  ViM-Proj-EWC    SCOPE=proj GAMMA=0            "vim_proj_ewc"
  CLASS_BALANCED=0 (any variant)                name + "_nocb"   (standard Fisher, not class-balanced)
  (ViM-EWC = train_ewc.py on vim_base, ViM-FT = train_finetune.py)

  python train_dywm.py CASE=breast ORDER=1 SEED=0                       # lambda/gamma from configs (Optuna)
  python train_dywm.py CASE=breast ORDER=1 SEED=0 DYWM_LAMBDA=1 GAMMA=1 EPOCHS=2 TAG=smoke
  python train_dywm.py CASE=blood ORDER=2 SEED=0 GAMMA=0                 # DyWM w/o tau
"""
import os
import json
import time
import torch

import common as C
import dywm_core as D


# Result-folder name of a variant (results/<name>/...).
def method_name(scope, gamma, class_balanced=True):
    if scope == "full":
        name = "dywm" if float(gamma) != 0 else "dywm_notau"
    else:
        name = {"ssm": "vim_ssm_ewc", "proj": "vim_proj_ewc", "all": "vim_all_ewc"}[scope]
    return name if class_balanced else name + "_nocb"     # standard (not class-balanced) Fisher: RQ4 ablation


class DyWM(C.CLMethod):
    def __init__(self, lam, gamma=1.0, scope="full", clip_c=10.0, fisher_mode="true", class_balanced=True,
                 fisher_max=0, tau_max=2000, name=None):
        if scope not in D.SCOPES:
            raise SystemExit(f"SCOPE must be one of {list(D.SCOPES)}")
        self.lam, self.gamma, self.scope, self.c = float(lam), float(gamma), scope, float(clip_c)
        self.fisher_mode, self.class_balanced = fisher_mode, bool(class_balanced)
        self.fisher_max, self.tau_max = int(fisher_max), int(tau_max)
        self.name = name or method_name(scope, gamma, class_balanced)
        # F: accumulated weighted Fisher per parameter; star: anchor weights theta*; tau_log: tau percentiles per task
        self.F, self.star, self.tau_log = None, None, []

    def hparams(self):
        return {"lambda": self.lam, "gamma": self.gamma, "scope": self.scope,
                "groups": D.SCOPES[self.scope], "clip_c": self.c, "fisher": self.fisher_mode,
                "class_balanced_fisher": self.class_balanced, "fisher_max_samples": self.fisher_max or "all",
                "fisher_norm": "per group (mean 1)", "accumulation": "sum over tasks, anchor = previous task",
                "penalty": "(lambda/2) sum w F (theta-theta*)^2"}

    def setup(self, domains, loaders, classes, res_dir):
        self.nc, self.res_dir = len(classes), res_dir

    # Parameters covered by the penalty: trainable parameters whose group is in the chosen scope.
    def _names(self, model):
        keep = set(D.SCOPES[self.scope])
        return [n for n, p in model.named_parameters() if p.requires_grad and D.group_of(n) in keep]

    def begin_task(self, model, t, domain, loaders):
        if t == 0:
            names = self._names(model)
            tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
            per = {}
            for n, p in model.named_parameters():
                if n in names:
                    per[D.group_of(n)] = per.get(D.group_of(n), 0) + p.numel()
            n_par = sum(per.values())
            print(f"  [DyWM] scope={self.scope} gamma={self.gamma:g}: {n_par:,} params = {100 * n_par / tot:.1f}% "
                  f"of trainable; groups " + ", ".join(f"{g} {v / 1e6:.2f}M" for g, v in per.items()), flush=True)
        if self.F is not None:
            print(f"  [DyWM] task {t + 1}: penalty active (lambda={self.lam:g})", flush=True)

    # Quadratic penalty (lambda/2) * sum F * (theta - theta*)^2; inactive during the first task.
    def penalty(self, model, images, labels, outputs):
        if self.F is None or self.lam == 0:
            return None
        loss = 0.0
        for n, p in model.named_parameters():
            f = self.F.get(n)
            if f is not None:
                loss = loss + (f * (p - self.star[n]) ** 2).sum()
        return 0.5 * self.lam * loss

    # After every task except the last: compute the importance of each parameter for this task.
    def end_task(self, model, t, domain, loaders, is_last):
        if is_last:
            return
        t0 = time.time()
        names = set(self._names(model))
        print(f"  [DyWM] task {t + 1}: Fisher on {self.fisher_max or 'all'} training images "
              f"({self.fisher_mode}, class-balanced={self.class_balanced}) ...", flush=True)
        # 1) class-balanced true Fisher on the non-augmented training images, normalised per group
        Fk = D.group_normalise(D.fisher(model, loaders["train_noaug"].dataset, names, self.nc, self.fisher_mode,
                                        self.class_balanced, self.fisher_max, seed=1234 + t))
        if self.gamma != 0:
            # 2) memory length tau from the mean step size Delta (first TAU_MAX training images)
            dm = D.mean_delta(model, loaders["train_noaug"], self.tau_max)
            tau = D.tau_of(model, dm)
            # 3) DyWM weights w = (tau / GM(tau))^gamma, clipped, mean 1, multiplied into the Fisher
            W = D.dywm_weights(model, tau, self.gamma, self.c)
            for n in Fk:
                if n in W:
                    Fk[n] = Fk[n] * W[n]
            Fk = D.group_normalise(Fk)      # tau only REDISTRIBUTES importance inside a group: the group mean
                                            # stays 1, so gamma does not change the overall strength (lambda)
            lt = torch.cat([torch.log10(v.flatten()) for v in tau.values()])
            q = torch.quantile(lt.float(), torch.tensor([0.05, 0.5, 0.95], device=lt.device)).tolist()
            self.tau_log.append({"task": t + 1, "log10_tau_p5_p50_p95": q})
            print(f"  [DyWM] tau (tokens) p5/p50/p95 = {10 ** q[0]:.3g} / {10 ** q[1]:.3g} / {10 ** q[2]:.3g}",
                  flush=True)
        # 4) accumulate over tasks; the anchor is the model after the current task
        self.F = Fk if self.F is None else {n: self.F[n] + Fk[n] for n in Fk}
        self.star = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.F}
        stats = {}
        for n, f in self.F.items():
            g = D.group_of(n)
            s, k = stats.get(g, (0.0, 0))
            stats[g] = (s + f.sum().item(), k + f.numel())
        print("  [DyWM] accumulated weighted Fisher (mean per group): " +
              ", ".join(f"{g} {s / k:.3g}" for g, (s, k) in stats.items()) +
              f"  ({time.time() - t0:.0f}s)", flush=True)


# Value from the command line, otherwise the locked Optuna value in configs/<fname>[case][backbone].
def resolve(cfg, key, fname, field):
    if cfg[key] is not None:
        return float(cfg[key])
    path = os.path.join(C.CONFIG_DIR, fname)
    try:
        return float(json.load(open(path))[cfg["CASE"]][cfg["BACKBONE"]][field])
    except (FileNotFoundError, KeyError):
        raise SystemExit(f"No {field} for {cfg['CASE']}/{cfg['BACKBONE']} in {path}: run optuna_dywm.py "
                         f"or pass {key}=...")


if __name__ == "__main__":
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"BACKBONE": "vim_base", "SAVE_TASK_CKPT": True, "RECIPE": "max",
                     "DYWM_LAMBDA": None, "GAMMA": None, "SCOPE": "full", "CLIP_C": 10.0,
                     "FISHER_MODE": "true", "CLASS_BALANCED": True, "FISHER_MAX": 0, "TAU_MAX": 2000})
    cfg = C.parse_cli(defaults)
    lam = resolve(cfg, "DYWM_LAMBDA", "dywm.json", "lambda")
    # Ablations reuse the tuned lambda; the scope variants always use gamma = 0.
    gamma = resolve(cfg, "GAMMA", "dywm.json", "gamma") if cfg["SCOPE"] == "full" else 0.0
    if cfg["SCOPE"] != "full" and cfg["GAMMA"] not in (None, 0, 0.0):
        print("[WARN] GAMMA ignored: tau weighting is only defined for SCOPE=full")
    C.run_sequence(DyWM(lam, gamma, cfg["SCOPE"], cfg["CLIP_C"], cfg["FISHER_MODE"], cfg["CLASS_BALANCED"],
                        cfg["FISHER_MAX"], cfg["TAU_MAX"]), cfg)
