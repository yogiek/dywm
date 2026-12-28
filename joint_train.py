#!/usr/bin/env python3
"""
joint_train.py  --  ViM joint training: upper reference (not a continual-learning method; Bab 3.5, tab:pembanding).

One model is trained ONCE on the union of the training splits of ALL domains of a case, with exactly the same
pipeline as every other method (common.py): same split manifests (per seed), same backbone, same "max" recipe
(AdamW, online augmentation, ReduceLROnPlateau, grad clipping, class-weighted CE 1/sqrt(n_c) computed on the
pooled training set, values from configs/recipe.json[case][backbone]), batch 16, at most 300 epochs, early
stopping with patience 25. Early stopping and the LR scheduler follow the MEAN of the per-domain validation
macro-F1 (each domain counts equally, like the Avg metric), not the pooled validation set.

The final model is evaluated on the test (and val) split of every domain. Domain order does not matter, so
there is one run per (case, seed): 3 cases x 3 seeds = 9 runs, stored as ORDER=1:
  results/joint/<backbone>/<case>/o1/s<seed>/summary.json      (common.py format; read by aggregate_results.py)
  results/joint/<backbone>/<case>/o1/s<seed>/preds/t<T>_<domain>.npz
  saved_models/joint/<backbone>/<case>/o1/s<seed>/final.pth
In summary.json every row of the R matrix holds the same (final) evaluation, so "average" = mean macro-F1 over
domains and forgetting = BWT = 0 by construction; the key "joint": true marks this. Report only Avg (and the
per-domain values) for joint training.

Resume: a killed run continues inside training from saved_models/.../resume_task.pt (written every RESUME_MIN
minutes), as for the other methods. A finished run (summary.json present) is skipped.

Usage (Vision Mamba environment, in the repository root):
  python joint_train.py CASE=blood SEED=0
  for c in blood breast skin; do for s in 0 1 2; do python joint_train.py CASE=$c SEED=$s; done; done
  CUDA_VISIBLE_DEVICES=1 python joint_train.py CASE=breast SEED=2       # one run per GPU in parallel
Options (KEY=VALUE, as in the other scripts): BACKBONE=vim_base RECIPE=max EPOCHS=300 PATIENCE=25 BATCH=16 ...
"""
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

import common as C


class JointTraining(C.CLMethod):
    name = "joint"

    def hparams(self):
        return {"type": "joint training (upper reference, not CL)",
                "early_stopping": "mean per-domain val macro-F1"}


# Validation over several domains: early stopping / LR scheduling follow the MEAN per-domain macro-F1.
class MultiVal:
    """Validation over several domains; common._val_pass is patched to average over them."""

    def __init__(self, loaders):
        self.loaders = loaders


_orig_val_pass = C._val_pass


def _val_pass_joint(method, model, loader, num_classes):
    if isinstance(loader, MultiVal):
        res = [_orig_val_pass(method, model, l, num_classes) for l in loader.loaders]
        return tuple(float(np.mean([r[i] for r in res])) for i in range(3))   # loss, acc, macro-F1 (means)
    return _orig_val_pass(method, model, loader, num_classes)


# Patch the shared validation pass so that train_task() accepts a MultiVal loader unchanged.
C._val_pass = _val_pass_joint


def joint_loaders(run):
    """Training loader on the union of all domains' training splits (augmented), MultiVal for validation."""
    if run.cfg.get("SAMPLER", "none") != "none":
        raise SystemExit("joint_train.py supports SAMPLER=none only (as used by all methods)")
    first = run.loaders[run.domains[0]]["train"].dataset
    ds = C.ManifestDataset.__new__(C.ManifestDataset)
    ds.root = None
    # union of the training splits of all domains of the case (same augmentation)
    ds.samples = [s for d in run.domains for s in run.loaders[d]["train"].dataset.samples]
    ds.transform = first.transform                                        # same augmentation for all domains
    g = torch.Generator()
    g.manual_seed(run.seed)
    train = DataLoader(ds, batch_size=run.cfg["BATCH"], shuffle=True, num_workers=C.NUM_WORKERS,
                       pin_memory=torch.cuda.is_available(), generator=g)
    return {"train": train, "val": MultiVal([run.loaders[d]["val"] for d in run.domains])}


def _train(run, method):
    cfg = run.cfg
    run.header("JOINT TRAINING (all domains at once) + EVALUATION")
    jl = joint_loaders(run)
    print(f" Joint training set: {len(jl['train'].dataset)} images from {len(run.domains)} domains "
          f"({', '.join(run.domains)}); early stopping on mean per-domain val macro-F1")
    use_resume = bool(cfg.get("RESUME", True)) and bool(cfg.get("SAVE_CKPT", True))
    os.makedirs(run.ckpt_dir, exist_ok=True)
    task_path = os.path.join(run.ckpt_dir, "resume_task.pt")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    info = C.train_task(method, run.model, jl, cfg, run.C,
                        resume_path=task_path if use_resume else None,
                        resume_sig={**C._resume_sig(cfg, method), "task": "joint", "domains": run.domains})
    C.save_curves(info["history"], info["best_epoch"], f"joint {run.backbone} | {run.case} s{run.seed}",
                  os.path.join(run.res_dir, "figs", "joint"))
    peak = C._peak_mb()
    info.update({"task": "joint", "domain": "+".join(run.domains), "peak_gpu_mem_mb": peak})
    if cfg.get("SAVE_CKPT", True):
        torch.save(run.model.state_dict(), os.path.join(run.ckpt_dir, "final.pth"))
    # evaluate the final model once (row T-1), then copy that row to all rows of R
    T = run.T
    # Evaluate the final model once and copy that row to every row of R:
    # forgetting = BWT = 0 by construction (joint training is an upper reference, not a CL method).
    run.evaluate(T - 1)
    for s in ("val", "test"):
        for k in C.METRICS:
            for t in range(T - 1):
                run.R[s][k][t] = list(run.R[s][k][T - 1])
    summary = run.finish([info], peak, evaluated_from="joint training: one model on all domains, evaluated once")
    summary["joint"] = True
    summary["note"] = ("Joint training upper reference: every row of R is the same final evaluation; "
                       "forgetting/BWT are 0 by construction and are not reported.")
    tmp = run.summary_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(tmp, run.summary_path)
    if os.path.exists(task_path):
        os.remove(task_path)
    print(f" Joint training: Avg test macro-F1 over domains = {summary['cl']['test']['f1_macro']['average']:.2f}")
    return summary


def main():
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"BACKBONE": "vim_base", "RECIPE": "max", "SAVE_CKPT": True})
    cfg = C.parse_cli(defaults)
    # One run per (case, seed), stored under order 1.
    cfg["ORDER"] = 1                       # order is irrelevant for joint training
    method = JointTraining()
    run = C._Run(method, cfg)
    if os.path.exists(run.summary_path):
        print(f"[SKIP] already done: {run.summary_path}")
        return
    resuming = os.path.exists(os.path.join(run.ckpt_dir, "resume_task.pt"))
    if resuming:
        with open(os.path.join(run.res_dir, "log.txt"), "a") as fh:
            fh.write("\n\n########## RESUMED ##########\n")
    C._with_log(run, "log.txt", lambda: _train(run, method), mode="a" if resuming else "w")


if __name__ == "__main__":
    sys.exit(main())
