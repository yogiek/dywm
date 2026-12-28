#!/usr/bin/env python3
"""
measure_efficiency.py  --  computational cost of one CL method on ONE GPU (step-level benchmark).

Runs the method's OWN training script (train_*.py, unchanged) for one block (default blood, order 1,
seed 0) in a short "benchmark" mode, so every method is measured with its own code, recipe and batch size
on the same, otherwise idle GPU:

  * training step   : the real training loop of common.train_task, but only WARMUP + STEPS batches per task
                      (batches pre-loaded in memory, so disk reading is not timed). Reports ms per step
                      (forward + loss + penalty + backward + optimizer + the method's hooks), images/s and
                      peak GPU memory. Measured in every task, so penalties that grow with the number of
                      tasks (EWC, LwF teacher, ...) are included.
  * end of task     : the method's end_task in FULL (Fisher, covariances + SVD, K-Means, ...): seconds.
  * extra phases    : post_train (PackNet retraining, GC2 pruning + stage 2) with the same short loop.
  * inference       : the method's own forward_eval after the last task (domain-agnostic path, e.g. GC2 tries
                      every subnetwork, S-Prompts selects a prompt first): latency at batch 1 and throughput
                      at batch 64 on random input, and peak memory.
  * size            : parameters of the model after the last task, parameters trained in the last task, and
                      the memory of everything the method stores between tasks (Fisher, anchors, masks,
                      prompts, covariances, old heads, ...).
  * estimated full training time on THIS GPU: the epoch counts of the real run (its summary.json) x the
                      measured step and validation times + the measured end-of-task times.
                      This removes the effect of the different GPUs the runs were trained on.

Nothing of the real results is touched: the benchmark run is stored under the tag <method>_effbench (deleted
and re-created every time), no checkpoints are written, and no evaluation pass is run.

Usage (in the repository root, in the environment the method was TRAINED with, on an idle GPU):
  CUDA_VISIBLE_DEVICES=1 python measure_efficiency.py SCRIPT=train_ewc.py BACKBONE=resnet50
  CUDA_VISIBLE_DEVICES=1 python measure_efficiency.py SCRIPT=train_gc2.py
  CUDA_VISIBLE_DEVICES=1 python measure_efficiency.py SCRIPT=train_mambacl.py
Options: CASE=blood ORDER=1 SEED=0 STEPS=30 WARMUP=10 OUT=results/efficiency ORIG_TAG=<tag of the real runs>
         Any other KEY=VALUE is passed to the training script unchanged (e.g. BACKBONE=cnn).
Output : <OUT>/<tag>__<backbone>__<case>.json  and a short table on screen.
"""
import functools
import json
import math
import os
import runpy
import shutil
import sys
import time

import torch

# Options read by this script; every other KEY=VALUE goes to the training script.
OWN_KEYS = {"SCRIPT", "STEPS", "WARMUP", "OUT", "ORIG_TAG", "INFER_BATCH", "INFER_ITERS"}


def parse_own(argv):
    own, rest = {"STEPS": 30, "WARMUP": 10, "OUT": os.path.join("results", "efficiency"), "ORIG_TAG": "",
                 "INFER_BATCH": 64, "INFER_ITERS": 50}, []
    for tok in argv:
        k, _, v = tok.partition("=")
        if k.upper() in OWN_KEYS:
            own[k.upper()] = type(own.get(k.upper(), ""))(v) if k.upper() in own else v
        else:
            rest.append(tok)
    if "SCRIPT" not in own:
        raise SystemExit(__doc__)
    keys = {t.split("=", 1)[0].upper() for t in rest}
    for k, v in (("CASE", "blood"), ("ORDER", "1"), ("SEED", "0")):
        if k not in keys:
            rest.append(f"{k}={v}")
    # benchmark mode: separate tag, no checkpoints, no resume, no evaluation pass
    rest += ["TAG=effbench", "SAVE_CKPT=0", "SAVE_TASK_CKPT=0", "RESUME=0", "EVAL=0"]
    if os.path.basename(own["SCRIPT"]) == "train_gc2.py" and "S2_EPOCHS" not in keys:
        rest.append("S2_EPOCHS=1")          # one short stage-2 epoch is timed; the real count comes from summary.json
    return own, rest


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def tensor_bytes(obj, seen=None):
    """bytes of all tensors reachable from obj (dict / list / tuple / nn.Module / tensor)"""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, torch.nn.Module):
        return sum(tensor_bytes(v, seen) for v in obj.state_dict().values())
    if isinstance(obj, dict):
        return sum(tensor_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(tensor_bytes(v, seen) for v in obj)
    return 0


# Batches kept in memory so that disk reading is not part of the timed step.
class Preloaded:
    """first n batches of a training loader, kept in memory (the loop still calls .to(DEVICE))"""

    def __init__(self, loader, n):
        self.dataset, self.generator, self.sampler = loader.dataset, None, None
        self.batches = []
        while len(self.batches) < n:
            for b in loader:
                self.batches.append(b)
                if len(self.batches) >= n:
                    break

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)


def main():
    own, rest = parse_own(sys.argv[1:])
    script = own["SCRIPT"]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    import common as C

    B = {"phases": [], "end_task": {}, "post_wall": {}, "post_ret": {}, "cur": 0, "in_post": False, "val": []}
    orig_train_task, orig_val, orig_run_sequence, orig_train_seq = (C.train_task, C._val_pass, C.run_sequence,
                                                                    C._train_sequence)

    def val_pass(method, model, loader, num_classes):
        sync()
        t0 = time.perf_counter()
        r = orig_val(method, model, loader, num_classes)
        sync()
        B["val"].append(time.perf_counter() - t0)
        return r

    # Replacement of common.train_task: one short epoch of WARMUP + STEPS pre-loaded batches, timed per step.
    def train_task(method, model, loaders, cfg, num_classes, resume_path=None, resume_sig=None):
        real = loaders["train"]
        n_batches = loaders.get("_n_train_batches", len(real))
        pre = Preloaded(real, own["WARMUP"] + own["STEPS"])
        lo = dict(loaders)
        lo["train"] = pre
        cfg2 = dict(cfg)
        cfg2["EPOCHS"], cfg2["PATIENCE"] = 1, 10 ** 6
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        stamps = []
        inner = method.after_step

        # time stamp after every optimizer step (GPU-synchronised)
        def after_step(m):
            r = inner(m)
            sync()
            stamps.append(time.perf_counter())
            return r
        method.after_step = after_step
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        nval = len(B["val"])
        try:
            info = orig_train_task(method, model, lo, cfg2, num_classes)   # works with old and new common.py
        finally:
            del method.after_step                         # back to the class method
        d = [b - a for a, b in zip(stamps[:-1], stamps[1:])][own["WARMUP"] - 1:]
        step = sum(d) / max(len(d), 1)
        bs = pre.batches[0][0].shape[0]
        B["phases"].append({"task": B["cur"] + 1, "phase": "post" if B["in_post"] else "train",
                            "n_train_batches": n_batches, "batch": bs, "steps_timed": len(d),
                            "step_ms": 1000 * step, "images_per_s": bs / step if step else None,
                            "val_sec": B["val"][nval] if len(B["val"]) > nval else None,
                            "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
                            "trainable_params": trainable})
        p = B["phases"][-1]
        print(f" [EFF] task {p['task']} {p['phase']}: {p['step_ms']:.1f} ms/step (batch {bs}), "
              f"peak {p['peak_mb'] or 0:.0f} MB, {trainable:,} trainable", flush=True)
        return info

    # Time begin_task / post_train / end_task of the method (end_task = Fisher, covariances, ...).
    def wrap_method(method):
        def timed(name, fn):
            @functools.wraps(fn)
            def w(*a, **k):
                if name == "begin_task":
                    B["cur"] = a[1]
                if name == "post_train":
                    B["in_post"] = True
                    a = list(a)
                    lo = dict(a[3])
                    lo["train"] = Preloaded(lo["train"], own["WARMUP"] + own["STEPS"])
                    lo["_n_train_batches"] = len(a[3]["train"])
                    a[3] = lo
                sync()
                t0 = time.perf_counter()
                ret = None
                try:
                    ret = fn(*a, **k)
                    return ret
                finally:
                    sync()
                    dt = time.perf_counter() - t0
                    if name == "end_task":
                        B["end_task"][B["cur"] + 1] = dt
                    if name == "post_train":
                        B["post_wall"][B["cur"] + 1] = dt
                        B["post_ret"][B["cur"] + 1] = ret
                        B["in_post"] = False
            return w
        for name in ("begin_task", "post_train", "end_task"):
            setattr(method, name, timed(name, getattr(method, name)))
        return method

    def run_sequence(method, cfg):
        B["method"] = method
        tag = method.name + "_effbench"
        sub = os.path.join(tag, cfg["BACKBONE"], cfg["CASE"], f"o{cfg['ORDER']}", f"s{cfg['SEED']}")
        for root in (C.RESULTS_ROOT, C.CKPT_ROOT):
            if os.path.isdir(os.path.join(root, sub)):
                shutil.rmtree(os.path.join(root, sub))
        B["cfg"] = cfg
        return orig_run_sequence(wrap_method(method), cfg)

    def train_sequence(run, do_eval):
        B["run"] = run
        return orig_train_seq(run, False)

    # Patch common.py, then run the method's own training script unchanged.
    C.train_task, C._val_pass, C.run_sequence, C._train_sequence = train_task, val_pass, run_sequence, train_sequence
    sys.argv = [script] + rest
    t_all = time.time()
    runpy.run_path(script, run_name="__main__")
    run, method = B["run"], B["method"]
    model = run.model

    # ---------------- inference (method's own domain-agnostic path, after the last task)
    model.eval()
    res = {}
    for bs, key in ((1, "batch1"), (own["INFER_BATCH"], "batchN")):
        x = torch.randn(bs, 3, C.IMG_SIZE, C.IMG_SIZE, device=C.DEVICE)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(10):
                method.forward_eval(model, x)
            sync()
            t0 = time.perf_counter()
            for _ in range(own["INFER_ITERS"]):
                method.forward_eval(model, x)
            sync()
        dt = (time.perf_counter() - t0) / own["INFER_ITERS"]
        res[key] = {"batch": bs, "ms_per_batch": 1000 * dt, "ms_per_image": 1000 * dt / bs, "images_per_s": bs / dt,
                    "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None}

    # ---------------- size
    # memory of everything the method keeps between tasks (Fisher, anchors, masks, prompts, ...)
    skip = set(getattr(C, "_RESUME_SKIP", {"loaders", "loaders_", "domains", "domains_", "res_dir", "trial", "opt", "cfg"})) | {"loaders_all", "after_step", "begin_task", "post_train", "end_task"}
    state = {k: v for k, v in method.__dict__.items() if k not in skip and not callable(v)}
    state_mb = {k: tensor_bytes(v) / 2 ** 20 for k, v in state.items()}
    state_mb = {k: round(v, 3) for k, v in state_mb.items() if v > 0}
    params_end = sum(p.numel() for p in model.parameters())

    # ---------------- estimated full training time on this GPU (epoch counts of the real run)
    cfg = run.cfg
    orig_tag = own["ORIG_TAG"] or method.name
    orig = os.path.join(C.RESULTS_ROOT, orig_tag, cfg["BACKBONE"], cfg["CASE"], f"o{cfg['ORDER']}",
                        f"s{cfg['SEED']}", "summary.json")
    est = None
    if os.path.isfile(orig):
        S = json.load(open(orig))
        total, parts = 0.0, []
        for i, tk in enumerate(S["tasks"]):
            t = i + 1
            ph = [p for p in B["phases"] if p["task"] == t and p["phase"] == "train"]
            if not ph:
                continue
            ph = ph[0]
            # real epochs of this task x (batches per epoch x step time + one validation pass)
            sec = tk["epochs_run"] * (ph["n_train_batches"] * ph["step_ms"] / 1000 + (ph["val_sec"] or 0))
            post = tk.get("post_train") or {}
            pp = [p for p in B["phases"] if p["task"] == t and p["phase"] == "post"]
            if "stage2" in post:                                       # GC2: pruning + stage-2 epochs
                r = B["post_ret"].get(t) or {}
                s2 = r.get("stage2", {})
                nb = own["WARMUP"] + own["STEPS"]
                s2_epoch_bench = s2.get("train_time_sec", 0.0)          # 1 val pass + 1 short stage-2 epoch
                s2_step = max(s2_epoch_bench - (ph["val_sec"] or 0), 0.0) / nb
                prune_sec = B["post_wall"].get(t, 0.0) - s2_epoch_bench
                sec += prune_sec + post["stage2"].get("epochs_run", 0) * (ph["n_train_batches"] * s2_step
                                                                          + (ph["val_sec"] or 0))
                parts_extra = {"gc2_prune_sec": prune_sec, "gc2_stage2_step_ms": 1000 * s2_step}
            elif pp and "epochs_run" in post:                          # PackNet retraining
                sec += post["epochs_run"] * (pp[0]["n_train_batches"] * pp[0]["step_ms"] / 1000 + (pp[0]["val_sec"] or 0))
            sec += B["end_task"].get(t, 0.0)
            parts.append({"task": t, "epochs_run": tk["epochs_run"], "est_sec": sec,
                          **(parts_extra if "stage2" in post else {})})
            total += sec
        est = {"from": orig, "est_train_sec": total, "per_task": parts,
               "recorded_train_sec": S.get("efficiency", {}).get("train_time_sec"),
               "recorded_gpu": S.get("env", {}).get("gpu")}
    else:
        print(f" [EFF] {orig} not found: estimated full training time not computed (use ORIG_TAG=...)")

    out = {"script": os.path.basename(script), "method": method.name, "backbone": cfg["BACKBONE"],
           "case": cfg["CASE"], "order": cfg["ORDER"], "seed": cfg["SEED"], "batch": cfg["BATCH"],
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "params_start": run.n_params, "params_end": params_end,
           "gmacs_backbone": run.gflops, "trainable_params_last_task":
               [p["trainable_params"] for p in B["phases"] if p["phase"] == "train"][-1],
           "stored_state_mb": state_mb, "stored_state_mb_total": round(sum(state_mb.values()), 3),
           "train_phases": B["phases"], "end_task_sec": B["end_task"], "post_train_wall_sec": B["post_wall"],
           "inference": res, "estimate": est, "benchmark_wall_sec": time.time() - t_all,
           "settings": {"STEPS": own["STEPS"], "WARMUP": own["WARMUP"], "args": rest}}
    os.makedirs(own["OUT"], exist_ok=True)
    path = os.path.join(own["OUT"], f"{method.name}__{cfg['BACKBONE']}__{cfg['CASE']}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)

    tr = [p for p in B["phases"] if p["phase"] == "train"]
    print("\n================ EFFICIENCY ================")
    print(f" method {method.name} ({cfg['BACKBONE']}), {cfg['CASE']} o{cfg['ORDER']} s{cfg['SEED']} on {out['gpu']}")
    print(f" params {params_end / 1e6:.2f} M (start {run.n_params / 1e6:.2f} M), trained in last task "
          f"{out['trainable_params_last_task'] / 1e6:.2f} M, GMACs {run.gflops}")
    print(f" stored between tasks: {out['stored_state_mb_total']:.1f} MB {state_mb}")
    print(" train step (ms) per task: " + ", ".join(f"{p['step_ms']:.0f}" for p in tr)
          + f"  | peak {max(p['peak_mb'] or 0 for p in tr):.0f} MB")
    print(" end of task (s): " + ", ".join(f"{v:.0f}" for v in B["end_task"].values()))
    print(f" inference: {res['batch1']['ms_per_image']:.2f} ms/image (batch 1), "
          f"{res['batchN']['images_per_s']:.0f} images/s (batch {own['INFER_BATCH']})")
    if est:
        print(f" estimated full training time on this GPU: {est['est_train_sec'] / 3600:.2f} h "
              f"(recorded {est['recorded_train_sec'] / 3600 if est['recorded_train_sec'] else float('nan'):.2f} h "
              f"on {est['recorded_gpu']})")
    print(f" written {path}")


if __name__ == "__main__":
    main()
