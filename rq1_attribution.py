"""
rq1_attribution.py -- RQ1: forgetting attribution per Vision Mamba component (evaluation only, no training).

For every block (case, order, seed) and every OLD domain i (i < T):
  theta_i = model right after learning domain i      (task{i}.pth)
  theta_T = final model                               (task{T}.pth)
  hybrid  = theta_T with ONE parameter set put back to its value in theta_i
  recovery = F1(hybrid on domain i) - F1(theta_T on domain i)          [macro-F1 points, primary]
  forgetting (reference) = F1(theta_i on domain i) - F1(theta_T on domain i)   (= -BWT of domain i)

Parameter sets that are restored (one at a time):
  kind=group  : the groups of dywm_core.group_of (embed, in_proj, conv1d, x_proj, dt_proj, A_log, D,
                out_proj, norm, head)  -> same groups as DyWM and its ablations
  kind=scope  : scope_proj = in_proj+out_proj, scope_ssm = conv1d+x_proj+dt_proj+A_log (= RQ3 ablation scopes)
  kind=dir    : ssm_fwd / ssm_bwd = conv1d, x_proj, dt_proj, A_log, D of the forward / backward scan
  kind=random : size-matched control for every group and scope: the same NUMBER of scalars drawn at random
                from all non-head parameters (N_RANDOM repetitions) -> excess recovery = group - random

Needs the task checkpoints (SAVE_TASK_CKPT=1): saved_models/<METHOD>/<BACKBONE>/<case>/o<o>/s<s>/task{t}.pth
Uses the same splits/transforms as training (common.py). Test images are loaded ONCE per domain and kept
on the GPU (CACHE=1), so the many hybrids do not re-read JPEGs.

  python rq1_attribution.py METHOD=finetune                     # all 24 blocks
  python rq1_attribution.py METHOD=finetune CASE=blood ORDER=1 SEED=0     # one block (timing test)
  python rq1_attribution.py METHOD=finetune N_RANDOM=0          # fast run without random controls
  python rq1_attribution.py METHOD=dywm                         # same analysis on DyWM checkpoints

Output: results/rq1/<METHOD>/<case>_o<o>_s<s>.csv (one file per block, written when the block is done;
blocks with an existing file are skipped unless OVERWRITE=1) + <block>_meta.json.
Then run rq1_stats.py.
"""
import os
import csv
import json
import time
import zlib

import numpy as np
import torch
from sklearn.metrics import f1_score

import common as C
import dywm_core as DC

# Scopes of the RQ3 ablations, restored together.
SCOPE_SETS = {"scope_proj": ["in_proj", "out_proj"],
              "scope_ssm": ["conv1d", "x_proj", "dt_proj", "A_log"]}
SSM_GROUPS = ("conv1d", "x_proj", "dt_proj", "A_log", "D")
FIELDS = ["method", "case", "order", "seed", "block", "T", "old_idx", "old_domain", "kind", "label", "target",
          "rep", "n_params", "f1_ref", "f1_final", "f1_hybrid", "acc_ref", "acc_final", "acc_hybrid",
          "forgetting_f1", "recovery_f1", "recovery_acc"]


def direction_of(name, group):
    """'b' for backward-scan SSM parameters, 'f' for forward ones, None for shared/others."""
    if group not in SSM_GROUPS:
        return None
    n = name.lower()
    if any(s in n for s in ("conv1d_b", "x_proj_b", "dt_proj_b", "a_b_log")) or n.endswith("mixer.d_b"):
        return "b"
    return "f"


def parse_list(v, allv):
    v = str(v).strip().lower()
    if v in ("all", ""):
        return list(allv)
    return [type(allv[0])(x) for x in v.split(",")]


@torch.no_grad()
# Load one split once (optionally onto the GPU): many hybrids are evaluated on the same images.
def cache_split(domain, seed, backbone, c2i, batch, split, to_gpu):
    ld = C.make_loaders(domain, seed, backbone, c2i, batch)[split]
    xs, ys = [], []
    for x, y in ld:
        xs.append(x)
        ys.append(y)
    X, Y = torch.cat(xs), torch.cat(ys).numpy()
    if to_gpu:
        X = X.to(C.DEVICE)
    return X, Y


@torch.no_grad()
def evaluate(model, X, Y, nc, bs):
    model.eval()
    preds = []
    for k in range(0, len(X), bs):
        preds.append(model(X[k:k + bs].to(C.DEVICE, non_blocking=True)).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    acc = 100.0 * float(np.mean(p == Y))
    f1 = 100.0 * f1_score(Y, p, labels=list(range(nc)), average="macro", zero_division=0)
    return acc, f1


def run_block(cfg, case, order, seed, model, classes, out_dir):
    method, backbone, split = cfg["METHOD"], cfg["BACKBONE"], cfg["SPLIT"]
    blk = f"{case}_o{order}_s{seed}"
    out_csv = os.path.join(out_dir, blk + ".csv")
    if os.path.exists(out_csv) and not cfg["OVERWRITE"]:
        print(f"[SKIP] {out_csv} exists (OVERWRITE=1 to redo)")
        return
    t0 = time.time()
    sub = {"BACKBONE": backbone, "CASE": case, "ORDER": order, "SEED": seed}
    res_dir, ckpt_dir = C.run_dirs(method, sub)
    domains = C.get_order(case, order)
    T = len(domains)
    ck = [os.path.join(ckpt_dir, f"task{t + 1}.pth") for t in range(T)]
    miss = [p for p in ck if not os.path.exists(p)]
    if miss:
        print(f"[MISSING] {blk}: " + ", ".join(miss) + "  (train with SAVE_TASK_CKPT=1)")
        return
    nc, c2i = len(classes), {c: i for i, c in enumerate(classes)}
    states = [torch.load(p, map_location=C.DEVICE) for p in ck]
    names = list(states[-1].keys())
    grp = {n: DC.group_of(n) for n in names}
    if any(g == "other" for g in grp.values()):
        print(f"[WARN] parameters not in any group: {[n for n in names if grp[n] == 'other'][:5]} ...")
    sizes = {}
    for n in names:
        sizes[grp[n]] = sizes.get(grp[n], 0) + states[-1][n].numel()
    # pool for the random controls: every non-head floating-point parameter
    pool = [n for n in names if grp[n] != "head" and states[-1][n].is_floating_point()]
    pool_total = sum(states[-1][n].numel() for n in pool)

    sets = [("group", g, [n for n in names if grp[n] == g]) for g in DC.GROUP_ORDER if g in sizes]
    if cfg["SCOPES"]:
        sets += [("scope", s, [n for n in names if grp[n] in gs]) for s, gs in SCOPE_SETS.items()]
    if cfg["DIRS"]:
        for d, lab in (("f", "ssm_fwd"), ("b", "ssm_bwd")):
            ns = [n for n in names if direction_of(n, grp[n]) == d]
            if ns:
                sets.append(("dir", lab, ns))

    model.load_state_dict(states[-1], strict=True)
    live = model.state_dict()                                    # tensors that share storage with the model
    final = states[-1]

    # reference values from training (consistency check)
    summ = None
    sp = os.path.join(res_dir, "summary.json")
    if os.path.exists(sp):
        # values from training, to check that this evaluation reproduces them
        summ = json.load(open(sp))["matrix"][split]["f1_macro"]

    rows = []
    print(f"\n===== {blk} ({method}, {split}): " + " -> ".join(domains) + " =====")
    for i in range(T - 1):
        di = domains[i]
        X, Y = cache_split(di, seed, backbone, c2i, cfg["BATCH"], split, cfg["CACHE"])
        ref = states[i]
        model.load_state_dict(ref, strict=True)
        acc_ref, f1_ref = evaluate(model, X, Y, nc, cfg["BATCH"])
        model.load_state_dict(final, strict=True)
        acc_fin, f1_fin = evaluate(model, X, Y, nc, cfg["BATCH"])
        # forgetting of old domain i = F1 right after learning it - F1 of the final model (= -BWT)
        forg = f1_ref - f1_fin
        msg = (f" old domain {i + 1} {di:<9} n={len(Y):5d}  F1 after task {i + 1}: {f1_ref:6.2f}  "
               f"final: {f1_fin:6.2f}  forgetting {forg:+.2f}")
        if summ is not None:
            d1, d2 = f1_ref - summ[i][i], f1_fin - summ[T - 1][i]
            msg += f"   [vs summary.json: {d1:+.2f} / {d2:+.2f}]"
            if max(abs(d1), abs(d2)) > 0.5:
                msg += "  <-- CHECK: differs from training evaluation"
        print(msg, flush=True)
        base = {"method": method, "case": case, "order": order, "seed": seed, "block": blk, "T": T,
                "old_idx": i + 1, "old_domain": di, "f1_ref": f1_ref, "f1_final": f1_fin,
                "acc_ref": acc_ref, "acc_final": acc_fin, "forgetting_f1": forg}

        # put the listed tensors in place, evaluate, then restore the final weights
        def one(kind, label, target, rep, n_par, swap):
            """swap: list of (name, tensor to put in) ; restores theta_T afterwards."""
            for n, v in swap:
                live[n].copy_(v)
            acc_h, f1_h = evaluate(model, X, Y, nc, cfg["BATCH"])
            for n, _ in swap:
                live[n].copy_(final[n])
            rows.append({**base, "kind": kind, "label": label, "target": target, "rep": rep, "n_params": n_par,
                         "f1_hybrid": f1_h, "acc_hybrid": acc_h,
                         "recovery_f1": f1_h - f1_fin, "recovery_acc": acc_h - acc_fin})
            return f1_h - f1_fin

        tp = time.time()
        line = []
        for kind, label, ns in sets:
            n_par = sum(final[n].numel() for n in ns)
            r = one(kind, label, label, 0, n_par, [(n, ref[n]) for n in ns])
            line.append(f"{label} {r:+.1f}")
            if cfg["N_RANDOM"] > 0 and kind in ("group", "scope") and label != "head":
                # size-matched random control: every scalar of the pool is swapped with probability n_par / pool size
                p = min(1.0, n_par / pool_total)
                for rep in range(1, cfg["N_RANDOM"] + 1):
                    g = torch.Generator(device=C.DEVICE)
                    # deterministic seed per (block, domain, set, repetition)
                    g.manual_seed(zlib.crc32(f"{blk}|{i}|{label}|{rep}".encode()))
                    swap, got = [], 0
                    for n in pool:
                        m = torch.rand(final[n].shape, generator=g, device=C.DEVICE) < p
                        k = int(m.sum())
                        if k:
                            swap.append((n, torch.where(m, ref[n], final[n])))
                            got += k
                    one("random", f"random_{label}", label, rep, got, swap)
        print("   recovery (F1 pts): " + ", ".join(line), flush=True)
        print(f"   {len([r for r in rows if r['old_idx'] == i + 1])} hybrids in {time.time() - tp:.0f} s",
              flush=True)
        del X
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    tmp = out_csv + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out_csv)
    json.dump({"block": blk, "domains": domains, "split": split, "group_sizes": sizes,
               "pool_total": pool_total, "n_random": cfg["N_RANDOM"], "seconds": time.time() - t0},
              open(os.path.join(out_dir, blk + "_meta.json"), "w"), indent=1)
    print(f" Saved {out_csv}  ({time.time() - t0:.0f} s)")


def main():
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"METHOD": "finetune", "BACKBONE": "vim_base", "CASE": "all", "ORDER": "all", "SEED": "all",
                     "SPLIT": "test", "N_RANDOM": 5, "SCOPES": True, "DIRS": True, "BATCH": 64, "CACHE": True,
                     "OUT": os.path.join(C.RESULTS_ROOT, "rq1"), "OVERWRITE": False})
    cfg = C.parse_cli(defaults)
    if cfg["SPLIT"] not in ("val", "test"):
        raise SystemExit("SPLIT must be val or test")
    out_dir = os.path.join(cfg["OUT"], cfg["METHOD"])
    os.makedirs(out_dir, exist_ok=True)
    C.set_seed(0)
    t_all = time.time()
    for case in parse_list(cfg["CASE"], list(C.CASES)):
        classes = C.get_global_classes(case)
        model = C.build_model(cfg["BACKBONE"], len(classes), pretrained=False).to(C.DEVICE)
        for order in parse_list(cfg["ORDER"], C.get_orders(case)):
            if order not in C.get_orders(case):
                continue
            for seed in parse_list(cfg["SEED"], C.SEEDS):
                run_block(cfg, case, order, seed, model, classes, out_dir)
        del model
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Next: python rq1_stats.py METHOD={cfg['METHOD']}")


if __name__ == "__main__":
    main()
