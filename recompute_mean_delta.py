"""
recompute_mean_delta.py -- recompute the mean step size (Delta-bar) of DyWM from the saved task checkpoints. NO training.

Why: during training, D.mean_delta(model, loaders["train_noaug"], tau_max=2000) reads the FIRST 2,000 training
images, and these are sorted by class. In large domains this subset misses some classes. This script answers:
do the memory-length weights change when all training images are used?

For every checkpoint saved after a task that is followed by another task, and in ONE pass over the training images,
Delta-bar is averaged over four sets:
  first     the first TAU_MAX images in class order   = what the training run used
  all       all training images
  balanced  all training images, every class with equal weight (as in the class-balanced Fisher)
  random    TAU_MAX images drawn at random            = reference: pure sampling noise of a 2,000-image subset
tau and the weights are then computed with the ORIGINAL functions (D.tau_of, D.dywm_weights) and the gamma of the run.

Each set is compared with "first" ("random" also with "all"), for the four kinds of weight:
  A_log       w[j,n]   (A_log)
  channel     w[j]     (conv1d, dt_proj, D)
  x_proj      w[n]     (B and C rows of x_proj)
  projection  mean of w[j] over both directions   (in_proj, out_proj)
  spearman        rank correlation, mean over layers and directions (1 = same order)
  median_change   median of |w_new / w_old - 1| in %
  p95_change      95th percentile of the same
  relative_shift  100 * sum|w_new - w_old| / sum|w_old - 1| : size of the change compared with the size of the
                  weighting itself (0 = no change; 100 = as large as removing the memory-length weighting)
  top10_overlap   % of the 10% largest weights that are the same (mean over layers and directions)
The Fisher does not have to be recomputed for this: it uses all training images and does not depend on Delta-bar, so
the penalty of each parameter changes by w_new / w_old (times one constant per parameter group).

Checks done by the script itself:
  * hook formula against D.mean_delta on the first batches of every checkpoint (stops if they differ)
  * tau percentiles of "first" against the values printed in the training log (column log_check)
  * split hash against summary.json (stops if the data split is not the one of the run)

Put this file next to common.py, dywm_core.py and train_dywm.py, then run from that folder:
  python recompute_mean_delta.py CASE=skin ORDER=1 SEED=0        # one sequence, quick test
  python recompute_mean_delta.py                                 # all cases, orders and seeds
Options: METHOD=dywm TAG= BATCH=64 WORKERS=0 GAMMA=<override> TAU_MAX=<override> SMALL=1 (also domains with at most
TAU_MAX images; there "first" and "all" are the same set) OVERWRITE=1 (start again).
A stopped run continues where it ended. Nothing in results/<method> or saved_models is changed.

Output, in results/tau_check/:
  details.csv   one row per checkpoint, comparison and kind of weight
  summary.csv   mean over checkpoints per domain (also printed)
  delta/*.pt    the four Delta-bar sets of each checkpoint
"""
import csv
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Subset

import common as C
import dywm_core as D
import train_dywm as T

SETS = ["first", "all", "balanced", "random"]
PAIRS = [("all", "first"), ("balanced", "first"), ("random", "all")]          # (new, old)
FIELDS = ["case", "order", "seed", "task", "domain", "n_train", "n_first", "classes_missing_in_first", "gamma",
          "log_check", "new", "old", "weight", "delta_ratio_median", "spearman", "median_change", "p95_change",
          "relative_shift", "top10_overlap"]
METRICS = ["delta_ratio_median", "spearman", "median_change", "p95_change", "relative_shift", "top10_overlap"]


# ---------------------------------------------------------------- Delta-bar
@torch.no_grad()
def delta_sums(model, loader, member):
    """Token-averaged Delta per (layer, direction), for several image sets at once.
    member: [n_images, K] 0/1 matrix, in loader order. Returns {(l, d): [K, d_inner]} (NaN for an empty set)."""
    mix = D.mixers(model)
    member = member.to(C.DEVICE, torch.float32)
    sums, state = {}, {"M": None, "L": None}

    def make(l, m):
        def pre(mod, args, kwargs):                                   # same computation as D.mean_delta
            h = args[0] if args else kwargs["hidden_states"]
            _, L, _ = h.shape
            di = m.A_log.shape[0]
            xz = h @ m.in_proj.weight.t() + (m.in_proj.bias if m.in_proj.bias is not None else 0)
            x = xz[..., :di].transpose(1, 2)
            for d, conv, xp, dtp, _, _ in D._dirs(m):
                xx = x if d == "f" else x.flip(-1)
                k = conv.weight.shape[-1]
                u = F.silu(F.conv1d(xx, conv.weight, conv.bias, padding=k - 1, groups=di)[..., :L])
                xdbl = u.transpose(1, 2) @ xp.weight.t()
                r = dtp.weight.shape[1]
                delta = F.softplus(xdbl[..., :r] @ dtp.weight.t() + dtp.bias)            # B, L, di
                # membership matrix x token sums: Delta sums of all image sets in one forward pass
                s = (state["M"].t() @ delta.float().sum(1)).double()                     # K, di
                sums[(l, d)] = s if (l, d) not in sums else sums[(l, d)] + s
            state["L"] = L
        return pre

    hooks = [m.register_forward_pre_hook(make(l, m), with_kwargs=True) for l, _, m in mix]
    model.eval()
    seen = 0
    try:
        for xb, _ in loader:
            state["M"] = member[seen:seen + xb.size(0)]
            model(xb.to(C.DEVICE))
            seen += xb.size(0)
    finally:
        for h in hooks:
            h.remove()
    if seen != member.shape[0]:
        raise RuntimeError(f"{seen} images read, {member.shape[0]} expected")
    n_tok = (member.sum(0).double() * state["L"]).view(-1, 1)
    return {k: v / n_tok for k, v in sums.items()}


def check_formula(model, ds, batch):
    """delta_sums must reproduce D.mean_delta."""
    n = min(len(ds), 2 * batch)
    dl = DataLoader(Subset(ds, range(n)), batch_size=batch, shuffle=False)
    a = D.mean_delta(model, dl, max_images=n)
    b = delta_sums(model, dl, torch.ones(n, 1))
    err = max(float(((b[k][0] - a[k].double()).abs() / a[k].double().abs().clamp_min(1e-12)).max()) for k in a)
    if err > 1e-2:
        raise SystemExit(f"Self-check failed: Delta-bar differs from D.mean_delta (max relative error {err:.2e})")
    return err


# ---------------------------------------------------------------- weights
@torch.no_grad()
def compact_weights(model, dmean, gamma, clip_c):
    """The distinct values inside the tensors of D.dywm_weights: {kind: [vector per layer (and direction)]}."""
    tau = D.tau_of(model, {k: v.float() for k, v in dmean.items()})
    W = D.dywm_weights(model, tau, gamma, clip_c)
    names = {id(p): n for n, p in model.named_parameters()}
    out = {"A_log": [], "channel": [], "x_proj": [], "projection": []}
    for _, _, m in D.mixers(model):
        for _, conv, xp, dtp, aname, _ in D._dirs(m):
            r, N = dtp.weight.shape[1], getattr(m, aname).shape[1]
            out["A_log"].append(W[names[id(getattr(m, aname))]].flatten())
            out["channel"].append(W[names[id(conv.weight)]][:, 0, 0])
            out["x_proj"].append(W[names[id(xp.weight)]][r:r + N, 0])
        out["projection"].append(W[names[id(m.out_proj.weight)]][0])
    out = {k: [v.double().cpu().numpy().copy() for v in vs] for k, vs in out.items()}
    lt = torch.log10(torch.cat([v.flatten() for v in tau.values()])).float().cpu().numpy()
    return out, [10 ** q for q in np.quantile(lt, [0.05, 0.5, 0.95])]


def compare(new, old):
    rho, top = [], []
    for a, b in zip(new, old):
        if np.ptp(a) > 0 and np.ptp(b) > 0:
            rho.append(spearmanr(a, b).correlation)
        k = max(1, int(round(0.1 * a.size)))
        top.append(len(set(np.argsort(-a, kind="stable")[:k]) & set(np.argsort(-b, kind="stable")[:k])) / k)
    a, b = np.concatenate(new), np.concatenate(old)
    ch = 100 * np.abs(a / b - 1)
    size = np.abs(b - 1).sum()
    return {"spearman": float(np.mean(rho)) if rho else float("nan"),
            "median_change": float(np.median(ch)), "p95_change": float(np.quantile(ch, 0.95)),
            "relative_shift": float(100 * np.abs(a - b).sum() / size) if size > 0 else float("nan"),
            "top10_overlap": 100 * float(np.mean(top))}


# ---------------------------------------------------------------- run information
def logged_tau(res_dir):
    """{task: (p5, p50, p95)} printed by train_dywm.py; the last value wins if a run was resumed."""
    out, path = {}, os.path.join(res_dir, "log.txt")
    if not os.path.exists(path):
        return out
    task = None
    for line in open(path, errors="replace"):
        m = re.search(r"\[DyWM\] task (\d+): Fisher on", line)
        if m:
            task = int(m.group(1))
        m = re.search(r"\[DyWM\] tau \(tokens\) p5/p50/p95 = (\S+) / (\S+) / (\S+)", line)
        if m and task is not None:
            out[task] = tuple(float(x) for x in m.groups())
    return out


def run_info(cfg, case, order, seed):
    """Folders and settings of the finished run; summary.json has priority over the config files."""
    tag = cfg["METHOD"] + (f"_{cfg['TAG']}" if cfg["TAG"] else "")
    rc = {"BACKBONE": cfg["BACKBONE"], "CASE": case, "ORDER": order, "SEED": seed}
    res_dir, ckpt_dir = C.run_dirs(tag, rc)
    path = os.path.join(res_dir, "summary.json")
    s = json.load(open(path)) if os.path.exists(path) else {}
    hp, sc = s.get("hparams", {}), s.get("config", {})
    if not s:
        print(f"[WARN] {path} not found: gamma from configs/dywm.json, no split check")
    if cfg["GAMMA"] is not None:
        gamma = float(cfg["GAMMA"])
    elif "gamma" in hp:
        gamma = float(hp["gamma"])
    else:
        gamma = T.resolve({**rc, "GAMMA": None}, "GAMMA", "dywm.json", "gamma")
    tau_max = int(cfg["TAU_MAX"] or sc.get("TAU_MAX", 2000))
    batch = int(sc.get("BATCH", 16))
    return {"res_dir": res_dir, "ckpt_dir": ckpt_dir, "gamma": gamma, "clip_c": float(hp.get("clip_c", 10.0)),
            "tau_max": tau_max, "n_first": math.ceil(tau_max / batch) * batch,       # D.mean_delta stops per batch
            "split_hash": s.get("split_hash", {})}


# ---------------------------------------------------------------- one checkpoint
def process(cfg, info, model, classes, case, order, seed, t, dom, out_dir):
    man = C.get_split(dom, seed)
    if info["split_hash"].get(dom, man["split_hash"]) != man["split_hash"]:
        raise SystemExit(f"Split of {dom} (seed {seed}) differs from the one in summary.json")
    c2i = {c: i for i, c in enumerate(classes)}
    ds = C.ManifestDataset(dom, man["train"], c2i, C.get_transform(cfg["BACKBONE"]))      # = train_noaug
    n, n1 = len(ds), min(info["n_first"], len(ds))
    y = np.array([lab for _, lab in ds.samples])
    missing = [classes[c] for c in np.unique(y) if c not in y[:n1]]
    print(f"\n[{case} o{order} s{seed}] after task {t + 1} ({dom}): {n} training images; first {n1} contain "
          f"{ {classes[c]: int((y[:n1] == c).sum()) for c in np.unique(y[:n1])} }", flush=True)

    model.load_state_dict(torch.load(os.path.join(info["ckpt_dir"], f"task{t + 1}.pth"), map_location="cpu"),
                          strict=True)
    err = check_formula(model, ds, 16)

    member = np.zeros((n, len(classes) + 2), dtype=np.float32)
    member[np.arange(n), y] = 1                                                          # one column per class
    member[:n1, -2] = 1                                                                  # first
    member[np.random.RandomState(0).permutation(n)[:n1], -1] = 1                         # random
    dl = DataLoader(ds, batch_size=cfg["BATCH"], shuffle=False, num_workers=cfg["WORKERS"], pin_memory=True)
    sums = delta_sums(model, dl, torch.from_numpy(member))
    cnt = torch.tensor(member[:, :-2].sum(0), dtype=torch.float64, device=C.DEVICE)
    keep = cnt > 0
    dm = {"first": {k: v[-2] for k, v in sums.items()}, "random": {k: v[-1] for k, v in sums.items()},
          # 'all' = class means weighted by class size; 'balanced' = plain mean of the class means
          "all": {k: (v[:-2][keep] * (cnt[keep] / n).view(-1, 1)).sum(0) for k, v in sums.items()},
          "balanced": {k: v[:-2][keep].mean(0) for k, v in sums.items()}}
    torch.save({"mean_delta": {s: {k: v.float().cpu() for k, v in dm[s].items()} for s in SETS},
                "case": case, "order": order, "seed": seed, "task": t + 1, "domain": dom},
               os.path.join(out_dir, "delta", f"{case}_o{order}_s{seed}_t{t + 1}_{dom}.pt"))

    W, q = {}, {}
    for s in SETS:
        W[s], q[s] = compact_weights(model, dm[s], info["gamma"], info["clip_c"])
    log = logged_tau(info["res_dir"]).get(t + 1)
    if log is None:
        check = "no log"
    else:                                                       # the log has 3 significant digits (rounding <= 0.5%)
        dev = max(abs(a / b - 1) for a, b in zip(q["first"], log))
        check = "ok" if dev < 0.007 else f"DIFFERENT ({100 * dev:.1f}%)"
    print(f"   formula check: max relative error {err:.1e} | tau p5/p50/p95 first = "
          f"{q['first'][0]:.3g} / {q['first'][1]:.3g} / {q['first'][2]:.3g}, all = "
          f"{q['all'][0]:.3g} / {q['all'][1]:.3g} / {q['all'][2]:.3g} | training log: {check}", flush=True)

    rows = []
    for new, old in PAIRS:
        ratio = float(torch.cat([dm[new][k] / dm[old][k] for k in dm[old]]).median())
        for kind in W[new]:
            rows.append({"case": case, "order": order, "seed": seed, "task": t + 1, "domain": dom, "n_train": n,
                         "n_first": n1, "classes_missing_in_first": " ".join(missing) or "-",
                         "gamma": info["gamma"], "log_check": check, "new": new, "old": old, "weight": kind,
                         "delta_ratio_median": ratio, **compare(W[new][kind], W[old][kind])})
    return rows


# ---------------------------------------------------------------- summary
def summarise(rows, out_dir):
    keys = []
    for r in rows:
        k = (r["domain"], r["new"], r["old"], r["weight"])
        if k not in keys:
            keys.append(k)
    keys.sort(key=lambda k: (k[0], PAIRS.index((k[1], k[2]))))
    path = os.path.join(out_dir, "summary.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["domain", "new", "old", "weight", "n_checkpoints"] + METRICS)
        print("\n" + "=" * 112)
        print(f"{'domain':<10}{'comparison':<20}{'weight':<12}{'n':>3}{'Delta ratio':>13}{'Spearman':>10}"
              f"{'median %':>10}{'p95 %':>9}{'rel. shift %':>14}{'top-10% same':>14}")
        for k in keys:
            g = [r for r in rows if (r["domain"], r["new"], r["old"], r["weight"]) == k]
            v = [float(np.nanmean([float(r[m]) for r in g])) for m in METRICS]
            w.writerow(list(k) + [len(g)] + [f"{x:.4f}" for x in v])
            print(f"{k[0]:<10}{k[1] + ' vs ' + k[2]:<20}{k[3]:<12}{len(g):>3}{v[0]:>13.3f}{v[1]:>10.4f}"
                  f"{v[2]:>10.2f}{v[3]:>9.2f}{v[4]:>14.2f}{v[5]:>14.1f}")
    bad = sorted({(r["case"], r["order"], r["seed"], r["task"], r["log_check"]) for r in rows
                  if str(r["log_check"]).startswith("DIFFERENT")})
    print("=" * 112)
    print("Read 'all vs first' next to 'random vs all': the second row shows how much 2,000 random images differ")
    print("from all images by chance. A much larger change in 'all vs first' comes from the class order.")
    for b in bad:
        print(f"[WARN] tau of the training log not reproduced: case={b[0]} order={b[1]} seed={b[2]} task={b[3]} {b[4]}")
    print(f"Saved {path}")


def main():
    cfg = C.parse_cli({"CASE": "all", "ORDER": "all", "SEED": "all", "METHOD": "dywm", "TAG": "",
                       "BACKBONE": "vim_base", "BATCH": 64, "WORKERS": 0, "GAMMA": None, "TAU_MAX": 0,
                       "SMALL": False, "OVERWRITE": False})
    out_dir = os.path.join(C.RESULTS_ROOT, "tau_check")
    os.makedirs(os.path.join(out_dir, "delta"), exist_ok=True)
    path = os.path.join(out_dir, "details.csv")
    rows = []
    if os.path.exists(path) and not cfg["OVERWRITE"]:
        rows = list(csv.DictReader(open(path, newline="")))
    done = {(r["case"], str(r["order"]), str(r["seed"]), str(r["task"])) for r in rows}
    n_missing = 0

    for case in (list(C.CASES) if cfg["CASE"] == "all" else [cfg["CASE"]]):
        orders = C.get_orders(case) if cfg["ORDER"] == "all" else [int(cfg["ORDER"])]
        seeds = C.SEEDS if cfg["SEED"] == "all" else [int(cfg["SEED"])]
        for d in C.CASES[case]:                                 # never create a new split by accident
            for s in set(seeds) | {C.SEEDS[0]}:
                if not os.path.exists(os.path.join(C.SPLIT_DIR, f"{d}_s{s}.json")):
                    raise SystemExit(f"{C.SPLIT_DIR}/{d}_s{s}.json not found: run this script in the training folder")
        classes, model = C.get_global_classes(case), None
        for order in orders:
            for seed in seeds:
                info = run_info(cfg, case, order, seed)
                if info["gamma"] == 0:
                    print(f"[SKIP] {case} o{order} s{seed}: gamma = 0, no memory-length weights")
                    continue
                for t, dom in enumerate(C.get_order(case, order)[:-1]):
                    if (case, str(order), str(seed), str(t + 1)) in done:
                        continue
                    if not os.path.exists(os.path.join(info["ckpt_dir"], f"task{t + 1}.pth")):
                        print(f"[WARN] missing {info['ckpt_dir']}/task{t + 1}.pth")
                        n_missing += 1
                        continue
                    n = len(C.get_split(dom, seed)["train"])
                    if n <= info["n_first"] and not cfg["SMALL"]:
                        print(f"[SKIP] {case} o{order} s{seed} task {t + 1} ({dom}): {n} training images, "
                              f"all of them were already used")
                        continue
                    if model is None:
                        model = C.build_model(cfg["BACKBONE"], len(classes), True).to(C.DEVICE)
                    rows += process(cfg, info, model, classes, case, order, seed, t, dom, out_dir)
                    with open(path + ".tmp", "w", newline="") as fh:
                        w = csv.DictWriter(fh, FIELDS)
                        w.writeheader()
                        w.writerows(rows)
                    os.replace(path + ".tmp", path)
        del model
    if not rows:
        sys.exit("Nothing was computed.")
    summarise(rows, out_dir)
    if n_missing:
        print(f"[WARN] {n_missing} checkpoint(s) missing, see above")


if __name__ == "__main__":
    main()
