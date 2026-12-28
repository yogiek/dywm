"""
analyze_tau.py -- offline check of the DyWM hypothesis on existing fine-tune checkpoints (no training).
Needs the task checkpoints of a ViM fine-tuning run (SAVE_TASK_CKPT=1).

For every transition task t -> t+1 of a fine-tune run (no CL), per inner channel j of every Mamba layer:
  log tau_j   memory length of channel j after task t (mean over states n and both directions)
  F_j         class-balanced true Fisher of task t, summed over all parameters of channel j
              (in_proj rows j and j+d_inner, out_proj column j, conv1d, x_proj column, dt_proj row, A_log row)
  Q_j         sum F * (theta_{t+1} - theta_t)^2  = EWC estimate of the loss increase on task t caused by
              channel j while learning task t+1  (a per-channel "forgetting" proxy)
Reported: Spearman rho(log tau, F), rho(log tau, Q), rho(F, Q), partial rho(log tau, Q | F), and the share
of Q carried by each tau quintile.  Reading:
  * rho(log tau, Q | F) clearly != 0  -> tau carries information about forgetting that the Fisher does not
    -> DyWM has something to add; sign > 0 suggests gamma > 0 (protect long memory), < 0 suggests gamma < 0
  * |rho(log tau, F)| close to 1      -> tau is redundant with the Fisher (DyWM adds little)
  * all close to 0                    -> tau unrelated to forgetting (DyWM unlikely to help)

  python analyze_tau.py METHOD=finetune CASE=breast ORDER=2 SEED=0
  python analyze_tau.py METHOD=finetune ALL=1            # breast o2, skin o1, blood o2 (seed 0)
Output: printed tables + results/<method>/.../analyze_tau.json
"""
import os
import json
import numpy as np
import torch
from scipy import stats

import common as C
import dywm_core as D


def spearman(a, b):
    r = stats.spearmanr(a, b)
    return float(r.correlation), float(r.pvalue)


# Partial Spearman correlation of x and y given z: Pearson correlation of the rank residuals.
def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p)


def analyze_run(method, cfg, fisher_max, tau_max):
    res_dir, ckpt_dir = C.run_dirs(method, cfg)
    domains = C.get_order(cfg["CASE"], cfg["ORDER"])
    classes = C.get_global_classes(cfg["CASE"])
    nc, c2i = len(classes), {c: i for i, c in enumerate(classes)}
    ck = [os.path.join(ckpt_dir, f"task{t + 1}.pth") for t in range(len(domains))]
    if not all(os.path.exists(p) for p in ck):
        print(f"[skip] missing checkpoints in {ckpt_dir}")
        return None
    C.set_seed(cfg["SEED"])
    model = C.build_model(cfg["BACKBONE"], nc, pretrained=False).to(C.DEVICE)
    out = {"method": method, "case": cfg["CASE"], "order": cfg["ORDER"], "seed": cfg["SEED"], "transitions": []}
    print(f"\n===== tau analysis: {method} / {cfg['BACKBONE']} / {cfg['CASE']} o{cfg['ORDER']} s{cfg['SEED']} =====")
    for t in range(len(domains) - 1):
        dom = domains[t]
        ld = C.make_loaders(dom, cfg["SEED"], cfg["BACKBONE"], c2i, cfg["BATCH"])
        model.load_state_dict(torch.load(ck[t], map_location=C.DEVICE), strict=True)
        names = set(n for n, _ in model.named_parameters())
        print(f"\n--- task {t + 1} ({dom}) -> task {t + 2} ({domains[t + 1]}): Fisher on {fisher_max} images, "
              f"Delta on {tau_max} images", flush=True)
        # Fisher of task t (class-balanced true Fisher, as used by DyWM) and tau after task t
        Fh = D.fisher(model, ld["train_noaug"].dataset, names, nc, "true", True, fisher_max, seed=1234, log_every=0)
        tau = D.tau_of(model, D.mean_delta(model, ld["train_noaug"], tau_max))
        # parameter change while learning task t+1: theta_{t+1} - theta_t
        theta_t = {n: p.detach().clone() for n, p in model.named_parameters()}
        nxt = torch.load(ck[t + 1], map_location=C.DEVICE)
        acc = {}                                                      # layer -> [F_j, Q_j] tensors
        # Per inner channel j: F_j = sum of Fisher, Q_j = sum F*dtheta^2 (EWC loss-increase proxy), drift = sum dtheta^2
        for l, d, pname, sl in D.channel_index(model):
            f = sl(Fh[pname]).float()
            dth = sl((nxt[pname].float() - theta_t[pname].float()))
            fq = torch.stack([f.sum(1), (f * dth ** 2).sum(1), (dth ** 2).sum(1)], 1)
            acc[l] = fq if l not in acc else acc[l] + fq
        lt_layer = {}
        for (l, d), tv in tau.items():
            lt_layer.setdefault(l, []).append(torch.log10(tv).mean(1))
        layers = sorted(acc)
        logtau = torch.cat([torch.stack(lt_layer[l]).mean(0) for l in layers]).cpu().numpy()
        FQ = torch.cat([acc[l] for l in layers]).cpu().numpy()
        Fv, Qv, Dv = FQ[:, 0], FQ[:, 1], FQ[:, 2]
        r_tf, p_tf = spearman(logtau, Fv)
        r_tq, p_tq = spearman(logtau, Qv)
        r_fq, p_fq = spearman(Fv, Qv)
        # Key quantity: does tau explain forgetting beyond what the Fisher already explains?
        r_p, p_p = partial_spearman(logtau, Qv, Fv)
        r_td, p_td = spearman(logtau, Dv)                 # drift only: no Fisher inside (not circular)
        r_fd, p_fd = spearman(Fv, Dv)
        # share of the forgetting proxy carried by each fifth of the channels sorted by tau
        qs = np.quantile(logtau, [0.2, 0.4, 0.6, 0.8])
        bins = np.digitize(logtau, qs)
        share = [float(Qv[bins == b].sum() / max(Qv.sum(), 1e-30)) for b in range(5)]
        print(f" channels: {len(logtau):,}   tau (tokens) p5/p50/p95 = "
              f"{10 ** np.quantile(logtau, .05):.3g} / {10 ** np.median(logtau):.3g} / {10 ** np.quantile(logtau, .95):.3g}")
        print(f" Spearman rho(log tau, Fisher)          = {r_tf:+.3f}  (p={p_tf:.1e})")
        print(f" Spearman rho(log tau, forgetting Q)    = {r_tq:+.3f}  (p={p_tq:.1e})")
        print(f" Spearman rho(Fisher, forgetting Q)     = {r_fq:+.3f}  (p={p_fq:.1e})")
        print(f" partial rho(log tau, Q | Fisher)       = {r_p:+.3f}  (p={p_p:.1e})")
        print(f" Spearman rho(log tau, drift |dtheta|^2) = {r_td:+.3f}  (p={p_td:.1e})   [Fisher-free]")
        print(f" Spearman rho(Fisher, drift)            = {r_fd:+.3f}  (p={p_fd:.1e})")
        print(" share of forgetting Q per tau quintile (short -> long memory): " +
              "  ".join(f"Q{b + 1} {100 * s:.1f}%" for b, s in enumerate(share)))
        out["transitions"].append({"task": t + 1, "next": t + 2, "n_channels": int(len(logtau)),
                                   "rho_tau_fisher": r_tf, "rho_tau_Q": r_tq, "rho_fisher_Q": r_fq,
                                   "partial_rho_tau_Q_given_fisher": r_p, "p_partial": p_p,
                                   "rho_tau_drift": r_td, "rho_fisher_drift": r_fd,
                                   "Q_share_per_tau_quintile": share})
    os.makedirs(res_dir, exist_ok=True)
    p = os.path.join(res_dir, "analyze_tau.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nSaved {p}")
    return out


def main():
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"METHOD": "finetune", "BACKBONE": "vim_base", "ALL": False,
                     "FISHER_MAX": 500, "TAU_MAX": 1000})
    cfg = C.parse_cli(defaults)
    method, fm, tm = cfg.pop("METHOD"), cfg.pop("FISHER_MAX"), cfg.pop("TAU_MAX")
    jobs = [("breast", 2), ("skin", 1), ("blood", 2)] if cfg.pop("ALL") else [(cfg["CASE"], cfg["ORDER"])]
    summary = []
    for case, order in jobs:
        r = analyze_run(method, dict(cfg, CASE=case, ORDER=order), fm, tm)
        if r:
            for tr in r["transitions"]:
                summary.append((case, tr))
    if len(summary) > 1:
        print("\n===== SUMMARY (per transition) =====")
        print(f"{'case':<8}{'t->t+1':>8}{'rho(tau,F)':>12}{'rho(tau,Q)':>12}{'rho(F,Q)':>10}{'partial':>10}"
              f"{'Q short 20%':>13}{'Q long 20%':>12}{'rho(tau,drift)':>16}")
        for case, tr in summary:
            s = tr["Q_share_per_tau_quintile"]
            print(f"{case:<8}{str(tr['task']) + '->' + str(tr['next']):>8}{tr['rho_tau_fisher']:>12.3f}"
                  f"{tr['rho_tau_Q']:>12.3f}{tr['rho_fisher_Q']:>10.3f}{tr['partial_rho_tau_Q_given_fisher']:>10.3f}"
                  f"{100 * s[0]:>12.1f}%{100 * s[4]:>11.1f}%{tr['rho_tau_drift']:>16.3f}")


if __name__ == "__main__":
    main()
