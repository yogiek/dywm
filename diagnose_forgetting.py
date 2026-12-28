"""
diagnose_forgetting.py -- forgetting attribution per component (no training): for every transition task t-1 -> t, take the model
after task t and put ONE parameter group back to its value after task t-1. The accuracy that comes back
on the old domain(s) tells how much of the forgetting lives in that group; the accuracy lost on the
new domain is the price (plasticity that group carried). Also reports the relative weight change
||theta_t - theta_{t-1}|| / ||theta_{t-1}|| per group. Evaluated on the VALIDATION split by default.

Needs the task checkpoints (SAVE_TASK_CKPT=1): saved_models/<method>/<backbone>/<case>/o<order>/s<seed>/task{t}.pth

  python diagnose_forgetting.py METHOD=finetune BACKBONE=vim_base CASE=blood ORDER=2 SEED=0
  python diagnose_forgetting.py METHOD=finetune ... SPLIT=test
Output: printed table + results/<method>/.../diagnose_forgetting.json
"""
import os
import json
import torch

import common as C

# Parameter groups of Vision Mamba (name substrings, lower case).
GROUPS = [("embed", ("patch_embed", "cls_token", "pos_embed")),
          ("in_proj", ("in_proj",)), ("conv1d", ("conv1d",)),
          ("x_proj(dt,B,C)", ("x_proj",)), ("dt_proj", ("dt_proj",)),
          ("A_log", ("a_log", "a_b_log")), ("D", ("mixer.d", "mixer.d_b")),
          ("out_proj", ("out_proj",)), ("norm", ("norm",)), ("head", ("head", "fc.", "classifier"))]


def group_of(name):
    n = name.lower()
    for g, subs in GROUPS:
        for s in subs:
            if s in ("mixer.d", "mixer.d_b"):
                if n.endswith(s):
                    return g
            elif s in n:
                return g
    return "other"


# Plain evaluation (no CL logic) through the shared validation pass.
class _Eval(C.CLMethod):
    name = "diagnose"


@torch.no_grad()
def acc_f1(model, loader, nc):
    _, acc, f1 = C._val_pass(_Eval(), model, loader, nc)
    return acc, f1


def main():
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"METHOD": "finetune", "BACKBONE": "vim_base", "SPLIT": "val"})
    cfg = C.parse_cli(defaults)
    method, split = cfg.pop("METHOD"), cfg.pop("SPLIT")
    res_dir, ckpt_dir = C.run_dirs(method, cfg)
    domains = C.get_order(cfg["CASE"], cfg["ORDER"])
    classes = C.get_global_classes(cfg["CASE"])
    nc, c2i = len(classes), {c: i for i, c in enumerate(classes)}
    T = len(domains)
    ck = [os.path.join(ckpt_dir, f"task{t + 1}.pth") for t in range(T)]
    miss = [p for p in ck if not os.path.exists(p)]
    if miss:
        raise SystemExit("Missing checkpoints (train with SAVE_TASK_CKPT=1):\n  " + "\n  ".join(miss))
    C.set_seed(cfg["SEED"])
    loaders = {d: C.make_loaders(d, cfg["SEED"], cfg["BACKBONE"], c2i, cfg["BATCH"]) for d in domains}
    model = C.build_model(cfg["BACKBONE"], nc, pretrained=False).to(C.DEVICE)
    # weights after every task
    states = [torch.load(p, map_location="cpu") for p in ck]
    names = list(states[0].keys())
    groups = sorted({group_of(n) for n in names}, key=lambda g: [x for x, _ in GROUPS + [("other", ())]].index(g))
    n_par = {g: sum(states[0][n].numel() for n in names if group_of(n) == g) for g in groups}
    tot = sum(n_par.values())
    out = {"method": method, "backbone": cfg["BACKBONE"], "case": cfg["CASE"], "order": cfg["ORDER"],
           "seed": cfg["SEED"], "split": split, "domains": domains, "transitions": []}

    print(f"\n===== Forgetting attribution: {method} / {cfg['BACKBONE']} / {cfg['CASE']} o{cfg['ORDER']} "
          f"s{cfg['SEED']}  ({split} split) =====")
    print("Parameter groups: " + ", ".join(f"{g} {100 * n_par[g] / tot:.1f}%" for g in groups))
    for t in range(1, T):
        prev, cur = states[t - 1], states[t]
        new_d, old_ds = domains[t], domains[:t]
        model.load_state_dict(prev, strict=True)
        # accuracy on the old domains before (theta_{t-1}) and after (theta_t) learning the new domain
        ref_old = {d: acc_f1(model, loaders[d][split], nc) for d in old_ds}
        model.load_state_dict(cur, strict=True)
        base_old = {d: acc_f1(model, loaders[d][split], nc) for d in old_ds}
        base_new = acc_f1(model, loaders[new_d][split], nc)
        print(f"\n--- after task {t + 1} ({new_d}) vs after task {t} ---")
        for d in old_ds:
            print(f" old domain {d:<9}: acc {ref_old[d][0]:6.2f} -> {base_old[d][0]:6.2f}  "
                  f"(forgot {ref_old[d][0] - base_old[d][0]:+.2f})")
        print(f" new domain {new_d:<9}: acc {base_new[0]:6.2f}")
        print(f"\n {'restore group':<16}{'params%':>8}{'drift':>8}" +
              "".join(f"{'old ' + d:>16}" for d in old_ds) + f"{'new ' + new_d:>16}{'recovered %':>13}")
        rows = []
        for g in groups:
            gn = [n for n in names if group_of(n) == g]
            num = sum(((cur[n].float() - prev[n].float()) ** 2).sum().item() for n in gn) ** 0.5
            den = sum((prev[n].float() ** 2).sum().item() for n in gn) ** 0.5
            # relative weight change of the group: ||theta_t - theta_{t-1}|| / ||theta_{t-1}||
            drift = num / den if den > 0 else 0.0
            # hybrid model: everything from theta_t except this group, which is put back to theta_{t-1}
            hybrid = dict(cur)
            for n in gn:
                hybrid[n] = prev[n]
            model.load_state_dict(hybrid, strict=True)
            old_acc = {d: acc_f1(model, loaders[d][split], nc)[0] for d in old_ds}
            new_acc = acc_f1(model, loaders[new_d][split], nc)[0]
            forgot = sum(ref_old[d][0] - base_old[d][0] for d in old_ds)
            gain = sum(old_acc[d] - base_old[d][0] for d in old_ds)
            # share of the forgetting that comes back when only this group is restored
            rec = 100 * gain / forgot if forgot > 1e-6 else 0.0
            rows.append({"group": g, "params_pct": 100 * n_par[g] / tot, "drift": drift,
                         "old_acc": old_acc, "new_acc": new_acc,
                         "old_gain": {d: old_acc[d] - base_old[d][0] for d in old_ds},
                         "new_cost": new_acc - base_new[0], "recovered_pct_of_forgetting": rec})
            print(f" {g:<16}{100 * n_par[g] / tot:8.1f}{drift:8.3f}" +
                  "".join(f"{old_acc[d]:9.2f} ({old_acc[d] - base_old[d][0]:+5.1f})" for d in old_ds) +
                  f"{new_acc:9.2f} ({new_acc - base_new[0]:+5.1f}){rec:12.1f}%")
        out["transitions"].append({"task": t + 1, "new_domain": new_d,
                                   "ref_old_acc": {d: v[0] for d, v in ref_old.items()},
                                   "old_acc": {d: v[0] for d, v in base_old.items()},
                                   "new_acc": base_new[0], "groups": rows})
    print("\n recovered % = accuracy regained on the old domain(s) when ONLY that group is restored,")
    print("               as % of what was forgotten (groups are restored one at a time, so they need not sum to 100)")
    os.makedirs(res_dir, exist_ok=True)
    p = os.path.join(res_dir, "diagnose_forgetting.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nSaved {p}")


if __name__ == "__main__":
    main()
