#!/usr/bin/env python3
"""
check_results.py  --  sanity check of one method's runs (read-only), written to look into DUCT's negative forgetting.

For every block of --method it checks:
  1. preds/  : which t<k>_<domain>.npz files are missing, and whether the macro-F1 recomputed from each file equals
               the value stored in summary.json (matrix.test.f1_macro[k][j]); file times vs summary time
  2. R matrix: diagonal R[i][i] (right after training domain i), final row R[T-1][i], forgetting per old domain;
               the diagonal is compared with the same block of a reference method (default ViM-FT): a first-task
               value far BELOW the reference means the method learned that domain poorly, so a later rise
               ("negative forgetting") is partly a low starting point, not a gain
  3. tasks   : best epoch, epochs run, best val F1 and training time per task (early stop at epoch 1-2 = suspicious)

Usage (in disertasi/):
  python check_results.py --method duct --backbone vit_b16
  python check_results.py --method duct --backbone vit_b16 --case skin
  python check_results.py --method duct --backbone vit_b16 --ref finetune --ref-backbone vim_base
Output: rekap/check_<method>/blocks.csv, preds_check.csv, tasks.csv + a console summary.
"""
import argparse
import csv
import datetime
import glob
import json
import os

import numpy as np


def macro_f1(y, p, C):
    f = []
    for c in range(C):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn))
    return 100.0 * float(np.mean(f))


def load(root, method, bb, case, order, seed):
    p = os.path.join(root, method, bb, case, f"o{order}", f"s{seed}", "summary.json")
    return (json.load(open(p)), os.path.dirname(p)) if os.path.exists(p) else (None, None)


def write_csv(path, rows):
    if not rows:
        open(path, "w").close(); return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--method", default="duct")
    ap.add_argument("--backbone", default="vit_b16")
    ap.add_argument("--ref", default="finetune")
    ap.add_argument("--ref-backbone", default="vim_base")
    ap.add_argument("--case", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join("rekap", f"check_{a.method}")
    os.makedirs(out, exist_ok=True)

    blocks, predrows, taskrows = [], [], []
    for sp in sorted(glob.glob(os.path.join(a.root, a.method, a.backbone, "*", "o*", "s*", "summary.json"))):
        S = json.load(open(sp)); d = os.path.dirname(sp)
        case, order, seed = S["case"], S["order"], S["seed"]
        if a.case and case != a.case:
            continue
        doms, C, T = S["domains"], len(S["classes"]), len(S["domains"])
        R = np.array(S["matrix"]["test"]["f1_macro"], float)
        Rv = np.array(S["matrix"]["val"]["f1_macro"], float)
        ref, _ = load(a.root, a.ref, a.ref_backbone, case, order, seed)
        Rr = np.array(ref["matrix"]["test"]["f1_macro"], float) if ref else None
        sum_time = os.path.getmtime(sp)
        # ---- preds
        n_missing, n_mismatch = 0, 0
        for k in range(T):
            for j, dom in enumerate(doms):
                f = os.path.join(d, "preds", f"t{k + 1}_{dom}.npz")
                row = dict(case=case, order=order, seed=seed, file=f"t{k + 1}_{dom}.npz", exists=os.path.exists(f),
                           f1_summary=float(R[k, j]))
                if row["exists"]:
                    z = np.load(f)
                    f1 = macro_f1(z["y_true"].astype(int), z["y_pred"].astype(int), C)
                    row.update(f1_from_preds=f1, diff=f1 - float(R[k, j]),
                               file_minus_summary_hours=(os.path.getmtime(f) - sum_time) / 3600)
                    if abs(f1 - R[k, j]) > 0.01:
                        n_mismatch += 1
                else:
                    n_missing += 1
                predrows.append(row)
        # ---- R matrix
        for i in range(T - 1):
            forg = float(R[i:T - 1, i].max() - R[T - 1, i])
            blocks.append(dict(case=case, order=order, seed=seed, domains="->".join(doms), old_domain=doms[i],
                               R_diag=float(R[i, i]), R_final=float(R[T - 1, i]), forgetting=forg,
                               val_diag=float(Rv[i, i]), val_final=float(Rv[T - 1, i]),
                               ref_diag=float(Rr[i, i]) if Rr is not None else float("nan"),
                               ref_final=float(Rr[T - 1, i]) if Rr is not None else float("nan"),
                               diag_minus_ref=float(R[i, i] - Rr[i, i]) if Rr is not None else float("nan"),
                               preds_missing=n_missing, preds_mismatch=n_mismatch,
                               evaluated_from=S.get("evaluated_from", ""), finished=S.get("finished", "")))
        # ---- tasks
        for t in S.get("tasks", []):
            taskrows.append(dict(case=case, order=order, seed=seed, task=t.get("task"), domain=t.get("domain"),
                                 best_epoch=t.get("best_epoch"), epochs_run=t.get("epochs_run"),
                                 best_val_f1=t.get("best_val_f1"),
                                 train_min=(t.get("train_time_sec") or 0) / 60))
    write_csv(os.path.join(out, "blocks.csv"), blocks)
    write_csv(os.path.join(out, "preds_check.csv"), predrows)
    write_csv(os.path.join(out, "tasks.csv"), taskrows)

    # ---- console summary
    print(f"{a.method} ({a.backbone}) vs reference {a.ref} ({a.ref_backbone}); test macro-F1\n")
    print(f"{'block':<16}{'old domain':<11}{'R[i][i]':>8}{'ref[i][i]':>10}{'R[T][i]':>9}{'forget':>8}"
          f"{'val R[i][i]':>12}{'val R[T][i]':>12}  preds miss/mismatch")
    for b in blocks:
        print(f"{b['case']} o{b['order']} s{b['seed']:<6}{b['old_domain']:<11}{b['R_diag']:8.1f}{b['ref_diag']:10.1f}"
              f"{b['R_final']:9.1f}{b['forgetting']:8.1f}{b['val_diag']:12.1f}{b['val_final']:12.1f}"
              f"  {b['preds_missing']}/{b['preds_mismatch']}")
    if taskrows:
        print("\nTasks that stopped very early (best epoch <= 2):")
        early = [t for t in taskrows if (t["best_epoch"] or 99) <= 2]
        for t in early[:30]:
            print(f"  {t['case']} o{t['order']} s{t['seed']} task {t['task']} {t['domain']}: best epoch {t['best_epoch']}, "
                  f"{t['epochs_run']} epochs, val F1 {t['best_val_f1']:.1f}")
        if not early:
            print("  none")
    mm = [r for r in predrows if r.get("diff") is not None and abs(r["diff"]) > 0.01]
    print(f"\npreds files missing: {sum(not r['exists'] for r in predrows)} of {len(predrows)};  "
          f"existing files whose F1 differs from summary.json: {len(mm)}")
    for r in mm[:15]:
        print(f"  {r['case']} o{r['order']} s{r['seed']} {r['file']}: summary {r['f1_summary']:.2f}, preds {r['f1_from_preds']:.2f}, "
              f"file is {r['file_minus_summary_hours']:+.1f} h from summary.json")
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
