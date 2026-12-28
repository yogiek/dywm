"""
per_class_forgetting.py -- per-class forgetting analysis (RQ4, exploratory version; the tests reported
in the dissertation are in rq4_perclass.py): is forgetting concentrated in minority classes, and does a method reduce it?

Reads every finished run (summary.json + preds/t<k>_<domain>.npz written after every task) and computes, for each
(run, domain i, class c):
    r[k]           recall (sensitivity) of class c on the test split of domain i after task k
    final          recall after the last task
    forgetting     max_{k in [i, T-1]} r[k] - r[T]          (only domains i < T, i.e. domains that can be forgotten)
the same for per-class F1, plus the class share in the TRAIN split of domain i.

Minority rule (fixed before analysis, change only with MINORITY=...):
    minority  = class share in the domain's train split < 1/K        (K = number of classes in the case)
    the rule-free test uses the Spearman correlation between log class share and forgetting instead.

Tests (per model; blocks = case x order x seed are the independent units):
  H1a  forgetting(minority) > forgetting(majority):  per block mean over (domain, class) pairs, one-sided
       Wilcoxon signed-rank over blocks;  plus per-block Spearman rho(log share, forgetting), Wilcoxon of the
       rho values against 0 (rho < 0 = rarer classes forget more).
  H1b  method A vs method B on minority-class forgetting and on minority-class final recall (COMPARE=A:B,...):
       paired Wilcoxon over common blocks, Holm over all comparisons.

Outputs (results/per_class/):
  per_class_long.csv        one row per run x domain x class (recall/F1 per task, final, forgetting, share)
  per_class_blocks.csv      one row per run: mean forgetting / final recall for minority vs majority classes
  per_class_tests.csv       H1a per model and H1b comparisons
  per_class_by_class.csv    mean forgetting per model x case x class (for tables / figures)

  python per_class_forgetting.py
  python per_class_forgetting.py ROOTS=results,../baseline/results          # include the CNN/ResNet/GC2 runs
  python per_class_forgetting.py COMPARE=vim_base-dywm_notau:vim_base-dywm_notau_nocb,vim_base-dywm:vim_base-finetune
  python per_class_forgetting.py METRIC=f1      # use per-class F1 instead of recall for the tests
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr


def cli():
    a = {"ROOTS": "results", "OUT": "results/per_class", "METRIC": "recall", "MINORITY": "share<1/K",
         "COMPARE": ""}
    for tok in sys.argv[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            a[k.strip().upper()] = v.strip()
    return a


# Per-class recall and F1 (NaN for classes absent from the test split).
def per_class_scores(y, p, K):
    rec, f1 = np.full(K, np.nan), np.full(K, np.nan)
    for c in range(K):
        tp = np.sum((y == c) & (p == c))
        n_true, n_pred = np.sum(y == c), np.sum(p == c)
        if n_true == 0:
            continue
        rec[c] = 100.0 * tp / n_true
        f1[c] = 100.0 * 2 * tp / (n_true + n_pred) if (n_true + n_pred) > 0 else 0.0
    return rec, f1


def load(roots):
    rows, skipped = [], []
    for root in roots:
        for sp in sorted(glob.glob(os.path.join(root, "*", "*", "*", "o*", "s*", "summary.json"))):
            s = json.load(open(sp))
            # skip tuning / test runs
            if any(k in s["method_tag"] for k in ("grid", "optuna", "smoke")):
                continue
            run_dir, doms, classes = os.path.dirname(sp), s["domains"], s["classes"]
            T, K = len(doms), len(classes)
            model = f"{s['backbone']}-{s['method_tag']}"
            scores = {}                                   # (t, domain) -> (recall[K], f1[K])
            ok = True
            for t in range(T):
                for d in doms:
                    f = os.path.join(run_dir, "preds", f"t{t + 1}_{d}.npz")
                    if not os.path.exists(f):
                        ok = False
                        break
                    z = np.load(f)
                    scores[(t, d)] = per_class_scores(z["y_true"].astype(int), z["y_pred"].astype(int), K)
                if not ok:
                    break
            if not ok:
                skipped.append(run_dir)
                continue
            for i, d in enumerate(doms):
                train = s["split_counts"][d]["train"]
                n_tot = sum(train.values())
                for c, cname in enumerate(classes):
                    n_c = train.get(cname, 0)
                    r = {"model": model, "case": s["case"], "order": s["order"], "seed": s["seed"],
                         "domain": d, "position": i + 1, "class": cname, "train_n": n_c,
                         "share": n_c / n_tot if n_tot else np.nan, "K": K, "T": T}
                    for mi, mname in enumerate(("recall", "f1")):
                        seq = [scores[(t, d)][mi][c] for t in range(T)]
                        for t in range(T):
                            r[f"{mname}_t{t + 1}"] = seq[t]
                        r[f"{mname}_final"] = seq[-1]
                        if i < T - 1 and not np.isnan(seq[-1]):
                            # forgetting of class c on domain i: best value before the last task minus the final value
                            r[f"{mname}_forg"] = np.nanmax(seq[i:T - 1]) - seq[-1]
                        else:
                            r[f"{mname}_forg"] = np.nan
                    rows.append(r)
    return pd.DataFrame(rows), skipped


def holm(p):
    p = np.asarray(p, float)
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def main():
    a = cli()
    os.makedirs(a["OUT"], exist_ok=True)
    df, skipped = load([r for r in a["ROOTS"].split(",") if r])
    if skipped:
        print(f"[WARN] {len(skipped)} run(s) without preds/*.npz skipped (e.g. {skipped[0]})")
    if df.empty:
        sys.exit("No runs with per-task predictions found.")
    if a["MINORITY"] != "share<1/K":
        sys.exit("Only MINORITY=share<1/K is implemented")
    # minority rule fixed before the analysis: training share < 1/K
    df["minority"] = df["share"] < 1.0 / df["K"]
    df.to_csv(os.path.join(a["OUT"], "per_class_long.csv"), index=False)
    M = a["METRIC"]
    key = ["model", "case", "order", "seed"]

    # ---- block level ----
    blocks = []
    for k, g in df.groupby(key):
        fg = g.dropna(subset=[f"{M}_forg"])
        b = dict(zip(key, k))
        for lab, sub in (("min", fg[fg.minority]), ("maj", fg[~fg.minority])):
            b[f"forg_{lab}"] = sub[f"{M}_forg"].mean() if len(sub) else np.nan
        for lab, sub in (("min", g[g.minority]), ("maj", g[~g.minority])):
            b[f"final_{lab}"] = sub[f"{M}_final"].mean() if len(sub) else np.nan
        ok = fg.dropna(subset=["share"])
        ok = ok[ok.share > 0]
        # rule-free check: rank correlation of log class share and forgetting (rho < 0 = rarer classes forget more)
        b["rho_share_forg"] = (spearmanr(np.log(ok.share), ok[f"{M}_forg"]).correlation
                               if len(ok) >= 4 and ok[f"{M}_forg"].nunique() > 1 else np.nan)
        blocks.append(b)
    B = pd.DataFrame(blocks)
    B.to_csv(os.path.join(a["OUT"], "per_class_blocks.csv"), index=False)

    by_class = (df.groupby(["model", "case", "class"])
                  .agg(share=("share", "mean"), minority=("minority", "mean"),
                       forg=(f"{M}_forg", "mean"), final=(f"{M}_final", "mean"), n=(f"{M}_final", "size"))
                  .reset_index())
    by_class.to_csv(os.path.join(a["OUT"], "per_class_by_class.csv"), index=False)

    # ---- H1a per model ----
    tests = []
    print(f"\n===== H1a: forgetting of minority vs majority classes  (metric: per-class {M}) =====")
    print(f"{'model':<28}{'n':>4}{'forg min':>10}{'forg maj':>10}{'p (min>maj)':>13}{'median rho':>12}{'p (rho<0)':>11}")
    for m, g in B.groupby("model"):
        x = g.dropna(subset=["forg_min", "forg_maj"])
        d = x.forg_min - x.forg_maj
        p1 = wilcoxon(d, alternative="greater").pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
        rh = g.rho_share_forg.dropna()
        p2 = wilcoxon(rh, alternative="less").pvalue if len(rh) >= 5 and np.any(rh != 0) else np.nan
        print(f"{m:<28}{len(x):>4}{x.forg_min.mean():>10.2f}{x.forg_maj.mean():>10.2f}{p1:>13.2g}"
              f"{rh.median() if len(rh) else np.nan:>12.3f}{p2:>11.2g}")
        tests.append({"test": "H1a", "model": m, "n_blocks": len(x), "forg_minority": x.forg_min.mean(),
                      "forg_majority": x.forg_maj.mean(), "p_wilcoxon_min_gt_maj": p1,
                      "median_rho_logshare_forg": rh.median() if len(rh) else np.nan, "p_rho_lt_0": p2})
    print("Per case (mean forgetting, minority / majority):")
    pc = B.groupby(["model", "case"])[["forg_min", "forg_maj", "final_min", "final_maj"]].mean().round(2)
    print(pc.to_string())

    # ---- H1b comparisons ----
    comps = [c.split(":") for c in a["COMPARE"].split(",") if ":" in c]
    if comps:
        print(f"\n===== H1b: method comparisons on minority classes (paired over blocks, Holm) =====")
        res = []
        for A_, B_ in comps:
            xa = B[B.model == A_].set_index(key[1:])
            xb = B[B.model == B_].set_index(key[1:])
            idx = xa.index.intersection(xb.index)
            if len(idx) < 5:
                print(f"[WARN] {A_} vs {B_}: only {len(idx)} common blocks -> skipped")
                continue
            for col, better in (("forg_min", "lower"), ("final_min", "higher"), ("forg_maj", "lower")):
                d = (xa.loc[idx, col] - xb.loc[idx, col]).dropna()
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                res.append({"test": "H1b", "model": A_, "vs": B_, "quantity": col, "better_if": better,
                            "n_blocks": len(d), "mean_diff_A_minus_B": d.mean(),
                            "A_better_in": int((d < 0).sum() if better == "lower" else (d > 0).sum()),
                            "p_wilcoxon": p})
        if res:
            p_adj = holm([r["p_wilcoxon"] for r in res])
            for r, pa in zip(res, p_adj):
                r["p_holm"] = pa
                print(f"{r['model']} vs {r['vs']}  {r['quantity']:<10} diff {r['mean_diff_A_minus_B']:+6.2f} "
                      f"({r['better_if']} is better; A better in {r['A_better_in']}/{r['n_blocks']})  "
                      f"p={r['p_wilcoxon']:.2g}  Holm p={pa:.2g}")
            tests += res
    pd.DataFrame(tests).to_csv(os.path.join(a["OUT"], "per_class_tests.csv"), index=False)
    print(f"\nWritten to {a['OUT']}/: per_class_long.csv, per_class_blocks.csv, per_class_by_class.csv, "
          f"per_class_tests.csv")


if __name__ == "__main__":
    main()
