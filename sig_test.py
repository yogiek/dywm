"""
sig_test.py -- generic significance tests on results/all_runs.csv (produced by result.py).

Design: PAIRED. Every method is run on the same (case, order, seed) with the same
split manifest, so a "block" = (case, order, seed); n = orders x seeds per case (blood/breast 3 orders, skin 2 orders).

PRIMARY (pre-specified):
1) REF vs each other method (e.g. proposed method vs every baseline):
   Wilcoxon signed-rank (paired), Holm correction over the comparisons,
   effect size = matched-pairs rank-biserial r, plus median difference.
2) All methods together: Friedman test + Nemenyi post-hoc (Demsar, 2006),
   critical-difference (CD) diagram saved as PNG.
SUPPORTING (sensitivity check, same blocks):
3) Paired t-test (Holm over comparisons), Cohen's d_z, Shapiro-Wilk on the differences.
COMPLEMENTARY (per-sample, needs REF):
4) McNemar test (exact binomial on discordant pairs) on the FINAL model's test-set
   predictions, per block x domain; Holm over all block x domain tests of one
   REF-vs-other comparison. Measures only final accuracy of single trained models
   (no training variance, no forgetting).
Done per case and pooled over cases ("ALL", n = 24 blocks; rank-based tests only
compare methods within a block, so pooling cases is valid for Friedman).

  python sig_test.py                                   # Friedman/Nemenyi only
  python sig_test.py REF=cnn-ewc                       # + Wilcoxon REF vs others
  python sig_test.py REF=vim_base-dywm ALT=greater     # one-sided H1: REF better
  python sig_test.py METRICS=avg_f1_macro,forg_f1_macro LABELS=cnn-ewc,resnet50-ewc
  python sig_test.py REF=vim_base-dywm MCNEMAR=0       # skip McNemar
The pre-specified hypothesis tests of the dissertation (H2, H3) are in stats_tests.py.
Outputs (results/stats/): paired_wilcoxon_ttest.csv, friedman_nemenyi.csv,
  mcnemar.csv, mcnemar_summary.csv, cd_*.png  -> rerun result.py to put them in Excel.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
import common as C

# lower is better for forgetting; higher is better for everything else
LOWER_IS_BETTER = ("forg_",)
DEFAULT_METRICS = ["avg_accuracy", "avg_f1_macro", "forg_accuracy", "forg_f1_macro", "bwt_accuracy"]

# Nemenyi critical values q_alpha (Demsar 2006, Table 5), k = 2..10
Q_ALPHA = {0.05: [1.960, 2.343, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164],
           0.10: [1.645, 2.052, 2.291, 2.459, 2.589, 2.693, 2.780, 2.855, 2.920]}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def paired_table(df, metric, labels):
    """Wide table: index = block (case, order, seed), columns = labels. Checks splits match."""
    sub = df[df.model.isin(labels)]
    keys = sub.groupby(["case", "order", "seed"])["split_key"].nunique()
    bad = keys[keys > 1]
    if len(bad):
        raise SystemExit(f"Split mismatch between methods in blocks {list(bad.index)[:5]} -- "
                         f"runs are not paired. Rerun with identical manifests.")
    wide = sub.pivot_table(index=["case", "order", "seed"], columns="model", values=metric)
    complete = wide.dropna()
    if len(complete) < len(wide):
        print(f"   [note] {len(wide) - len(complete)} incomplete block(s) dropped for {metric}")
    return complete[labels]


def cd_diagram(avg_ranks, cd, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(avg_ranks.index)
    k = len(names)
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.35 * k))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0, k + 2)
    ax.invert_xaxis()
    ax.set_yticks([])
    ax.set_xlabel("average rank (1 = best)")
    for i, n in enumerate(names):
        y = k - i
        ax.plot(avg_ranks[n], y, "o", color="black")
        ax.text(avg_ranks[n], y + 0.25, f"{n} ({avg_ranks[n]:.2f})", ha="center", fontsize=8)
    # bars joining methods NOT significantly different
    r = avg_ranks.sort_values()
    yb = k + 1.2
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r.iloc[j + 1] - r.iloc[i] <= cd:
            j += 1
        if j > i:
            ax.plot([r.iloc[i], r.iloc[j]], [yb, yb], lw=3, color="gray")
            yb += 0.25
    ax.plot([1, 1 + cd], [0.4, 0.4], lw=2, color="red")
    ax.text(1 + cd / 2, 0.55, f"CD = {cd:.2f}", ha="center", color="red", fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mcnemar_exact(y, pa, pb):
    """b = REF right & other wrong, c = REF wrong & other right; exact two-sided binomial."""
    ra, rb = pa == y, pb == y
    b, c = int(np.sum(ra & ~rb)), int(np.sum(~ra & rb))
    p = 1.0 if b + c == 0 else stats.binomtest(b, b + c, 0.5).pvalue
    return b, c, p


def mcnemar_all(df, ref, labels, alpha, out_dir):
    if "run_dir" not in df.columns:
        print("\n[McNemar] all_runs.csv has no run_dir column -> rerun result.py first. Skipped.")
        return
    print("\n==================== McNemar (final model, test set, per block x domain) ====================")
    rows = []
    idx = df.set_index(["model", "case", "order", "seed"])
    for lab in labels:
        if lab == ref:
            continue
        for (case, order, seed), r in idx.loc[ref].iterrows():
            key = (lab, case, order, seed)
            if key not in idx.index:
                continue
            o = idx.loc[key]
            if r["split_key"] != o["split_key"]:
                raise SystemExit(f"Split mismatch {ref} vs {lab} at {case} o{order} s{seed}")
            doms = r["domains"].split(" -> ")
            T = len(doms)
            for d in doms:
                fa = os.path.join(r["run_dir"], "preds", f"t{T}_{d}.npz")
                fb = os.path.join(o["run_dir"], "preds", f"t{T}_{d}.npz")
                if not (os.path.exists(fa) and os.path.exists(fb)):
                    print(f"   [note] missing preds for {case} o{order} s{seed} {d}")
                    continue
                A, B = np.load(fa), np.load(fb)
                if not np.array_equal(A["y_true"], B["y_true"]):
                    raise SystemExit(f"Test labels differ {ref} vs {lab} at {case} o{order} s{seed} {d}")
                y = A["y_true"]
                b, c, p = mcnemar_exact(y, A["y_pred"], B["y_pred"])
                rows.append({"ref": ref, "other": lab, "case": case, "order": order, "seed": seed,
                             "domain": d, "n_test": len(y), "acc_ref": 100 * np.mean(A["y_pred"] == y),
                             "acc_other": 100 * np.mean(B["y_pred"] == y),
                             "b_ref_right_other_wrong": b, "c_ref_wrong_other_right": c, "p": p})
    if not rows:
        print("   no paired predictions found.")
        return
    M = pd.DataFrame(rows)
    M["p_holm"] = np.nan
    for lab, g in M.groupby("other"):
        M.loc[g.index, "p_holm"] = holm(g["p"].values)
    M["significant"] = M["p_holm"] < alpha
    M["winner"] = np.where(~M["significant"], "n.s.",
                           np.where(M["b_ref_right_other_wrong"] > M["c_ref_wrong_other_right"], ref, M["other"]))
    M.to_csv(os.path.join(out_dir, "mcnemar.csv"), index=False)
    srows = []
    for (lab, scope), g in list(M.groupby(["other", "case"])) + [((l, "ALL"), g) for l, g in M.groupby("other")]:
        s = {"ref": ref, "other": lab, "scope": scope, "n_tests": len(g),
             "ref_significantly_better": int((g.winner == ref).sum()),
             "other_significantly_better": int((g.winner == lab).sum()),
             "not_significant": int((g.winner == "n.s.").sum()),
             "median_acc_diff": float(np.median(g.acc_ref - g.acc_other))}
        srows.append(s)
        print(f"   {ref} vs {lab:<20} [{scope:<6}] tests {s['n_tests']:3d} | {ref} better {s['ref_significantly_better']:3d}"
              f" | {lab} better {s['other_significantly_better']:3d} | n.s. {s['not_significant']:3d}"
              f" | median acc diff {s['median_acc_diff']:+.2f}")
    pd.DataFrame(srows).to_csv(os.path.join(out_dir, "mcnemar_summary.csv"), index=False)


def main():
    args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    alpha = float(args.get("ALPHA", 0.05))
    alt = args.get("ALT", "two-sided")          # two-sided | greater | less (REF vs other)
    metrics = args.get("METRICS", ",".join(DEFAULT_METRICS)).split(",")
    df = pd.read_csv(os.path.join(C.RESULTS_ROOT, "all_runs.csv"))
    labels = args["LABELS"].split(",") if "LABELS" in args else sorted(df.model.unique())
    ref = args.get("REF")
    if ref and ref not in labels:
        raise SystemExit(f"REF={ref} not among labels {labels}")
    out_dir = os.path.join(C.RESULTS_ROOT, "stats")
    os.makedirs(out_dir, exist_ok=True)
    wil_rows, fr_rows = [], []

    scopes = sorted(df.case.unique()) + ["ALL"]
    for metric in metrics:
        lower = metric.startswith(LOWER_IS_BETTER)
        for scope in scopes:
            d = df if scope == "ALL" else df[df.case == scope]
            W = paired_table(d, metric, labels)
            n = len(W)
            if n == 0:
                continue
            print(f"\n### {metric} | {scope} | n = {n} blocks | "
                  f"{'lower' if lower else 'higher'} is better")

            # ---- 1) Wilcoxon REF vs others (+ Holm) ----
            if ref:
                comps = []
                for lab in labels:
                    if lab == ref:
                        continue
                    diff = (W[ref] - W[lab]).values
                    # 'greater' always means "REF is better", whatever the metric direction
                    a = alt
                    if lower and alt in ("greater", "less"):
                        a = "less" if alt == "greater" else "greater"
                    if np.allclose(diff, 0):
                        p, pt, dz, psw = 1.0, 1.0, 0.0, np.nan
                    else:
                        p = stats.wilcoxon(W[ref], W[lab], alternative=a, zero_method="wilcox").pvalue
                        sd = diff.std(ddof=1)
                        if sd > 0:
                            pt = stats.ttest_rel(W[ref], W[lab], alternative=a).pvalue
                            dz = float(diff.mean() / sd)
                        else:
                            pt, dz = 0.0, np.inf * np.sign(diff.mean())
                        psw = stats.shapiro(diff).pvalue if n >= 3 and sd > 0 else np.nan
                    comps.append([lab, float(np.median(diff)), float(np.mean(diff)), rank_biserial(diff), p,
                                  pt, dz, psw])
                if comps:
                    padj = holm([c[4] for c in comps])
                    tadj = holm([c[5] for c in comps])
                    for c, pa, ta in zip(comps, padj, tadj):
                        sig = "*" if pa < alpha else ""
                        tsig = "*" if ta < alpha else ""
                        print(f"   {ref} vs {c[0]:<20} median diff {c[1]:+7.2f}  r_rb {c[3]:+.2f}  "
                              f"Wilcoxon p {c[4]:.4g} p_Holm {pa:.4g}{sig:<2}| t-test mean diff {c[2]:+7.2f} "
                              f"d_z {c[6]:+.2f} p_Holm {ta:.4g}{tsig:<2}| Shapiro p {c[7]:.3g}")
                        wil_rows.append({"metric": metric, "scope": scope, "n": n, "ref": ref, "other": c[0],
                                         "alternative": alt, "median_diff": c[1], "mean_diff": c[2],
                                         "wilcoxon_rank_biserial": c[3], "wilcoxon_p": c[4],
                                         "wilcoxon_p_holm": pa, "wilcoxon_significant": pa < alpha,
                                         "ttest_cohen_dz": c[6], "ttest_p": c[5], "ttest_p_holm": ta,
                                         "ttest_significant": ta < alpha, "shapiro_p_diff": c[7],
                                         "diff_normal_(shapiro_p>0.05)": (c[7] > 0.05) if c[7] == c[7] else None,
                                         "agree": (pa < alpha) == (ta < alpha)})
                if n < 6:
                    print("   [note] n < 6: Wilcoxon cannot reach p < 0.05 (two-sided). Pool more blocks.")

            # ---- 2) Friedman + Nemenyi ----
            k = len(labels)
            if k >= 3:
                stat, p = stats.friedmanchisquare(*[W[l].values for l in labels])
                ranks = W.apply(lambda row: pd.Series(
                    stats.rankdata(row.values if lower else -row.values), index=row.index), axis=1)
                avg_r = ranks.mean().sort_values()
                # Nemenyi critical difference: methods whose average ranks differ by less than CD are not distinguishable
                q = Q_ALPHA.get(alpha, Q_ALPHA[0.05])[k - 2] if k <= 10 else np.nan
                cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
                print(f"   Friedman chi2 = {stat:.3f}, p = {p:.4g}  |  Nemenyi CD = {cd:.3f}")
                for lab, r in avg_r.items():
                    print(f"      avg rank {r:5.2f}  {lab}")
                fr_rows.append({"metric": metric, "scope": scope, "n": n, "k": k, "chi2": stat, "p": p,
                                "cd": cd, **{f"rank_{l}": avg_r[l] for l in labels}})
                cd_diagram(avg_r, cd, f"{metric} | {scope} | Friedman p={p:.3g}, n={n}",
                           os.path.join(out_dir, f"cd_{metric}_{scope}.png"))

    if ref and args.get("MCNEMAR", "1") != "0":
        mcnemar_all(df, ref, labels, alpha, out_dir)

    if wil_rows:
        pd.DataFrame(wil_rows).to_csv(os.path.join(out_dir, "paired_wilcoxon_ttest.csv"), index=False)
        old = os.path.join(out_dir, "wilcoxon_holm.csv")
        if os.path.exists(old):
            os.remove(old)
    if fr_rows:
        pd.DataFrame(fr_rows).to_csv(os.path.join(out_dir, "friedman_nemenyi.csv"), index=False)
    print(f"\nSaved tables and CD diagrams to {out_dir}/")


if __name__ == "__main__":
    main()
