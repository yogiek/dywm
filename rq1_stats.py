"""
rq1_stats.py -- RQ1 statistics on the output of rq1_attribution.py (unit = block, n = 24 when all blocks are done).

Per block, values are averaged over the old domains of that block. Measures (macro-F1 points):
  abs     = recovery when the set is restored                                 (primary)
  excess  = abs - mean recovery of the size-matched random controls          (controls for group size)
  rel     = abs / forgetting * 100, only pairs with forgetting >= MIN_FORGET  (supporting)

Tests (alpha = ALPHA):
  H1  Friedman over the component groups (abs; repeated on excess), Kendall's W, Nemenyi critical difference
  C1  scope_proj vs scope_ssm (abs and excess), two-sided Wilcoxon, Holm over the 2 tests
  C2  each group: excess > 0, one-sided Wilcoxon, Holm over the groups
  C3  ssm_fwd vs ssm_bwd (abs), two-sided Wilcoxon (exploratory)
Effect size for Wilcoxon: matched-pairs rank-biserial r.

  python rq1_stats.py METHOD=finetune
  python rq1_stats.py METHOD=finetune METRIC=acc     # same on accuracy
Output in results/rq1/<METHOD>/stats/: rq1_summary.csv, rq1_per_case.csv, rq1_block_matrix.csv,
  rq1_tests.json, rq1_report.txt, rq1_cd_abs.png, rq1_cd_excess.png, rq1_heatmap.png
"""
import os
import sys
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUP_ORDER = ["embed", "in_proj", "conv1d", "x_proj", "dt_proj", "A_log", "D", "out_proj", "norm", "head"]
# Nemenyi q_alpha (alpha = 0.05), Demsar 2006, k = 2..12
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268}
INK, INK2, GRID = "#1f2328", "#59636e", "#d0d7de"


def cli():
    cfg = {"METHOD": "finetune", "IN": os.path.join("results", "rq1"), "METRIC": "f1", "MIN_FORGET": 1.0,
           "ALPHA": 0.05}
    for tok in sys.argv[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip().upper()
            cfg[k] = type(cfg[k])(v) if k in cfg else v
    return cfg


# Matched-pairs rank-biserial correlation: (W+ - W-) / (W+ + W-).
def rank_biserial(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def wilcoxon(d, alternative="two-sided"):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2 or np.all(d == 0):
        return {"n": int(len(d)), "W": None, "p": 1.0, "r_rb": 0.0, "median": float(np.median(d)) if len(d) else None}
    res = stats.wilcoxon(d, alternative=alternative)
    return {"n": int(len(d)), "W": float(res.statistic), "p": float(res.pvalue), "r_rb": rank_biserial(d),
            "median": float(np.median(d))}


def holm(tests):
    """tests: list of dicts with 'p' -> adds 'p_holm' and 'reject'."""
    order = np.argsort([t["p"] for t in tests])
    m, run = len(tests), 0.0
    for k, idx in enumerate(order):
        run = max(run, min(1.0, (m - k) * tests[idx]["p"]))
        tests[idx]["p_holm"] = run
    return tests


def friedman(mat):
    """mat: blocks x groups (no NaN). Returns chi2, p, Kendall W, mean ranks (1 = largest recovery), CD."""
    n, k = mat.shape
    chi2, p = stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
    ranks = np.vstack([stats.rankdata(-row) for row in mat])
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6.0 * n)) if k in Q05 else None
    return {"n_blocks": int(n), "k_groups": int(k), "chi2": float(chi2), "p": float(p),
            "kendall_W": float(chi2 / (n * (k - 1))), "mean_rank": ranks.mean(0).tolist(), "CD_0.05": cd}


# Critical-difference diagram: groups joined by a bar do not differ significantly (Nemenyi).
def cd_diagram(names, mean_rank, cd, title, path):
    k = len(names)
    order = np.argsort(mean_rank)
    srt = sorted(mean_rank)
    cliques = []                                         # groups whose mean ranks differ by < CD
    if cd is not None:
        for a in range(k):
            b = max(j for j in range(k) if srt[j] - srt[a] < cd)
            if b > a and not any(c[0] <= a and c[1] >= b for c in cliques):
                cliques.append((a, b))
    top = 0.55 + 0.28 * len(cliques)                     # first name row below the clique bars
    fig, ax = plt.subplots(figsize=(7.5, 1.0 + 0.32 * (k + top)))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(k + top + 1.0, -0.8)
    ax.axis("off")
    ax.hlines(0, 1, k, color=INK2, lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, -0.12, 0.12, color=INK2, lw=1)
        ax.text(r, -0.25, str(r), ha="center", va="bottom", fontsize=8, color=INK2)
    for c, (a, b) in enumerate(cliques):
        y = 0.45 + 0.28 * c
        ax.plot([srt[a] - 0.05, srt[b] + 0.05], [y, y], color=INK, lw=2.2, solid_capstyle="round", zorder=3)
    for row, j in enumerate(order):
        x, y = mean_rank[j], top + row
        ax.plot([x, x], [0, y], color=INK, lw=0.8)
        ax.plot(x, 0, "o", ms=4, color=INK, zorder=4)
        ax.plot([x, k + 0.45], [y, y], color=GRID, lw=0.6, zorder=0)
        ax.text(k + 0.45, y, f"{names[j]}  ({x:.2f})", ha="right", va="center", fontsize=8.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    if cd is not None:
        yb = k + top + 0.6
        ax.plot([1, 1 + cd], [yb, yb], color=INK, lw=1.2)
        ax.text(1 + cd / 2, yb - 0.12, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def heatmap(mat_df, path, title):
    fig, ax = plt.subplots(figsize=(1.2 + 0.62 * mat_df.shape[1], 1.0 + 0.24 * mat_df.shape[0]))
    v = mat_df.values
    vmax = max(1e-9, np.nanmax(v))
    im = ax.imshow(np.clip(v, 0, None), cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(v.shape[1]))
    ax.set_xticklabels(mat_df.columns, rotation=45, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(v.shape[0]))
    ax.set_yticklabels(mat_df.index, fontsize=7.5, color=INK)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if not np.isnan(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v[i, j] > 0.6 * vmax else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("recovery (macro-F1 points); negative shown as 0", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    cfg = cli()
    src = os.path.join(cfg["IN"], cfg["METHOD"])
    files = sorted(f for f in glob.glob(os.path.join(src, "*.csv")))
    if not files:
        raise SystemExit(f"No block CSVs in {src} (run rq1_attribution.py first)")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = os.path.join(src, "stats")
    os.makedirs(out, exist_ok=True)
    m = cfg["METRIC"]
    rec_col = "recovery_f1" if m == "f1" else "recovery_acc"
    df["rec"] = df[rec_col]
    df["forg"] = df["f1_ref" if m == "f1" else "acc_ref"] - df["f1_final" if m == "f1" else "acc_final"]
    key = ["block", "old_idx"]

    # excess recovery = recovery of the set - mean recovery of its size-matched random controls
    main_ = df[df["kind"] != "random"].copy()
    rnd = df[df["kind"] == "random"].groupby(key + ["target"], as_index=False)["rec"].mean()
    rnd = rnd.rename(columns={"rec": "rec_random", "target": "label"})
    main_ = main_.merge(rnd, on=key + ["label"], how="left")
    main_["excess"] = main_["rec"] - main_["rec_random"]
    # relative recovery only where forgetting is large enough to divide by
    main_["rel"] = np.where(main_["forg"] >= cfg["MIN_FORGET"], 100.0 * main_["rec"] / main_["forg"], np.nan)

    # block level: mean over old domains
    blk = main_.groupby(["case", "block", "kind", "label"], as_index=False)[["rec", "excess", "rel", "forg"]].mean()
    groups = [g for g in GROUP_ORDER if g in set(blk.loc[blk["kind"] == "group", "label"])]
    piv = {v: blk.pivot_table(index=["case", "block"], columns="label", values=v) for v in ("rec", "excess", "rel")}
    n_blocks = piv["rec"].shape[0]
    sizes = main_.groupby("label")["n_params"].first()
    tot = sizes[groups].sum()

    # ---- summary table
    def ms(s):
        s = s.dropna()
        return (float(s.mean()), float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else np.nan, int(len(s)))
    rows = []
    for lab in groups + [l for l in ("scope_proj", "scope_ssm", "ssm_fwd", "ssm_bwd") if l in piv["rec"]]:
        a, e, r = ms(piv["rec"][lab]), ms(piv["excess"].get(lab, pd.Series(dtype=float))), \
            ms(piv["rel"].get(lab, pd.Series(dtype=float)))
        rows.append({"set": lab, "n_params": int(sizes[lab]), "params_pct": 100.0 * sizes[lab] / tot,
                     "abs_mean": a[0], "abs_sem": a[1], "excess_mean": e[0], "excess_sem": e[1],
                     "rel_mean_pct": r[0], "rel_sem": r[1], "rel_n_blocks": r[2], "n_blocks": a[2]})
    summary = pd.DataFrame(rows)

    tests = {"method": cfg["METHOD"], "metric": m, "n_blocks": int(n_blocks),
             "blocks": [b for _, b in piv["rec"].index]}
    # ---- H1: Friedman on groups
    for v in ("rec", "excess"):
        cols = [g for g in groups if not (v == "excess" and g == "head")]
        mat = piv[v][cols].dropna()
        if mat.shape[0] >= 2 and mat.shape[1] >= 3:
            if np.allclose(mat.values, mat.values[:, :1]):
                print(f"[WARN] Friedman ({v}) skipped: all groups have identical values in every block")
                continue
            fr = friedman(mat.values)
            fr["groups"] = cols
            tests[f"H1_friedman_{'abs' if v == 'rec' else 'excess'}"] = fr
            cd_diagram(cols, np.array(fr["mean_rank"]), fr["CD_0.05"],
                       f"RQ1 {cfg['METHOD']}: mean rank of {'absolute' if v == 'rec' else 'excess'} recovery "
                       f"(1 = largest; n={fr['n_blocks']}, Friedman p={fr['p']:.2g}, W={fr['kendall_W']:.2f})",
                       os.path.join(out, f"rq1_cd_{'abs' if v == 'rec' else 'excess'}.png"))
            if v == "rec":
                summary["mean_rank_abs"] = summary["set"].map(dict(zip(cols, fr["mean_rank"])))
    # ---- C1: scope_proj vs scope_ssm
    if {"scope_proj", "scope_ssm"} <= set(piv["rec"].columns):
        c1 = []
        for v, lab in (("rec", "abs"), ("excess", "excess")):
            t = wilcoxon(piv[v]["scope_proj"] - piv[v]["scope_ssm"])
            t["test"] = f"scope_proj - scope_ssm ({lab})"
            c1.append(t)
        tests["C1_proj_vs_ssm"] = holm(c1)
    # ---- C2: excess > 0 per group
    c2 = []
    for g in groups:
        if g == "head" or g not in piv["excess"]:
            continue
        t = wilcoxon(piv["excess"][g], alternative="greater")
        t["test"] = f"excess({g}) > 0"
        t["group"] = g
        c2.append(t)
    if c2:
        tests["C2_excess_gt_0"] = holm(c2)
    # ---- C3: forward vs backward
    if {"ssm_fwd", "ssm_bwd"} <= set(piv["rec"].columns):
        t = wilcoxon(piv["rec"]["ssm_fwd"] - piv["rec"]["ssm_bwd"])
        t["test"] = "ssm_fwd - ssm_bwd (abs)"
        tests["C3_fwd_vs_bwd"] = t

    # ---- outputs
    summary.to_csv(os.path.join(out, "rq1_summary.csv"), index=False)
    piv["rec"].to_csv(os.path.join(out, "rq1_block_matrix.csv"))
    per_case = blk[blk["kind"] == "group"].groupby(["case", "label"])["rec"].agg(["mean", "sem", "count"])
    per_case.to_csv(os.path.join(out, "rq1_per_case.csv"))
    json.dump(tests, open(os.path.join(out, "rq1_tests.json"), "w"), indent=1)
    hm = piv["rec"][groups].copy()
    hm.index = [b for _, b in hm.index]
    heatmap(hm, os.path.join(out, "rq1_heatmap.png"),
            f"RQ1 {cfg['METHOD']}: {'macro-F1' if m == 'f1' else 'accuracy'} recovered when one group is restored")

    lines = [f"RQ1 forgetting attribution -- method={cfg['METHOD']}  metric={m}  blocks={n_blocks}",
             "", "Per set (block mean +- SEM; recovery in points; params% of all groups):",
             f"{'set':<12}{'params%':>9}{'abs':>15}{'excess':>15}{'rel %':>15}{'rank':>7}"]
    for _, r in summary.iterrows():
        rk = r.get("mean_rank_abs", np.nan)
        lines.append(f"{r['set']:<12}{r['params_pct']:9.2f}{r['abs_mean']:8.2f} +-{r['abs_sem']:5.2f}"
                     f"{r['excess_mean']:8.2f} +-{r['excess_sem']:5.2f}{r['rel_mean_pct']:8.1f} +-{r['rel_sem']:5.1f}"
                     f"{rk:7.2f}" if not pd.isna(rk) else
                     f"{r['set']:<12}{r['params_pct']:9.2f}{r['abs_mean']:8.2f} +-{r['abs_sem']:5.2f}"
                     f"{r['excess_mean']:8.2f} +-{r['excess_sem']:5.2f}{r['rel_mean_pct']:8.1f} +-{r['rel_sem']:5.1f}")
    for k in ("H1_friedman_abs", "H1_friedman_excess"):
        if k in tests:
            f = tests[k]
            lines += ["", f"{k}: chi2({f['k_groups'] - 1}) = {f['chi2']:.2f}, p = {f['p']:.3g}, "
                          f"Kendall W = {f['kendall_W']:.3f}, n = {f['n_blocks']}, "
                          f"CD(0.05) = {f['CD_0.05']:.2f} mean-rank units",
                      "  -> H1_0 " + ("REJECTED" if f["p"] < cfg["ALPHA"] else "not rejected")]
    for k in ("C1_proj_vs_ssm", "C2_excess_gt_0"):
        if k in tests:
            lines += ["", k + " (Holm):"]
            for t in tests[k]:
                lines.append(f"  {t['test']:<36} median {t['median'] if t['median'] is not None else float('nan'):+7.2f}"
                             f"  p = {t['p']:.3g}  p_Holm = {t['p_holm']:.3g}  r_rb = {t['r_rb']:+.2f}  n = {t['n']}")
    if "C3_fwd_vs_bwd" in tests:
        t = tests["C3_fwd_vs_bwd"]
        lines += ["", f"C3 {t['test']}: median {t['median']:+.2f}, p = {t['p']:.3g}, r_rb = {t['r_rb']:+.2f}"]
    lines += ["", "Per case (group restored -> mean recovery):", per_case["mean"].unstack().round(2).to_string()]
    if n_blocks < 24:
        lines += ["", f"[NOTE] only {n_blocks} blocks found; the planned analysis uses 24."]
    txt = "\n".join(lines)
    open(os.path.join(out, "rq1_report.txt"), "w").write(txt + "\n")
    print(txt)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
