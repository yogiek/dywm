#!/usr/bin/env python3
"""
stats_tests.py  --  pre-specified hypothesis tests of the dissertation (RQ2 and RQ3) from rekap/per_block.csv.

Reads the per-block table written by aggregate_results.py and writes into --out (default rekap/stats/):

  h2abc_vs_vimft.csv      H2a (forgetting, one-sided), H2b (non-inferiority, delta 1 and 2), H2c (superiority,
                          fixed sequence: only tested when H2b with delta 1 is rejected)
  h2d_vs_comparators.csv  DyWM vs every comparator of tab:pembanding, two-sided, Holm per metric
                          (Avg macro-F1 = main, forgetting, BWT)
  h3_ablation.csv         DyWM vs every ablation variant of tab:ablasi, two-sided, Holm per metric
                          (Avg macro-F1, forgetting)
  supplementary.csv       DyWM vs methods outside tab:pembanding (CNN baselines), no correction
  per_case.csv            exploratory: the same comparisons inside each case (no correction)
  friedman.txt            Friedman test + Kendall's W + Nemenyi critical difference on Avg macro-F1
  friedman_ranks.csv      average rank per method;  nemenyi_pairwise.csv  all pairwise Nemenyi p values
  cd_diagram.png          critical-difference diagram (English labels, for the dissertation and the paper)
  hypotheses_summary.csv  one line per hypothesis: decision
  stats_tables.tex        LaTeX tables (H2a-c, H2d, H3) for Bab 4

Statistics (Bab 3.6): unit = experiment block (case, order, seed), paired; Wilcoxon signed-rank with the
EXACT null distribution, blocks with zero difference dropped ("wilcox" zero method); ties among |d| get
mid-ranks and the exact conditional distribution is computed for those ranks. Effect size: matched-pairs
rank-biserial r = (W+ - W-)/(W+ + W-). Difference d = DyWM - other (so for forgetting, d < 0 favours DyWM).
alpha = 0.05.

Usage
  python stats_tests.py                                  # rekap/per_block.csv -> rekap/stats/
  python stats_tests.py --perblock rekap/per_block.csv --out rekap/stats --labels labels.json
Re-run after aggregate_results.py whenever new blocks finish; nothing else needs to change.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

# ------------------------------------------------------------------ design (edit here if the design changes)
DYWM = "dywm|vim_base"
VIMFT = "finetune|vim_base"
# tab:pembanding (all CL comparators; joint training is not a CL method and is not tested)
DEFAULT_LABELS = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")
                  if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")) else None)
COMPARATORS = ["finetune|vim_base", "ewc|resnet50", "lwf|resnet50", "packnet|resnet50",
               "ewc|cnn", "lwf|cnn", "packnet|cnn", "gc2|resnet50",
               "sprompts|vit_b16", "uniprompt|dinov2_b", "mambacl|vim_base"]
# DUCT (duct|vit_b16) is not in this list; add it here to include it in the H2d family and the Friedman test
# tab:ablasi (six variants)
ABLATIONS = ["dywm_notau|vim_base", "dywm_nocb|vim_base", "dywm_nocb_notau|vim_base",
             "vim_ssm_ewc|vim_base", "vim_proj_ewc|vim_base", "ewc|vim_base"]
# supporting analysis of RQ3: the scope variants were run with gamma = 0, so their scope-only reference is
# DyWM w/o tau (full scope, gamma = 0, class-balanced Fisher) -- Holm over the two variants
SCOPE_REF = "dywm_notau|vim_base"
SCOPE_VARIANTS = ["vim_ssm_ewc|vim_base", "vim_proj_ewc|vim_base"]
# reported but outside every correction family
SUPPLEMENTARY = []          # CNN baselines are now part of tab:pembanding (H2d family)
N_FULL = 24
ALPHA = 0.05
DELTAS = (1.0, 2.0)          # non-inferiority margins in macro-F1 points; 1 = main, 2 = sensitivity
H2D_METRICS = [("avg_f1", "Avg macro-F1"), ("forgetting_f1", "Forgetting"), ("bwt_f1", "BWT")]
H3_METRICS = [("avg_f1", "Avg macro-F1"), ("forgetting_f1", "Forgetting")]
HIGHER_BETTER = {"avg_f1": True, "forgetting_f1": False, "bwt_f1": True, "avg_acc": True}


# ------------------------------------------------------------------ exact Wilcoxon signed-rank
def _midranks(a):
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def wilcoxon_exact(d, alternative="two-sided", zero_tol=1e-9):
    """Exact Wilcoxon signed-rank test (zeros dropped, ties -> mid-ranks, exact conditional null).
    alternative: 'greater' (median d > 0), 'less', 'two-sided'.
    Returns dict n, n_zero, w_plus, w_minus, p, r_rb, median_d."""
    d = np.asarray(d, dtype=float)
    med = float(np.median(d)) if len(d) else float("nan")
    nz = d[np.abs(d) > zero_tol]
    n, n_zero = len(nz), len(d) - len(nz)
    if n == 0:
        return dict(n=0, n_zero=n_zero, w_plus=0.0, w_minus=0.0, p=1.0, r_rb=0.0, median_d=med)
    absd = np.round(np.abs(nz), 9)                  # tiny float noise must not split a tie
    ranks = _midranks(absd)
    w_plus = float(ranks[nz > 0].sum())
    total = float(ranks.sum())
    w_minus = total - w_plus
    k = np.rint(2 * ranks).astype(np.int64)         # mid-ranks are multiples of 0.5 -> integers
    # exact null distribution of 2*W+ by dynamic programming over the (doubled) ranks
    dist = np.zeros(int(k.sum()) + 1)
    dist[0] = 1.0
    for v in k:                                     # each rank enters W+ or not, prob 1/2
        dist[v:] = dist[v:] + dist[:-v].copy() if v > 0 else dist
    dist /= dist.sum()
    obs = int(round(2 * w_plus))
    p_ge, p_le = float(dist[obs:].sum()), float(dist[:obs + 1].sum())
    p = {"greater": p_ge, "less": p_le, "two-sided": min(1.0, 2 * min(p_ge, p_le))}[alternative]
    r_rb = (w_plus - w_minus) / total
    return dict(n=n, n_zero=n_zero, w_plus=w_plus, w_minus=w_minus, p=p, r_rb=r_rb, median_d=med)


def holm(pvals):
    """Holm step-down adjusted p values (same order as input; None stays None)."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])
    m, out, run = len(idx), [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        out[i] = run
    return out


# ------------------------------------------------------------------ data
def load(path):
    data = defaultdict(dict)        # method -> {(case, order, seed): row}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["case"], int(r["order"]), int(r["seed"]))
            row = {}
            for k, v in r.items():
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = v
            data[r["method"]][key] = row
    return data


def paired(data, a, b, metric, case=None):
    keys = sorted(k for k in set(data.get(a, {})) & set(data.get(b, {})) if case is None or k[0] == case)
    xa = np.array([data[a][k][metric] for k in keys])
    xb = np.array([data[b][k][metric] for k in keys])
    return keys, xa, xb


def favours(metric, d_median):
    if d_median == 0 or math.isnan(d_median):
        return "none"
    return "DyWM" if (d_median > 0) == HIGHER_BETTER[metric] else "other"


# ------------------------------------------------------------------ Friedman / Nemenyi
# Nemenyi critical value q_alpha (studentized range / sqrt 2; table fallback without SciPy).
def q_alpha(k, alpha=0.05):
    try:
        from scipy.stats import studentized_range
        return float(studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2))
    except Exception:                                # Demsar (2006) table, alpha = 0.05
        tab = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
               11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}
        return tab[k]


def nemenyi_p(diff, k, n):
    try:
        from scipy.stats import studentized_range
        z = abs(diff) / math.sqrt(k * (k + 1) / (6.0 * n))
        return float(studentized_range.sf(z * math.sqrt(2), k, np.inf))
    except Exception:
        return float("nan")


def friedman(data, methods, metric="avg_f1"):
    from scipy.stats import friedmanchisquare, rankdata
    keys = sorted(set.intersection(*[set(data[m]) for m in methods]))
    X = np.array([[data[m][k][metric] for m in methods] for k in keys])          # blocks x methods
    sign = -1 if HIGHER_BETTER[metric] else 1                                      # rank 1 = best
    R = np.vstack([rankdata(sign * row) for row in X])
    chi2, p = friedmanchisquare(*[X[:, j] for j in range(len(methods))])
    n, k = X.shape
    avg = R.mean(axis=0)
    cd = q_alpha(k) * math.sqrt(k * (k + 1) / (6.0 * n))
    W = chi2 / (n * (k - 1))
    pw = [(methods[i], methods[j], avg[i] - avg[j], nemenyi_p(avg[i] - avg[j], k, n))
          for i in range(k) for j in range(i + 1, k)]
    return dict(n=n, k=k, chi2=float(chi2), p=float(p), W=float(W), cd=cd, avg=dict(zip(methods, avg)),
                pairwise=pw)


def draw_cd(avg, cd, labels, path, width_in=5.7):  # labels outside the axes add ~1.5 in -> ~7.2 in saved
    """Critical-difference diagram (Demsar 2006). Returns the figure (caller saves/checks)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = sorted(avg.items(), key=lambda t: t[1])            # best (lowest rank) first
    k = len(items)
    lo, hi = 1, max(k, math.ceil(max(v for _, v in items)))
    half = math.ceil(k / 2)
    fig_h = 1.15 + 0.24 * half
    fig, ax = plt.subplots(figsize=(width_in, fig_h))
    ax.set_xlim(lo - 0.25, hi + 0.25)
    ax.set_ylim(0, 1.12)
    ax.axis("off")
    y_axis = 0.86
    # axis with ticks; rank 1 on the left
    ax.plot([lo, hi], [y_axis, y_axis], color="black", lw=0.8)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y_axis, y_axis + 0.03], color="black", lw=0.8)
        ax.text(t, y_axis + 0.05, str(t), ha="center", va="bottom", fontsize=7)
    ax.text(hi, y_axis + 0.21, "Average rank (Avg macro-F1; 1 = best)", ha="right",
            va="center", fontsize=8)
    # CD bar, above the tick labels
    yc = y_axis + 0.21
    ax.plot([lo, lo + cd], [yc, yc], color="black", lw=1.2)
    for x in (lo, lo + cd):
        ax.plot([x, x], [yc - 0.02, yc + 0.02], color="black", lw=1.2)
    ax.text(lo + cd + 0.08, yc, f"CD = {cd:.2f}", ha="left", va="center", fontsize=7)
    # method labels: best half on the left, rest on the right
    step = (y_axis - 0.12) / (half + 0.5)
    for i, (m, r) in enumerate(items):
        name = labels.get(m, m.split("|")[0])
        bold = m == DYWM
        if i < half:
            yy = y_axis - step * (i + 1)
            ax.plot([r, r, lo - 0.2], [y_axis, yy, yy], color="black", lw=0.7)
            ax.text(lo - 0.22, yy, f"{name} ({r:.2f})", ha="right", va="center", fontsize=8,
                    fontweight="bold" if bold else "normal")
        else:
            yy = y_axis - step * (k - i)
            ax.plot([r, r, hi + 0.2], [y_axis, yy, yy], color="black", lw=0.7)
            ax.text(hi + 0.22, yy, f"({r:.2f}) {name}", ha="left", va="center", fontsize=8,
                    fontweight="bold" if bold else "normal")
    # cliques: maximal runs of methods whose rank range < CD
    ranks = [r for _, r in items]
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for c, (i, j) in enumerate(cliques):
        yy = y_axis - 0.05 - 0.045 * c
        ax.plot([ranks[i] - 0.03, ranks[j] + 0.03], [yy, yy], color="#444444", lw=2.2, solid_capstyle="butt")
    return fig


# ------------------------------------------------------------------ main
def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def write_csv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    cols = list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def comparison_rows(data, others, metrics, family, labels, ref=None):
    ref = ref or DYWM
    rows = []
    for metric, mname in metrics:
        block = []
        for o in others:
            if o not in data:
                block.append(dict(family=family, reference=ref, metric=metric, comparator=o, label=labels.get(o, o),
                                  n=0, status="not run yet"))
                continue
            keys, xa, xb = paired(data, ref, o, metric)
            t = wilcoxon_exact(xa - xb, "two-sided")
            block.append(dict(family=family, reference=ref, metric=metric, comparator=o, label=labels.get(o, o),
                              n=len(keys), status="complete" if len(keys) == N_FULL else f"partial ({len(keys)}/{N_FULL})",
                              mean_ref=float(xa.mean()), mean_other=float(xb.mean()),
                              median_diff=t["median_d"], n_nonzero=t["n"], w_plus=t["w_plus"], p_raw=t["p"],
                              r_rb=t["r_rb"], favours=favours(metric, t["median_d"])))
        adj = holm([b.get("p_raw") for b in block])
        for b, pa in zip(block, adj):
            b["p_holm"] = pa
            b["reject_H0"] = (pa is not None and pa < ALPHA)
        rows += block
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perblock", default="rekap/per_block.csv")
    ap.add_argument("--out", default="rekap/stats")
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    labels = {k: v for k, v in (json.load(open(a.labels)) if a.labels else {}).items() if not k.startswith("_")}
    data = load(a.perblock)
    if DYWM not in data:
        raise SystemExit(f"{DYWM} not found in {a.perblock}")
    summary = []

    # ---------------- H2a, H2b, H2c: DyWM vs ViM-FT
    h2 = []
    # H2a: DyWM forgets less than ViM-FT (one-sided)
    keys, fa, fb = paired(data, DYWM, VIMFT, "forgetting_f1")
    t = wilcoxon_exact(fa - fb, "less")
    h2.append(dict(hypothesis="H2a", test="forgetting DyWM < ViM-FT (one-sided)", n=len(keys),
                   mean_dywm=float(fa.mean()), mean_vimft=float(fb.mean()), median_diff=t["median_d"],
                   w_plus=t["w_plus"], p=t["p"], r_rb=t["r_rb"], reject_H0=t["p"] < ALPHA))
    keys, aa, ab = paired(data, DYWM, VIMFT, "avg_f1")
    db = aa - ab
    ni = {}
    # H2b: non-inferiority of Avg macro-F1 with margin delta: test d + delta > 0
    for delta in DELTAS:
        t = wilcoxon_exact(db + delta, "greater")
        ni[delta] = t["p"] < ALPHA
        h2.append(dict(hypothesis="H2b" + ("" if delta == DELTAS[0] else " (sensitivity)"),
                       test=f"non-inferiority: d_b + {delta:g} > 0 (one-sided)", n=len(keys),
                       mean_dywm=float(aa.mean()), mean_vimft=float(ab.mean()), median_diff=float(np.median(db)),
                       w_plus=t["w_plus"], p=t["p"], r_rb=t["r_rb"], reject_H0=t["p"] < ALPHA))
    # H2c: superiority, tested only if H2b (delta 1) is rejected (fixed-sequence procedure)
    if ni[DELTAS[0]]:
        t = wilcoxon_exact(db, "greater")
        h2.append(dict(hypothesis="H2c", test="superiority: d_b > 0 (one-sided, fixed sequence)", n=len(keys),
                       mean_dywm=float(aa.mean()), mean_vimft=float(ab.mean()), median_diff=t["median_d"],
                       w_plus=t["w_plus"], p=t["p"], r_rb=t["r_rb"], reject_H0=t["p"] < ALPHA))
    else:
        h2.append(dict(hypothesis="H2c", test="not tested (H2b with delta 1 not rejected)", n=len(keys)))
    write_csv(os.path.join(a.out, "h2abc_vs_vimft.csv"), h2)
    for r in h2:
        summary.append(dict(hypothesis=r["hypothesis"], comparison="DyWM vs ViM-FT", detail=r["test"],
                            n=r["n"], p=r.get("p"), decision=("H0 rejected" if r.get("reject_H0") else
                                                              "H0 not rejected" if "p" in r else "not tested")))

    # ---------------- H2d: DyWM vs comparators (Holm per metric)
    # H2d: DyWM vs every comparator, two-sided, Holm per metric
    present = [c for c in COMPARATORS if c in data]
    absent = [c for c in COMPARATORS if c not in data]
    h2d = comparison_rows(data, present, H2D_METRICS, "H2d", labels)
    h2d += [dict(family="H2d", metric="all", comparator=c, label=labels.get(c, c), n=0, status="not run yet")
            for c in absent]
    write_csv(os.path.join(a.out, "h2d_vs_comparators.csv"), h2d)
    for metric, mname in H2D_METRICS:
        rs = [r for r in h2d if r.get("metric") == metric and r.get("p_raw") is not None]
        nrej = sum(r["reject_H0"] for r in rs)
        nfav = sum(r["reject_H0"] and r["favours"] == "DyWM" for r in rs)
        summary.append(dict(hypothesis="H2d", comparison=f"DyWM vs {len(rs)} comparators", detail=mname,
                            n="", p="", decision=f"H0 rejected for {nrej}/{len(rs)} (DyWM better in {nfav})"))

    # ---------------- H3: ablation (Holm per metric)
    # H3: DyWM vs every ablation variant, two-sided, Holm per metric
    h3 = comparison_rows(data, ABLATIONS, H3_METRICS, "H3", labels)
    write_csv(os.path.join(a.out, "h3_ablation.csv"), h3)
    for r in h3:
        if r.get("p_raw") is None:
            summary.append(dict(hypothesis="H3", comparison=f"DyWM vs {r['label']}", detail=r["metric"], n=0,
                                p="", decision="not tested (not run yet)"))
        else:
            summary.append(dict(hypothesis="H3", comparison=f"DyWM vs {r['label']}", detail=r["metric"],
                                n=r["n"], p=r["p_holm"],
                                decision=("H0 rejected" if r["reject_H0"] else "H0 not rejected")
                                + ("" if r["status"] == "complete" else f" [{r['status']}]")))

    # ---------------- H3 supporting: scope effect at gamma = 0 (reference = DyWM w/o tau)
    h3s = comparison_rows(data, SCOPE_VARIANTS, H3_METRICS, "H3-scope", labels, ref=SCOPE_REF) \
        if SCOPE_REF in data else []
    write_csv(os.path.join(a.out, "h3_scope_support.csv"), h3s)
    for r in h3s:
        if r.get("p_raw") is not None:
            summary.append(dict(hypothesis="H3 (supporting)", comparison=f"{labels.get(SCOPE_REF, SCOPE_REF)} vs {r['label']}",
                                detail=r["metric"], n=r["n"], p=r["p_holm"],
                                decision="H0 rejected" if r["reject_H0"] else "H0 not rejected"))

    # ---------------- supplementary (no correction)
    sup = comparison_rows(data, [s for s in SUPPLEMENTARY if s in data], H2D_METRICS, "supplementary", labels)
    for r in sup:
        r.pop("p_holm", None)
        r["reject_H0"] = r.get("p_raw") is not None and r["p_raw"] < ALPHA
    write_csv(os.path.join(a.out, "supplementary.csv"), sup)

    # ---------------- per case, exploratory
    pc = []
    for o in present + [x for x in ABLATIONS if x in data]:
        for case in ("blood", "breast", "skin"):
            for metric, mname in H3_METRICS:
                keys, xa, xb = paired(data, DYWM, o, metric, case)
                if not keys:
                    continue
                t = wilcoxon_exact(xa - xb, "two-sided")
                d = xa - xb
                pc.append(dict(comparator=o, label=labels.get(o, o), case=case, metric=metric, n=len(keys),
                               mean_dywm=float(xa.mean()), mean_other=float(xb.mean()), median_diff=t["median_d"],
                               dywm_better_blocks=int(((d > 0) if HIGHER_BETTER[metric] else (d < 0)).sum()),
                               p_raw_exploratory=t["p"], r_rb=t["r_rb"]))
    write_csv(os.path.join(a.out, "per_case.csv"), pc)

    # ---------------- Friedman / Nemenyi on complete methods (DyWM + comparators with 24 blocks)
    # Friedman / Nemenyi only on methods with all 24 blocks
    fr_methods = [DYWM] + [c for c in present if len(data[c]) == N_FULL]
    left_out = [c for c in present if len(data[c]) != N_FULL]
    fr = friedman(data, fr_methods, "avg_f1")
    with open(os.path.join(a.out, "friedman.txt"), "w") as fh:
        fh.write(f"Friedman test on Avg macro-F1, {fr['k']} methods x {fr['n']} blocks\n")
        fh.write(f"chi2 = {fr['chi2']:.3f}, p = {fr['p']:.3g}, Kendall's W = {fr['W']:.3f}\n")
        fh.write(f"Nemenyi critical difference (alpha 0.05) = {fr['cd']:.3f}\n")
        fh.write("Left out (fewer than 24 blocks; re-run when complete): " + (", ".join(left_out) or "none") + "\n")
    write_csv(os.path.join(a.out, "friedman_ranks.csv"),
              [dict(method=m, label=labels.get(m, m), avg_rank=r) for m, r in sorted(fr["avg"].items(), key=lambda t: t[1])])
    write_csv(os.path.join(a.out, "nemenyi_pairwise.csv"),
              [dict(a=x, b=y, rank_diff=d, p_nemenyi=p, significant=(not math.isnan(p) and p < ALPHA))
               for x, y, d, p in fr["pairwise"]])
    summary.append(dict(hypothesis="H2d (ranking)", comparison=f"Friedman, {fr['k']} methods", detail="Avg macro-F1",
                        n=fr["n"], p=fr["p"], decision="H0 rejected" if fr["p"] < ALPHA else "H0 not rejected"))
    fig = draw_cd(fr["avg"], fr["cd"], labels, os.path.join(a.out, "cd_diagram.png"))
    fig.savefig(os.path.join(a.out, "cd_diagram.png"), dpi=400, bbox_inches="tight")
    write_csv(os.path.join(a.out, "hypotheses_summary.csv"), summary)

    # ---------------- LaTeX tables (Bab 4 style: \hline, one file per table + all of them in stats_tables.tex)
    def esc(x):
        return x.replace("&", "\\&").replace("_", "\\_")

    def num(v, d=2):
        t = f"{v:.{d}f}".replace(".", ",")
        return "$-$" + t[1:] if t.startswith("-") else t

    def ptex(p):
        if p is None or (isinstance(p, float) and math.isnan(p)):
            return "--"
        return "$<$ 0,001" if p < 0.001 else num(p, 3)

    def foot(text):
        return ["\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize " + text + "}"]

    t_h2 = ["% Generated by stats_tests.py -- re-run the script instead of editing by hand.",
            "\\begin{table}[ht]", "\\centering",
            "\\caption{Hasil Uji DyWM terhadap ViM-FT ($H_{2a}$--$H_{2c}$)}", "\\label{tab:uji_h2abc}",
            "\\renewcommand{\\arraystretch}{1.15}", "\\small",
            "\\begin{tabular}{|l|l|c|c|c|c|c|}", "\\hline",
            "\\textbf{Hipotesis} & \\textbf{Uji} & $\\bm{n}$ & \\textbf{Median} $\\bm{d}$ & $\\bm{p}$ & $\\bm{r_{rb}}$ & \\textbf{Keputusan} \\\\ \\hline"]
    hyp_tex = {"H2a": "$H_{2a}$", "H2b": "$H_{2b}$", "H2b (sensitivity)": "$H_{2b}$ (sensitivitas)", "H2c": "$H_{2c}$"}
    test_tex = {"H2a": "\\textit{Forgetting} DyWM $<$ ViM-FT",
                "H2b": f"\\textit{{Non-inferiority}}, $\\delta = {DELTAS[0]:g}$",
                "H2b (sensitivity)": f"\\textit{{Non-inferiority}}, $\\delta = {DELTAS[1]:g}$",
                "H2c": "Superioritas Avg F1"}
    for r in h2:
        h = r["hypothesis"]
        if "p" not in r:
            t_h2.append(f"{hyp_tex[h]} & {test_tex[h]} & -- & -- & -- & -- & tidak diuji \\\\ \\hline")
            continue
        dec = "$H_0$ ditolak" if r["reject_H0"] else "$H_0$ tidak ditolak"
        t_h2.append(f"{hyp_tex[h]} & {test_tex[h]} & {r['n']} & {num(r['median_diff'])} & {ptex(r['p'])} & "
                    f"{num(r['r_rb'])} & {dec} \\\\ \\hline")
    t_h2 += ["\\end{tabular}"] + foot(
        "$d$ = DyWM $-$ ViM-FT per blok (\\textit{forgetting} untuk $H_{2a}$; Avg \\textit{macro F1-score} untuk "
        "$H_{2b}$ dan $H_{2c}$). Uji \\textit{Wilcoxon signed-rank} eksak satu arah; $H_{2c}$ diuji setelah "
        "$H_{2b}$ ditolak (\\textit{fixed-sequence}).") + ["\\end{table}"]

    def cmp_table(rows, caption, label, metrics, ref_name="DyWM"):
        out = ["% Generated by stats_tests.py -- re-run the script instead of editing by hand.",
               "\\begin{table}[ht]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
               "\\renewcommand{\\arraystretch}{1.15}", "\\setlength{\\tabcolsep}{3pt}", "\\scriptsize",
               "\\resizebox{\\textwidth}{!}{%",
               "\\begin{tabular}{|l|" + "c|c|c|c|" * len(metrics) + "}", "\\hline",
               "\\multirow{2}{*}{\\textbf{Pembanding}} & " + " & ".join(
                   f"\\multicolumn{{4}}{{c|}}{{\\textbf{{{m}}}}}" for _, m in metrics)
               + f" \\\\ \\cline{{2-{1 + 4 * len(metrics)}}}",
               " & " + " & ".join(["$n$ & Median $d$ & $p_{\\mathrm{Holm}}$ & $r_{rb}$"] * len(metrics)) + " \\\\ \\hline"]
        comps = []
        for r in rows:
            if r["comparator"] not in comps and r.get("p_raw") is not None:
                comps.append(r["comparator"])
        for c in comps:
            rs = {x.get("metric"): x for x in rows if x["comparator"] == c}
            cells = []
            for metric, _ in metrics:
                r = rs[metric]
                star = "$^{*}$" if r["reject_H0"] else ""
                cells += [str(r["n"]), num(r["median_diff"]), ptex(r["p_holm"]) + star, num(r["r_rb"])]
            out.append(esc(labels.get(c, c)) + " & " + " & ".join(cells) + " \\\\ \\hline")
        out += ["\\end{tabular}}"] + foot(
            f"$d$ = {ref_name} $-$ pembanding per blok (untuk \\textit{{forgetting}}, $d < 0$ menguntungkan {ref_name}). "
            "Uji \\textit{Wilcoxon signed-rank} eksak dua arah dengan koreksi Holm per metrik; "
            "$^{*}$ $p_{\\mathrm{Holm}} < 0{,}05$. $n$: jumlah blok berpasangan.") + ["\\end{table}"]
        return out

    t_h2d = cmp_table([r for r in h2d if r.get("metric") != "all"],
                      "Hasil Uji DyWM terhadap Metode Pembanding ($H_{2d}$)", "tab:uji_h2d",
                      [("avg_f1", "Avg F1"), ("forgetting_f1", "\\textit{Forgetting}"), ("bwt_f1", "BWT")])
    t_h3 = cmp_table(h3, "Hasil Uji DyWM terhadap Varian Ablasi ($H_3$)", "tab:uji_h3",
                     [("avg_f1", "Avg F1"), ("forgetting_f1", "\\textit{Forgetting}")])
    t_h3s = cmp_table(h3s, "Pengaruh Cakupan Regularisasi pada $\\gamma = 0$: DyWM tanpa $\\tau$ terhadap Varian "
                      "Cakupan Terbatas", "tab:uji_h3_cakupan",
                      [("avg_f1", "Avg F1"), ("forgetting_f1", "\\textit{Forgetting}")],
                      ref_name="DyWM tanpa $\\tau$") if h3s else []
    for name, t in (("tab_h2abc.tex", t_h2), ("tab_h2d.tex", t_h2d), ("tab_h3.tex", t_h3), ("tab_h3_cakupan.tex", t_h3s)):
        if t:
            with open(os.path.join(a.out, name), "w") as fh:
                fh.write("\n".join(t) + "\n")
    with open(os.path.join(a.out, "stats_tables.tex"), "w") as fh:
        fh.write("\n\n".join("\n".join(t) for t in (t_h2, t_h2d, t_h3, t_h3s) if t) + "\n")

    # ---------------- console
    print("== H2a-H2c (DyWM vs ViM-FT)")
    for r in h2:
        print(f"  {r['hypothesis']:<22} n={r['n']:<3} " +
              (f"median d={r['median_diff']:7.2f}  p={fmt_p(r['p']):>8}  r_rb={r['r_rb']:5.2f}  "
               f"{'REJECT H0' if r['reject_H0'] else 'keep H0'}" if 'p' in r else r["test"]))
    for title, rows in (("H2d (Holm per metric)", h2d), ("H3 ablation (Holm per metric)", h3),
                        ("H3 supporting: scope at gamma = 0, reference DyWM w/o tau (Holm over 2)", h3s)):
        print(f"== {title}")
        for r in rows:
            if r.get("p_raw") is None:
                print(f"  {r['label']:<45} {r.get('metric', ''):<14} {r['status']}")
                continue
            print(f"  {r['label']:<45} {r['metric']:<14} n={r['n']:<3} med d={r['median_diff']:7.2f} "
                  f"p_holm={fmt_p(r['p_holm']):>8} r_rb={r['r_rb']:5.2f} favours {r['favours']:<5} "
                  f"{'*' if r['reject_H0'] else ''}")
    print(f"== Friedman: k={fr['k']} n={fr['n']} chi2={fr['chi2']:.2f} p={fr['p']:.3g} W={fr['W']:.3f} "
          f"CD={fr['cd']:.3f}; left out: {', '.join(left_out) or 'none'}")
    for m, r in sorted(fr["avg"].items(), key=lambda t: t[1]):
        print(f"  {r:5.2f}  {labels.get(m, m)}")
    print(f"\nwritten to {a.out}/")
    return fr, fig


if __name__ == "__main__":
    main()
