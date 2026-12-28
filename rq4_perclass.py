#!/usr/bin/env python3
"""
rq4_perclass.py  --  RQ4 (per-class forgetting, minority vs majority) and the supporting McNemar test (Bab 3.5-3.6).

Read-only. Uses the predictions every run already saved:
  results/<method_tag>/<backbone>/<case>/o<order>/s<seed>/summary.json        (classes, domains, split_counts)
  results/<method_tag>/<backbone>/<case>/o<order>/s<seed>/preds/t<k>_<domain>.npz   (y_true, y_pred)

Definitions (Bab 3.5, eq:forgetting_kelas)
  Rec[k, i, c]  = recall of class c on the TEST set of domain i after task k
  F_rec[i, c]   = max_{k in [i, T-2]} Rec[k, i, c] - Rec[T-1, i, c]   (same as domain forgetting, 0-based rows)
  F_f1[i, c]    = the same with per-class F1 (supporting metric)
  minority      = class whose share in the TRAINING split of domain i is < 1/K
  Classes absent from the test set of domain i are skipped.
  Per block: mean over (old domain, class) pairs, separately for minority and majority classes.

Tests (alpha 0.05; exact Wilcoxon, zeros dropped, rank-biserial r -- same code as stats_tests.py)
  H4a  ViM-FT: minority F > majority F, one-sided Wilcoxon over blocks
       + Spearman rho (training share vs F) per block, rhos tested against 0 (one-sided, rho < 0)
  H4b  minority F: DyWM < each comparator, one-sided Wilcoxon, Holm over comparators
  Both repeated with per-class F1 (supporting).
  McNemar (supporting): final models of DyWM and ViM-FT on the pooled test sets of all domains of a block,
       exact two-sided binomial test; reported as number of blocks with p < 0.05 and in whose favour.

Output (--out, default rekap/rq4/):
  perclass_long.csv   one row per method x block x old domain x class (all values, for figures)
  final_recall.csv    recall of every class on every domain after the LAST task (for the heat map)
  block_minmaj.csv    per method x block: mean minority / majority forgetting (recall and F1)
  h4a.csv  spearman_blocks.csv  h4b.csv  mcnemar.csv  rq4_summary.txt
  tab_h4a.tex  tab_h4b.tex  rq4_tables.tex (both)  rq4_recall_heatmap.png (final recall per class)

Usage (in the repository root, next to stats_tests.py):
  python rq4_perclass.py
  python rq4_perclass.py --root results --out rekap/rq4 --labels labels.json
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np

# Method keys are "<method_tag>|<backbone>" (folder names under results/).
DYWM = "dywm|vim_base"
VIMFT = "finetune|vim_base"
COMPARATORS = ["finetune|vim_base", "ewc|resnet50", "lwf|resnet50", "packnet|resnet50",
               "ewc|cnn", "lwf|cnn", "packnet|cnn", "gc2|resnet50",
               "sprompts|vit_b16", "uniprompt|dinov2_b", "mambacl|vim_base"]
# DUCT (duct|vit_b16) is not in this list; add it here to include it in H4b
EXTRA = ["ewc|vim_base", "dywm_nocb|vim_base", "dywm_notau|vim_base", "dywm_nocb_notau|vim_base",
         "vim_ssm_ewc|vim_base", "vim_proj_ewc|vim_base"]          # read too (descriptive / figures), not in H4b
ALPHA = 0.05
N_FULL = 24
TAG_ALIAS = {"dywm_notau_nocb": "dywm_nocb_notau"}   # same ablation, folder named either way
DEFAULT_LABELS = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")
                  if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")) else None)
PATH_RE = re.compile(r"(?P<tag>[^/]+)/(?P<bb>[^/]+)/(?P<case>[^/]+)/o(?P<order>\d+)/s(?P<seed>\d+)$")


# ------------------------------------------------------------------ statistics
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


# Exact Wilcoxon signed-rank test (zeros dropped, mid-ranks for ties), same as stats_tests.py.
def wilcoxon_exact(d, alternative="two-sided", zero_tol=1e-9):
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    med = float(np.median(d)) if len(d) else float("nan")
    nz = d[np.abs(d) > zero_tol]
    n = len(nz)
    if n == 0:
        return dict(n=0, p=1.0, r_rb=0.0, median_d=med, w_plus=0.0)
    ranks = _midranks(np.round(np.abs(nz), 9))
    w_plus = float(ranks[nz > 0].sum())
    total = float(ranks.sum())
    k = np.rint(2 * ranks).astype(np.int64)
    dist = np.zeros(int(k.sum()) + 1)
    dist[0] = 1.0
    for v in k:
        dist[v:] = dist[v:] + dist[:-v].copy()
    dist /= dist.sum()
    obs = int(round(2 * w_plus))
    p_ge, p_le = float(dist[obs:].sum()), float(dist[:obs + 1].sum())
    p = {"greater": p_ge, "less": p_le, "two-sided": min(1.0, 2 * min(p_ge, p_le))}[alternative]
    return dict(n=n, p=p, r_rb=(2 * w_plus - total) / total, median_d=med, w_plus=w_plus)


def holm(pvals):
    idx = [i for i, p in enumerate(pvals) if p is not None]
    order = sorted(idx, key=lambda i: pvals[i])
    out, run = [None] * len(pvals), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(idx) - rank) * pvals[i]))
        out[i] = run
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = _midranks(x), _midranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def mcnemar_exact(b, c):
    """two-sided exact McNemar (binomial on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) for X ~ Bin(n, 0.5), computed in log space
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    p = math.exp(m) * sum(math.exp(v - m) for v in logs)
    return min(1.0, 2 * p)


# ------------------------------------------------------------------ per-class metrics
def per_class(y, p, C):
    rec, f1 = np.full(C, np.nan), np.full(C, np.nan)
    for c in range(C):
        t = y == c
        if t.sum() == 0:
            continue
        tp = float(np.sum(t & (p == c)))
        fp = float(np.sum(~t & (p == c)))
        fn = float(np.sum(t & (p != c)))
        rec[c] = 100.0 * tp / (tp + fn)
        f1[c] = 100.0 * 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return rec, f1


# Per-class recall / F1 of every (checkpoint k, domain j) of one block, from the saved predictions.
def read_block(d):
    S = json.load(open(os.path.join(d, "summary.json")))
    doms, classes = S["domains"], S["classes"]
    T, C = len(doms), len(classes)
    REC = np.full((T, T, C), np.nan)
    F1 = np.full((T, T, C), np.nan)
    preds_final = {}
    for k in range(T):
        for j, dom in enumerate(doms):
            f = os.path.join(d, "preds", f"t{k + 1}_{dom}.npz")
            if not os.path.exists(f):
                return None, f"missing {os.path.relpath(f)}"
            z = np.load(f)
            y, p = z["y_true"].astype(int), z["y_pred"].astype(int)
            REC[k, j], F1[k, j] = per_class(y, p, C)
            if k == T - 1:
                preds_final[dom] = (y, p)
    share = {}
    for dom in doms:
        cnt = S["split_counts"][dom]["train"]
        tot = sum(cnt.values())
        share[dom] = np.array([cnt.get(c, 0) / tot for c in classes])
    return dict(S=S, doms=doms, classes=classes, T=T, C=C, REC=REC, F1=F1, share=share,
                preds_final=preds_final), None


def block_rows(method, key, B):
    rows, T, C = [], B["T"], B["C"]
    for i in range(T - 1):
        dom = B["doms"][i]
        for c in range(C):
            if np.isnan(B["REC"][T - 1, i, c]):
                continue
            # per-class forgetting (recall and F1) of class c on old domain i
            fr = float(np.nanmax(B["REC"][i:T - 1, i, c]) - B["REC"][T - 1, i, c])
            ff = float(np.nanmax(B["F1"][i:T - 1, i, c]) - B["F1"][T - 1, i, c])
            rows.append(dict(method=method, case=key[0], order=key[1], seed=key[2], old_domain=dom,
                             cls=B["classes"][c], train_share=float(B["share"][dom][c]),
                             minority=bool(B["share"][dom][c] < 1.0 / C),
                             rec_before=float(B["REC"][i, i, c]), rec_max=float(np.nanmax(B["REC"][i:T - 1, i, c])),
                             rec_final=float(B["REC"][T - 1, i, c]), F_rec=fr, F_f1=ff))
    return rows


# ------------------------------------------------------------------ main
def write_csv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def fmt_p(p):
    return "--" if p is None or (isinstance(p, float) and math.isnan(p)) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


# ------------------------------------------------------------------ LaTeX tables (same style as stats_tests.py)
def num(v, d=2):
    t = f"{v:.{d}f}".replace(".", ",")
    return "$-$" + t[1:] if t.startswith("-") else t


def ptex(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "$<$ 0,001" if p < 0.001 else num(p, 3)


def build_tex(h4a, h4b, labels):
    gen = "% Generated by rq4_perclass.py -- re-run the script instead of editing by hand."
    t1 = [gen, "\\begin{table}[ht]", "\\centering",
          "\\caption{Hasil Uji \\textit{Forgetting} Kelas Minoritas dan Mayoritas pada ViM-FT ($H_{4a}$)}",
          "\\label{tab:uji_h4a}", "\\renewcommand{\\arraystretch}{1.15}", "\\setlength{\\tabcolsep}{3pt}", "\\footnotesize",
          "\\begin{tabular}{|l|l|c|c|c|c|c|}", "\\hline",
          "\\textbf{Metrik} & \\textbf{Uji} & \\textbf{\\shortstack{\\textit{Forg.}\\\\minoritas}} & "
          "\\textbf{\\shortstack{\\textit{Forg.}\\\\mayoritas}} & \\textbf{Median} & \\textbf{$p$} & \\textbf{$r_{rb}$} \\\\ \\hline"]
    mlab = {"rec": "\\multirow{2}{*}{\\shortstack[l]{\\textit{Recall}\\\\(utama)}}",
            "f1": "\\multirow{2}{*}{\\shortstack[l]{\\textit{F1-score}\\\\(pendukung)}}"}
    n_h4a = 24
    for met, key in (("rec", "(recall)"), ("f1", "(F1)")):
        rows = [r for r in h4a if key in r["test"]]
        for i, r in enumerate(rows):
            n_h4a = r["n"]
            star = "$^{*}$" if r["reject_H0"] else ""
            first = mlab[met] if i == 0 else ""
            if r["test"].startswith("minority"):
                cells = ["Minoritas $>$ mayoritas", num(r["mean_minority"]), num(r["mean_majority"])]
            else:
                cells = ["Spearman $\\rho < 0$", "--", "--"]
            end = " \\\\ \\cline{2-7}" if i == 0 else " \\\\ \\hline"
            t1.append(f"{first} & " + " & ".join(cells + [num(r["median_d"]), ptex(r["p"]) + star, num(r["r_rb"])]) + end)
    t1 += ["\\end{tabular}",
           "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize \\textit{Forg.}: rata-rata \\textit{forgetting} per kelas "
           f"antarblok ({n_h4a} blok ViM-FT). Median: median selisih minoritas $-$ mayoritas per blok, atau median koefisien "
           "Spearman per blok. Uji \\textit{Wilcoxon signed-rank} eksak satu arah (berpasangan untuk minoritas $>$ mayoritas; "
           "satu sampel terhadap nol untuk Spearman). $^{*}$ $p < 0{,}05$.}", "\\end{table}"]

    t2 = [gen, "\\begin{table}[ht]", "\\centering",
          "\\caption{Hasil Uji \\textit{Forgetting} Kelas Minoritas DyWM terhadap Metode Pembanding ($H_{4b}$)}",
          "\\label{tab:uji_h4b}", "\\renewcommand{\\arraystretch}{1.15}", "\\setlength{\\tabcolsep}{3pt}", "\\footnotesize",
          "\\begin{tabular}{|l|c|c|c|c|c|c|c|c|}", "\\hline",
          "\\multirow{2}{*}{\\textbf{Pembanding}} & \\multicolumn{4}{c|}{\\textbf{\\textit{Recall} (utama)}} & "
          "\\multicolumn{4}{c|}{\\textbf{\\textit{F1-score} (pendukung)}} \\\\ \\cline{2-9}",
          " & \\textbf{\\textit{Forg.}} & \\textbf{Median $d$} & \\textbf{$p_{\\mathrm{Holm}}$} & \\textbf{$r_{rb}$} & "
          "\\textbf{\\textit{Forg.}} & \\textbf{Median $d$} & \\textbf{$p_{\\mathrm{Holm}}$} & \\textbf{$r_{rb}$} \\\\ \\hline"]
    dywm_full, partial = {}, []
    for o in COMPARATORS:
        rr = {r["metric"]: r for r in h4b if r["comparator"] == o and r.get("p_raw") is not None}
        if len(rr) < 2:
            continue                                   # not run: no row (final-report style)
        name = labels.get(o, o).replace("&", "\\&").replace("_", "\\_")
        if rr["rec"]["n"] < N_FULL:
            name += "$^{\\dagger}$"
            partial.append(f"{labels.get(o, o)}: {rr['rec']['n']} blok")
        cells = []
        for met in ("rec", "f1"):
            r = rr[met]
            if r["n"] == N_FULL:
                dywm_full[met] = r["mean_dywm"]
            cells += [num(r["mean_other"]), num(r["median_d"]), ptex(r["p_holm"]) + ("$^{*}$" if r["reject_H0"] else ""),
                      num(r["r_rb"])]
        t2.append(name + " & " + " & ".join(cells) + " \\\\ \\hline")
    dy = (f"; \\textit{{forgetting}} kelas minoritas DyWM adalah {num(dywm_full['rec'])} (\\textit{{recall}}) dan "
          f"{num(dywm_full['f1'])} (\\textit{{F1-score}})") if len(dywm_full) == 2 else ""
    pt = (" $^{\\dagger}$ Dihitung pada blok berpasangan yang tersedia (" + "; ".join(partial) + ").") if partial else ""
    t2 += ["\\end{tabular}",
           "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize \\textit{Forg.}: rata-rata \\textit{forgetting} kelas minoritas "
           f"metode pembanding antarblok ({N_FULL} blok){dy}. $d$ = DyWM $-$ pembanding per blok ($d < 0$ menguntungkan DyWM). "
           "Uji \\textit{Wilcoxon signed-rank} eksak satu arah dengan koreksi Holm atas seluruh pembanding per metrik; "
           "$^{*}$ $p_{\\mathrm{Holm}} < 0{,}05$." + pt + "}", "\\end{table}"]
    return t1, t2


# ------------------------------------------------------------------ figure: final recall per class
CASE_ORDER = ["blood", "breast", "skin"]
DOMAIN_ORDER = {"blood": ["pbci", "matek", "raabin"], "breast": ["busi", "breast", "busiwhu"], "skin": ["ham10000", "derm"]}
DOMAIN_NAME = {"pbci": "PBC", "matek": "Matek-19", "raabin": "Raabin-WBC", "busi": "BUS MNIST",
               "breast": "Breast-Lesions-USG", "busiwhu": "BUSI-WHU", "ham10000": "HAM10000", "derm": "Derm7pt"}


def plot_recall(final_rows, labels, path):
    """Heat map of mean final recall per (domain, class) x method; DyWM + comparators with all blocks."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: rq4_recall_heatmap.png not written")
        return
    vals, blocks, minor = defaultdict(list), defaultdict(set), {}
    for r in final_rows:
        vals[(r["method"], r["case"], r["domain"], r["cls"])].append(float(r["recall_final"]))
        blocks[r["method"]].add((r["case"], r["order"], r["seed"]))
        mi = r["minority"]
        minor[(r["case"], r["domain"], r["cls"])] = mi if isinstance(mi, bool) else str(mi) == "True"
    methods = [DYWM] + [o for o in COMPARATORS if len(blocks.get(o, ())) == N_FULL]
    rows = []
    for c in CASE_ORDER:
        doms = DOMAIN_ORDER.get(c, []) + sorted({d for (cc, d, _) in minor if cc == c} - set(DOMAIN_ORDER.get(c, [])))
        for d in doms:
            rows += [(c, d, cl) for cl in sorted({cl for (cc, dd, cl) in minor if cc == c and dd == d})]
    if not rows or len(blocks.get(DYWM, ())) == 0:
        return
    R = np.array([[np.mean(vals[(m,) + k]) if vals.get((m,) + k) else np.nan for m in methods] for k in rows])
    short = lambda m: labels.get(m, m).replace(" (ours)", "").replace("ResNet-50", "R50")
    plt.rcParams.update({"font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(max(4.2, 2.3 + 0.42 * len(methods)), 0.26 * len(rows) + 0.6))
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            v = R[i, j]
            ax.text(j, i, "--" if np.isnan(v) else f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 65 else "black")
    lab = [f"{DOMAIN_NAME.get(d, d)}: {cl}{' *' if minor[(c, d, cl)] else ''}" for c, d, cl in rows]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(lab, fontsize=8)
    for t, k in zip(ax.get_yticklabels(), rows):
        if minor[k]:
            t.set_fontweight("bold")
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([short(m) for m in methods], rotation=40, ha="left", rotation_mode="anchor", fontsize=8)
    for i in range(1, len(rows)):
        if rows[i][1] != rows[i - 1][1]:
            ax.axhline(i - 0.5, color="white", lw=3.5 if rows[i][0] != rows[i - 1][0] else 1.2)
    ax.axvline(0.5, color="white", lw=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Final recall (%)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.text(0.01, 0.005, "* (bold) minority class: training share < 1/K in that domain", fontsize=7, color="#444")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="rekap/rq4")
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    labels = {k: v for k, v in (json.load(open(a.labels)) if a.labels else {}).items() if not k.startswith("_")}
    want = set(COMPARATORS + EXTRA + [DYWM])

    long_rows, final_rows, minmaj, problems = [], [], [], []
    finals = defaultdict(dict)                      # method -> key -> {dom: (y, p)}
    for d in sorted(glob.glob(os.path.join(a.root, "*", "*", "*", "o*", "s*"))):
        rel = os.path.relpath(d, a.root).replace(os.sep, "/")
        m = PATH_RE.match(rel)
        if not m or not os.path.isfile(os.path.join(d, "summary.json")):
            continue
        method = f"{TAG_ALIAS.get(m['tag'], m['tag'])}|{m['bb']}"
        if method not in want:
            continue
        key = (m["case"], int(m["order"]), int(m["seed"]))
        B, err = read_block(d)
        if B is None:
            problems.append(f"{rel}: {err}")
            continue
        rows = block_rows(method, key, B)
        long_rows += rows
        for j, dom in enumerate(B["doms"]):
            for c, cls in enumerate(B["classes"]):
                final_rows.append(dict(method=method, case=key[0], order=key[1], seed=key[2], domain=dom, cls=cls,
                                       train_share=float(B["share"][dom][c]),
                                       minority=bool(B["share"][dom][c] < 1.0 / B["C"]),
                                       recall_final=float(B["REC"][B["T"] - 1, j, c])))
        # per block: mean forgetting over minority and over majority (domain, class) pairs
        mi = [r for r in rows if r["minority"]]
        ma = [r for r in rows if not r["minority"]]
        minmaj.append(dict(method=method, case=key[0], order=key[1], seed=key[2],
                           min_F_rec=float(np.mean([r["F_rec"] for r in mi])) if mi else float("nan"),
                           maj_F_rec=float(np.mean([r["F_rec"] for r in ma])) if ma else float("nan"),
                           min_F_f1=float(np.mean([r["F_f1"] for r in mi])) if mi else float("nan"),
                           maj_F_f1=float(np.mean([r["F_f1"] for r in ma])) if ma else float("nan"),
                           rho_rec=spearman([r["train_share"] for r in rows], [r["F_rec"] for r in rows]),
                           rho_f1=spearman([r["train_share"] for r in rows], [r["F_f1"] for r in rows]),
                           n_pairs=len(rows), n_minority_pairs=len(mi)))
        if method in (DYWM, VIMFT):
            finals[method][key] = B["preds_final"]

    write_csv(os.path.join(a.out, "perclass_long.csv"), long_rows)
    write_csv(os.path.join(a.out, "final_recall.csv"), final_rows)
    write_csv(os.path.join(a.out, "block_minmaj.csv"), minmaj)
    mm = defaultdict(dict)
    for r in minmaj:
        mm[r["method"]][(r["case"], r["order"], r["seed"])] = r

    out_txt = []
    # H4a: within ViM-FT, do minority classes forget more than majority classes?
    # ---------------- H4a (ViM-FT)
    h4a = []
    for metric in ("rec", "f1"):
        ft = mm.get(VIMFT, {})
        keys = sorted(k for k, r in ft.items() if not math.isnan(r[f"min_F_{metric}"]) and not math.isnan(r[f"maj_F_{metric}"]))
        d = np.array([ft[k][f"min_F_{metric}"] - ft[k][f"maj_F_{metric}"] for k in keys])
        t = wilcoxon_exact(d, "greater")
        h4a.append(dict(test=f"minority F > majority F ({'recall' if metric == 'rec' else 'F1'}), ViM-FT",
                        role="main" if metric == "rec" else "supporting", n=len(keys),
                        mean_minority=float(np.mean([ft[k][f'min_F_{metric}'] for k in keys])) if keys else float("nan"),
                        mean_majority=float(np.mean([ft[k][f'maj_F_{metric}'] for k in keys])) if keys else float("nan"),
                        median_d=t["median_d"], p=t["p"], r_rb=t["r_rb"], reject_H0=t["p"] < ALPHA))
        rhos = np.array([ft[k][f"rho_{metric}"] for k in sorted(ft)])
        rhos_ok = rhos[~np.isnan(rhos)]
        t2 = wilcoxon_exact(rhos_ok, "less")
        h4a.append(dict(test=f"Spearman rho(train share, F) < 0 ({'recall' if metric == 'rec' else 'F1'}), ViM-FT",
                        role="main (supporting analysis)" if metric == "rec" else "supporting", n=len(rhos_ok),
                        mean_minority=float("nan"), mean_majority=float("nan"),
                        median_d=float(np.median(rhos_ok)) if len(rhos_ok) else float("nan"),
                        p=t2["p"], r_rb=t2["r_rb"], reject_H0=t2["p"] < ALPHA))
    write_csv(os.path.join(a.out, "h4a.csv"), h4a)
    write_csv(os.path.join(a.out, "spearman_blocks.csv"),
              [dict(method=r["method"], case=r["case"], order=r["order"], seed=r["seed"], rho_rec=r["rho_rec"],
                    rho_f1=r["rho_f1"], n_pairs=r["n_pairs"]) for r in minmaj if r["method"] == VIMFT])

    # H4b: does DyWM forget less on minority classes than each comparator (Holm per metric)?
    # ---------------- H4b (DyWM vs comparators, minority forgetting)
    h4b = []
    for metric in ("rec", "f1"):
        block = []
        for o in COMPARATORS:
            if o not in mm:
                block.append(dict(metric=metric, comparator=o, label=labels.get(o, o), n=0, status="not run yet"))
                continue
            keys = sorted(k for k in set(mm[DYWM]) & set(mm[o])
                          if not math.isnan(mm[DYWM][k][f"min_F_{metric}"]) and not math.isnan(mm[o][k][f"min_F_{metric}"]))
            xa = np.array([mm[DYWM][k][f"min_F_{metric}"] for k in keys])
            xb = np.array([mm[o][k][f"min_F_{metric}"] for k in keys])
            t = wilcoxon_exact(xa - xb, "less")
            block.append(dict(metric=metric, comparator=o, label=labels.get(o, o), n=len(keys),
                              status="complete" if len(keys) == N_FULL else f"partial ({len(keys)}/{N_FULL})",
                              mean_dywm=float(xa.mean()), mean_other=float(xb.mean()), median_d=t["median_d"],
                              p_raw=t["p"], r_rb=t["r_rb"]))
        adj = holm([b.get("p_raw") for b in block])
        for b, pa in zip(block, adj):
            b["p_holm"] = pa
            b["reject_H0"] = pa is not None and pa < ALPHA
        h4b += block
    write_csv(os.path.join(a.out, "h4b.csv"), h4b)

    # ---------------- McNemar DyWM vs ViM-FT (final models, pooled test sets)
    mc = []
    for k in sorted(set(finals[DYWM]) & set(finals[VIMFT])):
        yb, pa_, pb_ = [], [], []
        ok = True
        for dom in finals[DYWM][k]:
            y1, p1 = finals[DYWM][k][dom]
            y2, p2 = finals[VIMFT][k].get(dom, (None, None))
            if y2 is None or len(y1) != len(y2) or not np.array_equal(y1, y2):
                problems.append(f"McNemar {k} {dom}: test labels differ in order/length between DyWM and ViM-FT")
                ok = False
                break
            yb.append(y1); pa_.append(p1); pb_.append(p2)
        if not ok:
            continue
        y, p1, p2 = np.concatenate(yb), np.concatenate(pa_), np.concatenate(pb_)
        # discordant pairs for McNemar
        b = int(np.sum((p1 == y) & (p2 != y)))           # DyWM right, ViM-FT wrong
        c = int(np.sum((p1 != y) & (p2 == y)))
        p = mcnemar_exact(b, c)
        mc.append(dict(case=k[0], order=k[1], seed=k[2], n_test=len(y), dywm_only_correct=b, vimft_only_correct=c,
                       p=p, significant=p < ALPHA, favours="DyWM" if b > c else ("ViM-FT" if c > b else "none")))
    write_csv(os.path.join(a.out, "mcnemar.csv"), mc)

    # ---------------- text summary
    def line(s=""):
        out_txt.append(s)
        print(s)
    line(f"blocks read: {len(minmaj)}   problems: {len(problems)}")
    for pmsg in problems[:10]:
        line("  " + pmsg)
    line("\n== H4a (ViM-FT)")
    for r in h4a:
        line(f"  {r['test']:<58} n={r['n']:<3} median={r['median_d']:7.2f} p={fmt_p(r['p']):>8} r_rb={r['r_rb']:5.2f} "
             f"{'REJECT H0' if r['reject_H0'] else 'keep H0'}"
             + (f"  (mean minority {r['mean_minority']:.2f} vs majority {r['mean_majority']:.2f})"
                if not math.isnan(r['mean_minority']) else ""))
    line("\n== H4b (minority forgetting, DyWM lower; Holm over comparators)")
    for r in h4b:
        if r.get("p_raw") is None:
            line(f"  [{r['metric']}] {r['label']:<28} {r['status']}")
            continue
        line(f"  [{r['metric']}] {r['label']:<28} n={r['n']:<3} DyWM {r['mean_dywm']:6.2f} vs {r['mean_other']:6.2f} "
             f"median d={r['median_d']:7.2f} p_holm={fmt_p(r['p_holm']):>8} r_rb={r['r_rb']:5.2f} {'*' if r['reject_H0'] else ''}")
    if mc:
        sig = [r for r in mc if r["significant"]]
        line(f"\n== McNemar DyWM vs ViM-FT (final models): {len(sig)}/{len(mc)} blocks p < 0.05 "
             f"({sum(r['favours'] == 'DyWM' for r in sig)} favour DyWM, {sum(r['favours'] == 'ViM-FT' for r in sig)} favour ViM-FT)")
    with open(os.path.join(a.out, "rq4_summary.txt"), "w") as fh:
        fh.write("\n".join(out_txt) + "\n")

    # ---------------- LaTeX (thesis style: \hline, decimal comma) + recall heat map
    t_h4a, t_h4b = build_tex(h4a, h4b, labels)
    for name, t in (("tab_h4a.tex", t_h4a), ("tab_h4b.tex", t_h4b), ("rq4_tables.tex", t_h4a + [""] + t_h4b)):
        with open(os.path.join(a.out, name), "w") as fh:
            fh.write("\n".join(t) + "\n")
    plot_recall(final_rows, labels, os.path.join(a.out, "rq4_recall_heatmap.png"))
    print(f"\nwritten to {a.out}/")


if __name__ == "__main__":
    main()
