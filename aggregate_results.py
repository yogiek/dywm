#!/usr/bin/env python3
"""
aggregate_results.py  --  read-only recap of every finished run (Bab 4).

Reads  results/<method_tag>/<backbone>/<case>/o<order>/s<seed>/summary.json  (common.py format)
and writes, into --out (default: rekap/):

  per_block.csv        one row per finished block: Avg / Forgetting / BWT (macro-F1 and accuracy),
                       final-row macro-F1 per domain, efficiency, GPU, split hashes
  status.csv           per method x case: finished / expected blocks, running and missing blocks
  summary_case.csv     mean, SEM, n per method x case (macro-F1 and accuracy)
  summary_overall.csv  mean, SEM, n per method over all finished blocks (+ "complete" flag)
  table_main.tex       LaTeX table: Avg macro-F1 and Forgetting (mean +- SEM) per case and overall
  checks.txt           consistency checks: recomputed CL metrics vs summary.json, split hashes
                       that differ between methods, mixed GPUs, duplicate blocks

A block folder that exists but has no summary.json is reported as RUNNING (common.py writes
summary.json atomically only when the run has finished); the number of evaluated tasks is
read from preds/t<k>_*.npz.

Nothing in results/ is modified.

Usage
  python aggregate_results.py                      # results/ -> rekap/
  python aggregate_results.py --root results --out rekap --split test
  python aggregate_results.py --labels labels.json # optional display names {"dywm|vim_base": "DyWM", ...}
  python aggregate_results.py --methods dywm,vim_ft --case blood
  python aggregate_results.py --exclude "" --split val   # include the EWC lambda grid (selection uses val)
  python aggregate_results.py --exclude ewc_grid_       # keep DUCT in the tables (not part of the study)
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

# Design of the study (Bab 3): cyclic orders x seeds 0..2 -> 9 + 9 + 6 = 24 blocks
# Expected blocks per case: orders x seeds.
EXPECTED = {"blood": [1, 2, 3], "breast": [1, 2, 3], "skin": [1, 2]}
SEEDS = [0, 1, 2]
CASES = list(EXPECTED)
N_EXPECTED = {c: len(o) * len(SEEDS) for c, o in EXPECTED.items()}
N_TOTAL = sum(N_EXPECTED.values())
N_DOMAINS = {"blood": 3, "breast": 3, "skin": 2}
# joint training (upper reference) has one run per (case, seed), stored as order 1
JOINT_EXPECTED = {c: [1] for c in EXPECTED}


def is_joint(method_key):
    return method_key.split("|")[0].startswith("joint")


def expected_for(method_key):
    return JOINT_EXPECTED if is_joint(method_key) else EXPECTED


def n_total_for(method_key):
    return sum(len(o) * len(SEEDS) for o in expected_for(method_key).values())

# Folder names that denote the same ablation.
TAG_ALIAS = {"dywm_notau_nocb": "dywm_nocb_notau"}   # same ablation, folder named either way
DEFAULT_LABELS = (os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")
                  if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")) else None)
# results/<method_tag>/<backbone>/<case>/o<order>/s<seed>
PATH_RE = re.compile(r"(?P<tag>[^/]+)/(?P<bb>[^/]+)/(?P<case>[^/]+)/o(?P<order>\d+)/s(?P<seed>\d+)$")


# ----------------------------------------------------------------------------- helpers
def mean_sem(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(xs) / n
    if n == 1:
        return m, float("nan"), 1
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, sd / math.sqrt(n), n


def cl_from_matrix(R):
    """Avg, Forgetting (max over checkpoints k in [i, T-2]), BWT -- same definition as Bab 2/3."""
    T = len(R)
    avg = sum(R[T - 1]) / T
    if T < 2:
        return avg, 0.0, 0.0
    f = [max(R[k][i] for k in range(i, T - 1)) - R[T - 1][i] for i in range(T - 1)]
    b = [R[T - 1][i] - R[i][i] for i in range(T - 1)]
    return avg, sum(f) / len(f), sum(b) / len(b)


def num(v, d=2):
    """number for LaTeX in Indonesian style: decimal comma, real minus sign"""
    t = f"{v:.{d}f}".replace(".", ",")
    return "$-$" + t[1:] if t.startswith("-") else t


def fmt(m, s, d=2):
    if isinstance(m, float) and math.isnan(m):
        return "--"
    return num(m, d) if (isinstance(s, float) and math.isnan(s)) else f"{num(m, d)} $\\pm$ {num(s, d)}"


def key_of(tag, bb):
    return f"{tag}|{bb}"


def default_label(key):
    tag, bb = key.split("|")
    return tag if bb == "vim_base" else f"{tag} ({bb})"


# ----------------------------------------------------------------------------- scan
def scan(root, split, methods=None, case_filter=None, exclude=()):
    rows, running, problems = [], [], []
    seen = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "*", "*", "o*", "s*"))):
        if not os.path.isdir(d):
            continue
        rel = os.path.relpath(d, root).replace(os.sep, "/")
        mt = PATH_RE.match(rel)
        if not mt:
            continue
        tag, bb, case = mt["tag"], mt["bb"], mt["case"]
        tag = TAG_ALIAS.get(tag, tag)
        order, seed = int(mt["order"]), int(mt["seed"])
        if methods and tag not in methods:
            continue
        if any(tag.startswith(x) for x in exclude):
            continue
        if case_filter and case != case_filter:
            continue
        sp = os.path.join(d, "summary.json")
        # No summary.json yet -> the block is still running (or was killed); report how far it got.
        if not os.path.isfile(sp):
            npz = glob.glob(os.path.join(d, "preds", "t*_*.npz"))
            tasks = sorted({int(re.match(r"t(\d+)_", os.path.basename(p)).group(1)) for p in npz})
            running.append(dict(method=key_of(tag, bb), case=case, order=order, seed=seed,
                                tasks_evaluated=max(tasks) if tasks else 0, path=rel))
            continue
        try:
            with open(sp) as fh:
                S = json.load(fh)
        except Exception as e:                       # truncated / corrupt file
            problems.append(f"UNREADABLE {rel}/summary.json: {e}")
            continue
        # the folder path is authoritative, but the file must agree with it
        # The folder path must agree with the content of summary.json.
        for k, v in (("case", case), ("order", order), ("seed", seed), ("backbone", bb)):
            if S.get(k) != v:
                problems.append(f"PATH/FILE MISMATCH {rel}: {k} folder={v} file={S.get(k)}")
        key = (key_of(tag, bb), case, order, seed)
        if key in seen:
            problems.append(f"DUPLICATE block {key}: {seen[key]} and {rel}")
            continue
        seen[key] = rel

        Rf = S["matrix"][split]["f1_macro"]
        Ra = S["matrix"][split]["accuracy"]
        clf, cla = S["cl"][split]["f1_macro"], S["cl"][split]["accuracy"]

        # consistency: recompute from the R matrix
        # Recompute Avg / Forgetting / BWT from the stored matrix to catch inconsistent files.
        for name, R, cl in (("f1_macro", Rf, clf), ("accuracy", Ra, cla)):
            a, f, b = cl_from_matrix(R)
            for lab, mine, theirs in (("average", a, cl["average"]), ("forgetting", f, cl["forgetting"]),
                                      ("bwt", b, cl["bwt"])):
                if abs(mine - theirs) > 1e-6:
                    problems.append(f"CL METRIC {rel} {name}.{lab}: summary={theirs:.6f} recomputed={mine:.6f}")

        eff = S.get("efficiency", {}) or {}
        T = len(S["domains"])
        row = dict(
            method=key_of(tag, bb), method_tag=tag, backbone=bb, case=case, order=order, seed=seed,
            domains="->".join(S["domains"]),
            avg_f1=clf["average"], forgetting_f1=clf["forgetting"], bwt_f1=clf["bwt"],
            avg_acc=cla["average"], forgetting_acc=cla["forgetting"], bwt_acc=cla["bwt"],
            last_task_f1=Rf[T - 1][T - 1],
            params=eff.get("params"), gflops=eff.get("gflops"),
            train_time_h=(eff.get("train_time_sec") or 0) / 3600 if eff.get("train_time_sec") is not None else None,
            peak_gpu_mem_mb=eff.get("peak_gpu_mem_mb"), inference_ms=eff.get("inference_ms_per_image"),
            gpu=(S.get("env") or {}).get("gpu", ""), finished=S.get("finished", ""),
            evaluated_from=S.get("evaluated_from", ""),
            lambda_=(S.get("hparams") or {}).get("lambda"), gamma=(S.get("hparams") or {}).get("gamma"),
            path=rel,
        )
        for j, dom in enumerate(S["domains"]):
            row[f"final_f1_{dom}"] = Rf[T - 1][j]
        row["_split_hash"] = S.get("split_hash", {})
        rows.append(row)
    return rows, running, problems


# ----------------------------------------------------------------------------- outputs
def write_csv(path, rows, cols=None):
    if not rows:
        with open(path, "w") as fh:
            fh.write("")
        return
    if cols is None:
        cols = []
        for r in rows:
            for k in r:
                if not k.startswith("_") and k not in cols:
                    cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in cols})


# Finished / running / missing blocks per method and case.
def build_status(rows, running, methods):
    done = defaultdict(set)
    for r in rows:
        done[(r["method"], r["case"])].add((r["order"], r["seed"]))
    run = defaultdict(list)
    for r in running:
        run[(r["method"], r["case"])].append(r)
    out = []
    for m in methods:
        tot_done = 0
        for c in CASES:
            exp = {(o, s) for o in expected_for(m)[c] for s in SEEDS}
            got = done[(m, c)] & exp
            extra = done[(m, c)] - exp
            rr = run[(m, c)]
            rset = {(x["order"], x["seed"]) for x in rr}
            miss = sorted(exp - got - rset)
            tot_done += len(got)
            out.append(dict(
                method=m, case=c, finished=len(got), expected=len(exp),
                running=";".join(f"o{x['order']}s{x['seed']}(task {x['tasks_evaluated']}/{N_DOMAINS[c]} evaluated)"
                                 for x in sorted(rr, key=lambda x: (x["order"], x["seed"]))),
                missing=";".join(f"o{o}s{s}" for o, s in miss),
                unexpected=";".join(f"o{o}s{s}" for o, s in sorted(extra)),
                status=("complete" if len(got) == len(exp) else ("running" if rr else "incomplete"))))
        out.append(dict(method=m, case="ALL", finished=tot_done, expected=n_total_for(m),
                        running="", missing="", unexpected="",
                        status="complete" if tot_done == n_total_for(m) else "partial"))
    return out


METRIC_COLS = ["avg_f1", "forgetting_f1", "bwt_f1", "avg_acc", "forgetting_acc", "bwt_acc", "last_task_f1"]


def summarise(rows, group_keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in group_keys)].append(r)
    out = []
    for key, rs in sorted(g.items()):
        d = dict(zip(group_keys, key))
        d["n"] = len(rs)
        for mcol in METRIC_COLS:
            m, s, _ = mean_sem([r[mcol] for r in rs])
            d[f"{mcol}_mean"], d[f"{mcol}_sem"] = m, s
        for ecol in ("train_time_h", "peak_gpu_mem_mb", "inference_ms", "gflops", "params"):
            m, _, _ = mean_sem([r[ecol] for r in rs if r[ecol] is not None])
            d[f"{ecol}_mean"] = m
        out.append(d)
    return out


def check_hashes(rows):
    """All methods must use the same split for a given case/order/seed/domain."""
    ref = defaultdict(lambda: defaultdict(set))
    for r in rows:
        for dom, h in r["_split_hash"].items():
            ref[(r["case"], r["seed"], dom)][h].add(r["method"])
    msgs = []
    for (case, seed, dom), hs in sorted(ref.items()):
        if len(hs) > 1:
            parts = [f"{h[:10]}: {sorted(ms)}" for h, ms in hs.items()]
            msgs.append(f"SPLIT HASH differs for {case} seed{seed} {dom}: " + " | ".join(parts))
    return msgs


def check_gpus(rows):
    by = defaultdict(set)
    for r in rows:
        by[r["method"]].add(r["gpu"] or "?")
    allg = set().union(*by.values()) if by else set()
    msgs = []
    if len(allg) > 1:
        msgs.append("GPUs found across runs: " + ", ".join(sorted(allg)))
        for m, gs in sorted(by.items()):
            if len(gs) > 1:
                msgs.append(f"  {m} ran on several GPUs: {sorted(gs)} (training time not comparable)")
    return msgs


# Case names in the LaTeX tables (Indonesian, as used in the dissertation).
CASE_ID = {"blood": "Sel darah", "breast": "Lesi payudara", "skin": "Lesi kulit"}
# Ablation variants (RQ3) get their own table; everything else goes into the main table (RQ2).
ABLATION_KEYS = ["dywm_notau|vim_base", "dywm_nocb|vim_base", "dywm_nocb_notau|vim_base",
                 "vim_ssm_ewc|vim_base", "vim_proj_ewc|vim_base", "ewc|vim_base"]


def latex_table(case_sum, overall, status, labels, order, label="tab:hasil_utama",
                caption="Rata-rata \\textit{Macro F1-score} dan \\textit{Forgetting} pada Data Uji"):
    """Bab 4 style table (\\hline, Indonesian case names). Best Avg macro-F1 per column (CL methods only) in bold."""
    st = {(s["method"], s["case"]): s for s in status}
    cs = {(r["method"], r["case"]): r for r in case_sum}
    ov = {r["method"]: r for r in overall}
    cols = CASES + ["ALL"]

    def cell(m, c):
        return cs.get((m, c)) if c != "ALL" else (ov.get(m) if ov.get(m) and ov[m]["complete"] else None)

    # Best Avg macro-F1 per column (continual-learning methods only, joint training excluded) is printed in bold.
    best = {}
    for c in cols:
        vals = [(cell(m, c)["avg_f1_mean"], m) for m in order if cell(m, c) and not is_joint(m)]
        best[c] = max(vals)[1] if vals else None
    incomplete = False
    L = ["% Generated by aggregate_results.py -- re-run the script instead of editing by hand.",
         "\\begin{table}[ht]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\renewcommand{\\arraystretch}{1.15}", "\\setlength{\\tabcolsep}{2.5pt}", "\\scriptsize",
         "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{|l|" + "c|c|" * len(cols) + "}", "\\hline",
         "\\multirow{2}{*}{\\textbf{Metode}} & " + " & ".join(
             f"\\multicolumn{{2}}{{c|}}{{\\textbf{{{CASE_ID.get(c, 'Keseluruhan')}}}}}" for c in cols) + " \\\\ \\cline{2-"
         + str(1 + 2 * len(cols)) + "}",
         " & " + " & ".join(["Avg F1 $\\uparrow$ & \\textit{Forg.} $\\downarrow$"] * len(cols)) + " \\\\ \\hline"]
    for m in order:
        cells = []
        for c in cols:
            r = cell(m, c)
            if c != "ALL" and st.get((m, c), {}).get("status") != "complete":
                incomplete = True
            if r is None:
                cells += ["--", "--"]
                continue
            a = fmt(r["avg_f1_mean"], r["avg_f1_sem"])
            if best[c] == m:
                a = "\\textbf{" + a + "}"
            cells += [a, "--" if is_joint(m) else fmt(r["forgetting_f1_mean"], r["forgetting_f1_sem"])]
        name = labels.get(m, default_label(m)).replace("&", "\\&").replace("_", "\\_")
        L.append(name + " & " + " & ".join(cells) + " \\\\ \\hline")
    L.append("\\end{tabular}}")
    note = ("Nilai adalah rata-rata $\\pm$ SEM antarblok (24 blok; \\textit{joint training}: 9 \\textit{run}). "
            "Avg F1: rata-rata \\textit{macro F1-score} seluruh domain setelah domain terakhir; \\textit{Forg.}: "
            "\\textit{forgetting} \\textit{macro F1-score}. Nilai tebal: Avg F1 tertinggi pada kolom tersebut.")
    if incomplete:
        note += " -- : hasil belum lengkap untuk kolom tersebut."
    L.append("\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize " + note + "}")
    L.append("\\end{table}")
    return "\n".join(L)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="rekap")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--labels", default=DEFAULT_LABELS, help='JSON {"<method_tag>|<backbone>": "Display name"}')
    ap.add_argument("--methods", default=None, help="comma-separated method_tag filter")
    ap.add_argument("--case", default=None, choices=CASES)
    ap.add_argument("--exclude", default="ewc_grid_,duct",
                    help="comma-separated method_tag prefixes to skip (default: ewc_grid_ = the EWC lambda-selection "
                         "grid runs, duct = DUCT, not part of the reported comparison; use '' to keep all)")
    a = ap.parse_args()

    if not os.path.isdir(a.root):
        sys.exit(f"results folder not found: {a.root}")
    os.makedirs(a.out, exist_ok=True)
    labels = {}
    if a.labels:
        with open(a.labels) as fh:
            labels = json.load(fh)

    methods_f = set(a.methods.split(",")) if a.methods else None
    excl = tuple(x for x in a.exclude.split(",") if x)
    rows, running, problems = scan(a.root, a.split, methods_f, a.case, excl)
    methods = sorted({r["method"] for r in rows} | {r["method"] for r in running})
    # table order: labels file order first, then alphabetical
    order = [m for m in labels if m in methods] + [m for m in methods if m not in labels]

    status = build_status(rows, running, order)
    case_sum = summarise(rows, ["method", "case"])
    overall = summarise(rows, ["method"])
    n_by = {s["method"]: s["finished"] for s in status if s["case"] == "ALL"}
    for r in overall:
        r["complete"] = n_by.get(r["method"], 0) == n_total_for(r["method"])
    for r in rows:
        r["label"] = labels.get(r["method"], default_label(r["method"]))

    write_csv(os.path.join(a.out, "per_block.csv"),
              sorted(rows, key=lambda r: (order.index(r["method"]), CASES.index(r["case"]) if r["case"] in CASES else 9,
                                          r["order"], r["seed"])))
    write_csv(os.path.join(a.out, "status.csv"), status)
    write_csv(os.path.join(a.out, "running.csv"), running)
    write_csv(os.path.join(a.out, "summary_case.csv"), case_sum)
    write_csv(os.path.join(a.out, "summary_overall.csv"), overall)
    main_order = [m for m in order if m not in ABLATION_KEYS]
    abl_order = [m for m in order if m == "dywm|vim_base" or m in ABLATION_KEYS]
    with open(os.path.join(a.out, "table_main.tex"), "w") as fh:
        fh.write(latex_table(case_sum, overall, status, labels, main_order) + "\n")
    with open(os.path.join(a.out, "table_ablation.tex"), "w") as fh:
        fh.write(latex_table(case_sum, overall, status, labels, abl_order, label="tab:hasil_ablasi",
                             caption="Rata-rata \\textit{Macro F1-score} dan \\textit{Forgetting} DyWM dan Varian Ablasi "
                                     "pada Data Uji") + "\n")

    checks = problems + check_hashes(rows) + check_gpus(rows)
    with open(os.path.join(a.out, "checks.txt"), "w") as fh:
        fh.write("\n".join(checks) + ("\n" if checks else "no problems found\n"))

    # ---------------- console overview
    print(f"split = {a.split}   finished blocks = {len(rows)}   running/incomplete folders = {len(running)}\n")
    w = max([len(labels.get(m, default_label(m))) for m in order] + [10])
    print(f"{'method':<{w}}  " + "  ".join(f"{c:>8}" for c in CASES) + f"  {'total':>8}   Avg F1   Forg.")
    for m in order:
        cells = [next(s for s in status if s["method"] == m and s["case"] == c) for c in CASES]
        tot = next(s for s in status if s["method"] == m and s["case"] == "ALL")
        o = next((r for r in overall if r["method"] == m), None)
        mark = lambda s: f"{s['finished']}/{s['expected']}" + ("*" if s["status"] == "running" else "")
        tail = f"{o['avg_f1_mean']:7.2f}  {o['forgetting_f1_mean']:6.2f}" if o else "      --      --"
        print(f"{labels.get(m, default_label(m)):<{w}}  " + "  ".join(f"{mark(s):>8}" for s in cells)
              + f"  {tot['finished']:>3}/{n_total_for(m):<4}  {tail}" + ("" if o and o["complete"] else "  (partial)"))
    print("\n* = at least one block still running.  Avg F1 / Forg. = mean over finished blocks (macro-F1, test).")
    if checks:
        print(f"\n{len(checks)} check message(s) -> {os.path.join(a.out, 'checks.txt')}")
        for c in checks[:15]:
            print("  " + c)
    print(f"\nwritten to {a.out}/: per_block.csv status.csv running.csv summary_case.csv "
          "summary_overall.csv table_main.tex table_ablation.tex checks.txt")


if __name__ == "__main__":
    main()
