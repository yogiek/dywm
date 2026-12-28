"""
result.py -- collect every finished run (results/<method>/<backbone>/<case>/o<order>/s<seed>/summary.json):
  * results/all_runs.csv        one row per run (input of sig_test.py)
  * results/results_summary.xlsx  Excel workbook (summary, one sheet per model, per-domain,
                                  cross-domain, significance tests if available, protocol info)
  * printed report per model and case: per-run table, Mean +/- SEM, forgetting, BWT, paper-style

  python result.py                         # all models
  python result.py METHOD=ewc BACKBONE=cnn # filter
  python result.py INCLUDE_GRID=1          # also include lambda-grid runs
Requires: pip install openpyxl
"""
import os
import sys
import glob
import json
import hashlib
import datetime
import numpy as np
import pandas as pd
import common as C

# (column, short label, long label)
# Column groups of the report: (column in all_runs.csv, short label, long label)
MAIN = [("avg_precision_macro", "Prec", "Avg Precision Macro"),
        ("avg_recall_macro", "Rec", "Avg Recall Macro"),
        ("avg_accuracy", "ACC", "Avg Accuracy"),
        ("avg_f1_macro", "Macro-F1", "Avg Macro F1"),
        ("avg_precision_weighted", "Prec-W", "Avg Precision Weighted"),
        ("avg_recall_weighted", "Rec-W", "Avg Recall Weighted"),
        ("avg_f1_weighted", "F1-W", "Avg F1 Weighted")]
FORG = [("forg_precision_macro", "F-Prec", "Forgetting Precision Macro"),
        ("forg_recall_macro", "F-Rec", "Forgetting Recall Macro"),
        ("forg_accuracy", "F-ACC", "Forgetting Accuracy"),
        ("forg_f1_macro", "F-F1", "Forgetting Macro F1")]
BWT = [("bwt_accuracy", "BWT-ACC", "BWT Accuracy"),
       ("bwt_f1_macro", "BWT-F1", "BWT Macro F1")]
EFF = [("params", "Params"), ("gflops", "GFLOPs"), ("train_time_min", "Train time (min)"),
       ("peak_gpu_mem_mb", "Peak GPU (MB)"), ("inference_ms_per_image", "Inference (ms/img)")]


def load_runs(include_grid=False):
    rows, dom_rows = [], []
    for p in sorted(glob.glob(os.path.join(C.RESULTS_ROOT, "*", "*", "*", "o*", "s*", "summary.json"))):
        s = json.load(open(p))
        if any(k in s["method_tag"] for k in ("grid", "optuna", "smoke")) and not include_grid:
            continue
        te = s["cl"]["test"]
        label = f"{s['backbone']}-{s['method_tag']}"
        r = {"model": label, "method": s["method_tag"], "backbone": s["backbone"],
             "case": s["case"], "order": s["order"], "seed": s["seed"],
             "domains": " -> ".join(s["domains"]),
             "run_dir": os.path.dirname(p),
             # one key for the whole split of the block: sig_test.py refuses unpaired comparisons
             "split_key": hashlib.sha1(json.dumps(s["split_hash"], sort_keys=True).encode()).hexdigest()[:16]}
        for m in C.METRICS:
            r[f"avg_{m}"] = te[m]["average"]
            r[f"forg_{m}"] = te[m]["forgetting"]
            r[f"bwt_{m}"] = te[m]["bwt"]
        for d, met in s["final_test"].items():
            r[f"acc_{d}"] = met["accuracy"]
            r[f"f1_{d}"] = met["f1_macro"]
            dr = {"model": label, "case": s["case"], "order": s["order"], "seed": s["seed"],
                  "domain": d, "domain_name": C.DOMAINS[d]["name"] if d in C.DOMAINS else d,
                  "position_in_order": s["domains"].index(d) + 1, "n_test": met["support"]}
            for m in C.METRICS:
                dr[m] = met[m]
            for cname, v in zip(s["classes"], met["per_class_recall"]):
                dr[f"recall_{cname}"] = v
            dom_rows.append(dr)
        e = s["efficiency"]
        r.update({"params": e["params"], "gflops": e["gflops"], "train_time_min": e["train_time_sec"] / 60.0,
                  "peak_gpu_mem_mb": e["peak_gpu_mem_mb"], "inference_ms_per_image": e["inference_ms_per_image"]})
        for k, v in s["hparams"].items():
            r[f"hp_{k}"] = v
        env = s.get("env", {})
        r["gpu"], r["torch"], r["host"] = env.get("gpu"), env.get("torch"), env.get("host")
        r["best_epochs"] = ",".join(str(t["best_epoch"]) for t in s["tasks"])
        r["finished"] = s["finished"]
        r["_R_acc"] = s["matrix"]["test"]["accuracy"]
        r["_R_f1"] = s["matrix"]["test"]["f1_macro"]
        r["_domains"] = s["domains"]
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(dom_rows)


def sem(x):
    x = pd.Series(x, dtype=float).dropna()
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def fmt(m, s):
    if pd.isna(m):
        return "N/A"
    return f"{m:.2f} ± {s:.2f}" if not pd.isna(s) else f"{m:.2f}"


def print_report(df):
    for (lab, case), g in df.groupby(["model", "case"]):
        g = g.sort_values(["order", "seed"])
        n = len(g)
        expected = len(C.get_orders(case)) * len(C.SEEDS)
        print("\n===================== AGGREGATING CONTINUAL LEARNING RUNS =====================")
        print(f" Model : {lab}    Case : {case}    Runs : n={n}"
              + ("" if n == expected else f"   [INCOMPLETE: expected {expected}]"))
        print("=================================================================================")
        print("\n--- Per-run results (test set, %) ---")
        cols = MAIN[:4] + FORG[2:] + BWT[:1]
        print(f"{'order':>5}{'seed':>5}  " + "".join(f"{c[1]:>10}" for c in cols) + "   domains")
        for _, r in g.iterrows():
            print(f"{r['order']:>5}{r['seed']:>5}  " + "".join(f"{r[c[0]]:>10.2f}" for c in cols) + f"   {r['domains']}")
        print(f"\n--- Mean +/- SEM across the {n} runs (%) ---")
        for c, _, long in MAIN:
            print(f"{long:<28}: {g[c].mean():.2f}% +/- {sem(g[c]):.2f}%")
        print(f"\n--- Forgetting (Mean +/- SEM across {n} runs, %) ---")
        for c, _, long in FORG:
            print(f"{long:<28}: {g[c].mean():.2f}% +/- {sem(g[c]):.2f}%")
        print(f"\n--- Backward Transfer / BWT (Mean +/- SEM across {n} runs, %) ---")
        for c, _, long in BWT:
            print(f"{long:<28}: {g[c].mean():.2f}% +/- {sem(g[c]):.2f}%")
        print(f"\n Paper-style Output (Mean +/- SEM, n={n}, all in %):")
        for c, short, _ in [MAIN[0], MAIN[1], MAIN[2], MAIN[3], FORG[2], FORG[3], BWT[0]]:
            print(f"{short:<10}(%) {g[c].mean():6.2f} +/- {sem(g[c]):.2f}")


def build_summary(df):
    rows_txt, rows_num = [], []
    for (lab, case), g in df.groupby(["model", "case"]):
        base = {"Model": lab, "Backbone": g.backbone.iloc[0], "Method": g.method.iloc[0], "Case": case,
                "n runs": len(g), "Orders": len(g.order.unique()), "Seeds": len(g.seed.unique())}
        t, nm = dict(base), dict(base)
        for c, short, _ in MAIN + FORG + BWT:
            t[short] = fmt(g[c].mean(), sem(g[c]))
            nm[f"{short} mean"] = g[c].mean()
            nm[f"{short} SEM"] = sem(g[c])
        for c, long in EFF:
            v = g[c].mean() if g[c].notna().any() else np.nan
            t[long] = v
            nm[long] = v
        hp = [c for c in g.columns if c.startswith("hp_lambda")]
        if hp:
            t["lambda"] = nm["lambda"] = g[hp[0]].iloc[0]
        rows_txt.append(t)
        rows_num.append(nm)
    return pd.DataFrame(rows_txt), pd.DataFrame(rows_num)


def build_cross_domain(df):
    """Source-only table from row 0 of R (model after task 1, i.e. trained on one domain only)."""
    rows = []
    for (lab, case), g in df.groupby(["model", "case"]):
        doms = C.CASES[case]
        acc = {s: {t: [] for t in doms} for s in doms}
        f1 = {s: {t: [] for t in doms} for s in doms}
        for _, r in g.iterrows():
            order = r["_domains"]
            for j, tgt in enumerate(order):
                acc[order[0]][tgt].append(r["_R_acc"][0][j])
                f1[order[0]][tgt].append(r["_R_f1"][0][j])
        for s in doms:
            row = {"Model": lab, "Case": case, "Trained on (task 1)": s}
            for t in doms:
                row[f"ACC on {t}"] = np.mean(acc[s][t]) if acc[s][t] else np.nan
            for t in doms:
                row[f"Macro-F1 on {t}"] = np.mean(f1[s][t]) if f1[s][t] else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def build_oracle(df):
    """Supplementary PackNet oracle (task-id) results, from <run_dir>/oracle_taskid.json."""
    rows = []
    for _, r in df.iterrows():
        p = os.path.join(r["run_dir"], "oracle_taskid.json")
        if not os.path.exists(p):
            continue
        cl = json.load(open(p))["cl"]["test"]
        main_ = {"avg_accuracy": r["avg_accuracy"], "forg_accuracy": r["forg_accuracy"],
                 "avg_f1_macro": r["avg_f1_macro"], "forg_f1_macro": r["forg_f1_macro"]}
        rows.append({"model": r["model"], "case": r["case"], "order": r["order"], "seed": r["seed"],
                     "oracle_avg_accuracy": cl["accuracy"]["average"],
                     "oracle_forg_accuracy": cl["accuracy"]["forgetting"],
                     "oracle_avg_f1_macro": cl["f1_macro"]["average"],
                     "oracle_forg_f1_macro": cl["f1_macro"]["forgetting"],
                     **{f"agnostic_{k}": v for k, v in main_.items()}})
    if not rows:
        return None, None
    runs = pd.DataFrame(rows)
    cols = [c for c in runs.columns if c.startswith(("oracle_", "agnostic_"))]
    g = runs.groupby(["model", "case"])[cols]
    mu, se = g.mean(), g.sem(ddof=1)
    summ = pd.DataFrame({c: [f"{a:.2f} ± {b:.2f}" for a, b in zip(mu[c], se[c])] for c in cols}, index=mu.index)
    summ.insert(0, "n runs", g.size())
    summ = summ.reset_index()
    return runs, summ


def write_excel(df, dom, summary_txt, summary_num, cross, path):
    try:
        import openpyxl  # noqa: F401
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        print("[WARN] openpyxl not installed -> Excel not written (pip install openpyxl)")
        return
    runs = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    sheets = [("Summary", summary_txt), ("Summary_numeric", summary_num)]
    for lab in sorted(runs.model.unique()):
        sheets.append((lab[:31], runs[runs.model == lab].sort_values(["case", "order", "seed"])
                       .dropna(axis=1, how="all")))
    sheets += [("Per_domain", dom.sort_values(["model", "case", "order", "seed", "position_in_order"])),
               ("Cross_domain", cross)]
    o_runs, o_summ = build_oracle(df)
    if o_runs is not None:
        sheets += [("PackNet_oracle", o_summ), ("PackNet_oracle_runs", o_runs)]
    # results of sig_test.py, if present
    for name, f in [("Stats_Paired", "paired_wilcoxon_ttest.csv"), ("Stats_Friedman", "friedman_nemenyi.csv"),
                    ("Stats_McNemar_summary", "mcnemar_summary.csv"), ("Stats_McNemar", "mcnemar.csv")]:
        fp = os.path.join(C.RESULTS_ROOT, "stats", f)
        if os.path.exists(fp):
            sheets.append((name, pd.read_csv(fp)))
    info = pd.DataFrame({"Item": [
        "Generated", "Seeds", "Split", "Orders", "Training", "Average", "Forgetting", "BWT",
        "Mean +/- SEM", "Cross_domain"], "Value": [
        datetime.datetime.now().isoformat(timespec="seconds"), ",".join(map(str, C.SEEDS)),
        "60/20/20 stratified per class, re-drawn per seed, identical for all methods; HAM10000 by lesion_id",
        "cyclic: 3 domains -> A-B-C, B-C-A, C-A-B; 2 domains (skin) -> A-B, B-A",
        "standard recipe (CNN/ResNet baselines): Adam lr 1e-4, batch 16, max 300 epochs, early stopping patience 25 on val macro-F1, plain CE, no augmentation; Vision Mamba models: RECIPE=max (see config in summary.json)",
        "mean over domains of the final model's test metric",
        "mean_i [ max_{k in [i, T-1]} R[k,i] - R[T,i] ], positive = forgot",
        "mean_i [ R[T,i] - R[i,i] ] (Lopez-Paz & Ranzato 2017), negative = forgot",
        "over all orders x seeds of a case (SEM = SD / sqrt(n), SD with ddof=1)",
        "model after task 1 only (trained on one domain) tested on every domain; mean over seeds"]})
    sheets.append(("Info", info))

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, frame in sheets:
            frame.to_excel(xw, sheet_name=name, index=False)
        hdr_fill = PatternFill("solid", fgColor="DDEBF7")
        for name, frame in sheets:
            ws = xw.sheets[name]
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = hdr_fill
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for j, col in enumerate(frame.columns, start=1):
                width = max([len(str(col))] + [len(f"{v:.2f}") if isinstance(v, float) else len(str(v))
                                               for v in frame[col].head(200)])
                ws.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 8), 60)
                if pd.api.types.is_float_dtype(frame[col]):
                    for row in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        for cell in row:
                            cell.number_format = "0.00"
    print(f"Wrote {path}")


def main():
    args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    df, dom = load_runs(include_grid=args.get("INCLUDE_GRID", "0") == "1")
    if df.empty:
        raise SystemExit("No finished runs found.")
    if "METHOD" in args:
        df = df[df.method == args["METHOD"]]
    if "BACKBONE" in args:
        df = df[df.backbone == args["BACKBONE"]]
    dom = dom[dom.model.isin(df.model.unique())]

    print_report(df)
    summary_txt, summary_num = build_summary(df)
    cross = build_cross_domain(df)

    print("\n=========== Source-only cross-domain: model after task 1, test Macro-F1 %, mean over seeds ===========")
    for (lab, case), g in cross.groupby(["Model", "Case"]):
        doms = C.CASES[case]
        print(f"\n {lab} / {case}   rows = trained on, cols = tested on")
        print("   " + f"{'':<10}" + "".join(f"{d:>10}" for d in doms))
        for _, r in g.iterrows():
            print("   " + f"{r['Trained on (task 1)']:<10}" + "".join(f"{r['Macro-F1 on ' + d]:>10.2f}" for d in doms))

    out_csv = os.path.join(C.RESULTS_ROOT, "all_runs.csv")
    df.drop(columns=[c for c in df.columns if c.startswith("_")]).to_csv(out_csv, index=False)
    print(f"\nWrote {out_csv} ({len(df)} runs)")
    write_excel(df, dom, summary_txt, summary_num, cross, os.path.join(C.RESULTS_ROOT, "results_summary.xlsx"))


if __name__ == "__main__":
    main()
