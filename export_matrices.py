"""
export_matrices.py -- export the full test matrix R[t][j] of every finished run to one CSV
(needed for the task-by-task results of a method in Bab 4.4).

  python export_matrices.py                                   # DyWM and ViM-FT on vim_base (default)
  python export_matrices.py METHODS=dywm,finetune,mambacl     # other method tags (folder names in results/)
  python export_matrices.py RESULTS=results OUT=matrices_R.csv BACKBONE=vim_base

Output: one row per (method, case, order, seed, after_task t, domain j) with
accuracy, precision_macro, recall_macro, f1_macro, f1_weighted on the test split.
"""
import csv
import glob
import json
import os
import sys

# KEY=VALUE command-line options
args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
RESULTS = args.get("RESULTS", "results")
OUT = args.get("OUT", "matrices_R.csv")
BACKBONE = args.get("BACKBONE", "vim_base")
METHODS = args.get("METHODS", "dywm,finetune").split(",")
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]

rows = []
for m in METHODS:
    files = sorted(glob.glob(os.path.join(RESULTS, m, BACKBONE, "*", "o*", "s*", "summary.json")))
    print(f"{m}: {len(files)} runs")
    for f in files:
        S = json.load(open(f))
        R = S["matrix"]["test"]
        doms = S["domains"]
        T = len(doms)
        # one row per (checkpoint after task t, domain j); seen = 1 if domain j was already trained
        for t in range(T):
            for j in range(T):
                r = {"method": m, "case": S["case"], "order": S["order"], "seed": S["seed"],
                     "after_task": t + 1, "domain_pos": j + 1, "domain": doms[j], "seen": int(j <= t)}
                for k in METRICS:
                    v = R[k][t][j]
                    r[k] = "" if v is None else round(float(v), 4)
                rows.append(r)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {OUT}")
