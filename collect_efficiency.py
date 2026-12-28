#!/usr/bin/env python3
"""
collect_efficiency.py  --  efficiency figures that every finished run already recorded (no GPU needed).

Every summary.json written by common.py holds an "efficiency" block:
  params, gflops (thop MACs, i.e. GMACs), train_time_sec, peak_gpu_mem_mb, inference_ms_per_image
and "env": {"gpu": ...}. This script gathers them for all methods and blocks.

  * params and GMACs do not depend on the GPU  -> can be reported directly.
  * peak memory depends on the batch size and the method, hardly on the GPU type.
  * training time and inference time DO depend on the GPU: they are reported together with the GPU
    each run used; compare methods on them only within the same GPU (or use benchmark_efficiency.py).

Usage (from the folder that holds the results folders, e.g. the root above baseline/ and disertasi/):
  python collect_efficiency.py ROOTS=baseline/results,disertasi/results OUT=disertasi/results/efficiency
Options: SKIP=effbench,_bench   (tags containing any of these comma-separated words are ignored;
         _bench = temporary runs of benchmark_efficiency.py)
Output : <OUT>/efficiency_recorded_runs.csv   one row per run
         <OUT>/efficiency_recorded_summary.csv one row per method x backbone (and per case)
"""
import csv
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict


def args():
    a = {"ROOTS": "baseline/results,disertasi/results", "OUT": "disertasi/results/efficiency", "SKIP": "effbench,_bench"}
    for tok in sys.argv[1:]:
        k, _, v = tok.partition("=")
        a[k.upper()] = v
    return a


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    a = args()
    skip = [s for s in a["SKIP"].split(",") if s]
    rows = []
    for root in [r for r in a["ROOTS"].split(",") if r]:
        for f in glob.glob(os.path.join(root, "*", "*", "*", "o*", "s*", "summary.json")):
            parts = f.split(os.sep)
            # path: <root>/<method_tag>/<backbone>/<case>/o<order>/s<seed>/summary.json
            tag, bb, case, order, seed = parts[-6:-1]
            if any(s in tag for s in skip):
                continue
            try:
                S = json.load(open(f))
            except Exception as e:                         # unreadable / unfinished run
                print(f" skip {f}: {e}")
                continue
            e = S.get("efficiency") or {}
            if not e:
                print(f" skip {f}: no efficiency block")
                continue
            env = S.get("env") or {}
            rows.append({"method": tag, "backbone": bb, "case": case, "order": order[1:], "seed": seed[1:],
                         "params_M": (e.get("params") or 0) / 1e6 or None,
                         "gmacs": e.get("gflops"),
                         "train_time_h": (e.get("train_time_sec") or 0) / 3600 or None,
                         "peak_gpu_mem_gb": (e.get("peak_gpu_mem_mb") or 0) / 1024 or None,
                         "infer_ms_per_image": e.get("inference_ms_per_image"),
                         "gpu": env.get("gpu") or "?", "file": f})
    if not rows:
        raise SystemExit("no summary.json with an efficiency block found under " + a["ROOTS"])
    os.makedirs(a["OUT"], exist_ok=True)
    p1 = os.path.join(a["OUT"], "efficiency_recorded_runs.csv")
    with open(p1, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["method"], r["backbone"], r["case"], r["order"], r["seed"])))

    groups = defaultdict(list)
    for r in rows:
        # summary per method over all cases and per case; the GPUs used are listed with each row
        groups[(r["method"], r["backbone"], "all")].append(r)
        groups[(r["method"], r["backbone"], r["case"])].append(r)
    out = []
    for (m, bb, case), rs in sorted(groups.items()):
        d = {"method": m, "backbone": bb, "case": case, "n_runs": len(rs)}
        for k in ("params_M", "gmacs", "train_time_h", "peak_gpu_mem_gb", "infer_ms_per_image"):
            mu, sd = mean_sd([r[k] for r in rs])
            d[k] = None if mu is None else round(mu, 4)
            d[k + "_sd"] = None if sd is None else round(sd, 4)
        gpus = defaultdict(int)
        for r in rs:
            gpus[r["gpu"]] += 1
        d["gpus"] = "; ".join(f"{g} ({n})" for g, n in sorted(gpus.items()))
        out.append(d)
    p2 = os.path.join(a["OUT"], "efficiency_recorded_summary.csv")
    with open(p2, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"\n{'method':28s} {'bb':9s} {'n':>3s} {'params M':>9s} {'GMACs':>7s} {'train h':>8s} "
          f"{'mem GB':>7s} {'ms/img':>7s}  GPU")
    for d in out:
        if d["case"] != "all":
            continue
        f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
        print(f"{d['method']:28s} {d['backbone']:9s} {d['n_runs']:3d} {f(d['params_M']):>9s} {f(d['gmacs']):>7s} "
              f"{f(d['train_time_h']):>8s} {f(d['peak_gpu_mem_gb']):>7s} {f(d['infer_ms_per_image'], 3):>7s}  {d['gpus']}")
    print(f"\n written {p1}\n written {p2}")


if __name__ == "__main__":
    main()
