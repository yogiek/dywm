"""
select_lambda.py -- pick the EWC lambda per (case, backbone) from the grid runs and LOCK it in
configs/ewc_lambda.json. Grid protocol (decided once, reported in the thesis):
  * order 1, seed 0 only
  * criterion = mean VALIDATION macro-F1 over all domains after the last task
    (test sets are never looked at); ties -> smaller lambda
  * if the winner is at the edge of the grid, a warning is printed (extend the grid)

  python select_lambda.py
Used for EWC (CNN, ResNet50) and ViM-EWC (run_vim.sh); the same file serves every backbone.
"""
import os
import re
import json
import glob
import common as C


def main():
    rows = []
    for p in glob.glob(os.path.join(C.RESULTS_ROOT, "ewc_grid_lam*", "*", "*", "o1", "s0", "summary.json")):
        s = json.load(open(p))
        # lambda from the folder name ewc_grid_lam<lambda>
        lam = float(re.search(r"ewc_grid_lam([0-9.e+-]+)", p).group(1))
        rows.append((s["case"], s["backbone"], lam, s["cl"]["val"]["f1_macro"]["average"],
                     s["cl"]["val"]["accuracy"]["average"]))
    if not rows:
        raise SystemExit("No grid results found (results/ewc_grid_lam*/...).")
    os.makedirs(C.CONFIG_DIR, exist_ok=True)
    path = os.path.join(C.CONFIG_DIR, "ewc_lambda.json")
    table = json.load(open(path)) if os.path.exists(path) else {}
    for case in sorted({r[0] for r in rows}):
        for bb in sorted({r[1] for r in rows if r[0] == case}):
            cand = sorted([r for r in rows if r[0] == case and r[1] == bb], key=lambda r: r[2])
            print(f"\n{case} / {bb}")
            for r in cand:
                print(f"   lambda {r[2]:>8g}   val macro-F1 {r[3]:6.2f}   val acc {r[4]:6.2f}")
            # highest validation macro-F1; ties -> smaller lambda
            best = max(cand, key=lambda r: (round(r[3], 6), -r[2]))
            lams = [r[2] for r in cand]
            edge = best[2] in (min(lams), max(lams)) and len(lams) > 1
            print(f"   -> selected lambda = {best[2]:g}" + ("   [WARN] at grid edge: extend the grid" if edge else ""))
            table.setdefault(case, {})[bb] = {"lambda": best[2], "val_f1_macro": best[3],
                                              "grid": lams, "criterion": "mean val macro-F1, order1 seed0"}
    with open(path, "w") as fh:
        json.dump(table, fh, indent=2)
    print(f"\nLocked lambdas written to {path}")


if __name__ == "__main__":
    main()
