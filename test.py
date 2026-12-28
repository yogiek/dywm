"""
test.py -- test only: evaluate a finished training run from its saved task checkpoints
(saved_models/<method>/<backbone>/<case>/o<order>/s<seed>/task{t}.pth) and write
results/.../summary.json (+ preds/, figs/, log_test.txt). Works for every method
trained with SAVE_TASK_CKPT=1 (default in train_dywm.py and train_finetune.py).
Only for methods whose evaluation is a plain forward pass (no method state needed at test time).

  python test.py METHOD=dywm CASE=breast ORDER=1 SEED=0
  python test.py METHOD=dywm CASE=breast ORDER=1 SEED=0 OVERWRITE=1
  python test.py METHOD=dywm ALL=1          # every case x order x seed found
METHOD is the result folder name (method name + optional _TAG, e.g. dywm_notau, finetune).
"""
import os
import common as C


# Placeholder method: only the name is needed to find the folders; evaluation = model(x).
class Loaded(C.CLMethod):
    def __init__(self, name):
        self.name = name


def main():
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"METHOD": "dywm", "BACKBONE": "vim_base", "OVERWRITE": False, "ALL": False})
    cfg = C.parse_cli(defaults)
    method = Loaded(cfg.pop("METHOD"))
    overwrite, all_runs = cfg.pop("OVERWRITE"), cfg.pop("ALL")
    jobs = []
    if all_runs:
        for case in C.CASES:
            for order in C.get_orders(case):
                for seed in C.SEEDS:
                    c = dict(cfg, CASE=case, ORDER=order, SEED=seed)
                    _, ck = C.run_dirs(method.name, c)
                    if os.path.isdir(ck):
                        jobs.append(c)
        print(f"Found {len(jobs)} trained runs for {method.name}/{cfg['BACKBONE']}")
    else:
        jobs = [cfg]
    for c in jobs:
        C.evaluate_sequence(method, c, overwrite=overwrite)


if __name__ == "__main__":
    main()
