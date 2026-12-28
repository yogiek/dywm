"""
optuna_dywm.py -- one Optuna search per case for DyWM (recipe RECIPE=max), run ONCE and then locked.

  * data      : order 1, seed 0 only (validation splits only; test sets are never used for selection)
  * objective : mean VALIDATION macro-F1 over all domains after the last task (same criterion as the
                lambda grid of the baselines)
  * space     : LR [1e-5, 2e-4] log, WD [1e-5, 5e-2] log, CLIP [0.2, 2.0], LS {0, 0.1},
                CW_MODE {sqrt, la}                                   (recipe, shared by all ViM models)
                lambda [1e-3, 1e3] log   (Fisher is normalised per group to mean 1, see train_dywm.py)
                gamma  {-1, -0.5, 0, 0.5, 1}   (offline tau analysis: sign not known a priori)
  * budget    : N_TRIALS (default 20) per case, TPE sampler (seed 0), median pruning after task 1 and 2
                (needs 5 finished trials before it prunes anything)
  * result    : configs/recipe.json[case][backbone] = {LR, WD, CLIP, LS, CW_MODE}   (also used by ViM-FT,
                ViM-EWC and all DyWM ablations)
                configs/dywm.json[case][backbone]   = {lambda, gamma}   (ablations reuse lambda, gamma = 0)
                -> used for ALL orders, seeds and tasks (never re-tuned per task or order).
The study is stored in configs/optuna_dywm_<case>_<backbone>.db, so an interrupted search resumes.
Trial runs are written to results/dywm_optuna_t<k>/... (excluded from result.py). To restart a search
from zero, delete BOTH the .db file and results/dywm_optuna_t*/<backbone>/<case>.

  python optuna_dywm.py CASE=breast
  python optuna_dywm.py CASE=skin N_TRIALS=20
  python optuna_dywm.py CASE=blood SHOW=1        # only print the trials + write the best values
"""
import os
import json
import optuna

import common as C
from train_dywm import DyWM

# Discrete gamma values; 0 = no memory-length weighting (DyWM w/o tau).
GAMMAS = [-1.0, -0.5, 0.0, 0.5, 1.0]
SPACE = {"LR": (1e-5, 2e-4), "WD": (1e-5, 5e-2), "lambda": (1e-3, 1e3)}


# DyWM that reports the mean validation macro-F1 over the seen domains after every task,
# so Optuna's median pruner can stop clearly bad trials early.
class PrunableDyWM(DyWM):
    def __init__(self, trial, *a, **k):
        super().__init__(*a, **k)
        self.trial = trial

    def setup(self, domains, loaders, classes, res_dir):
        super().setup(domains, loaders, classes, res_dir)
        self.domains_, self.loaders_ = domains, loaders

    def end_task(self, model, t, domain, loaders, is_last):
        super().end_task(model, t, domain, loaders, is_last)
        if is_last:
            return
        f1s = [C._val_pass(self, model, self.loaders_[d]["val"], self.nc)[2] for d in self.domains_[:t + 1]]
        value = sum(f1s) / len(f1s)
        self.trial.report(value, step=t)
        print(f"  [Optuna] trial {self.trial.number}: mean val macro-F1 over seen domains after task {t + 1} "
              f"= {value:.2f}", flush=True)
        if self.trial.should_prune():
            print(f"  [Optuna] trial {self.trial.number} PRUNED after task {t + 1}", flush=True)
            raise optuna.TrialPruned()


def make_objective(base):
    def objective(trial):
        cfg = dict(base)
        cfg.update({"LR": trial.suggest_float("LR", *SPACE["LR"], log=True),
                    "WD": trial.suggest_float("WD", *SPACE["WD"], log=True),
                    "CLIP": trial.suggest_float("CLIP", 0.2, 2.0),
                    "LS": trial.suggest_categorical("LS", [0.0, 0.1]),
                    "CW_MODE": trial.suggest_categorical("CW_MODE", ["sqrt", "la"])})
        lam = trial.suggest_float("lambda", *SPACE["lambda"], log=True)
        gamma = trial.suggest_categorical("gamma", GAMMAS)
        # mark the recipe keys as 'given on the command line', so apply_recipe() does not overwrite them
        cfg["_CLI_KEYS"] = list(set(cfg.get("_CLI_KEYS", [])) | {"LR", "WD", "CLIP", "LS", "CW_MODE"})
        # tuning block only: order 1, seed 0; nothing is saved to saved_models/
        cfg.update({"TAG": f"optuna_t{trial.number}", "SAVE_CKPT": False, "SAVE_TASK_CKPT": False,
                    "EVAL": True, "ORDER": 1, "SEED": 0})
        method = PrunableDyWM(trial, lam, gamma, "full", cfg["CLIP_C"], cfg["FISHER_MODE"],
                              cfg["CLASS_BALANCED"], cfg["FISHER_MAX"], cfg["TAU_MAX"], name="dywm")
        s = C.run_sequence(method, cfg)
        # objective: VALIDATION macro-F1 averaged over all domains after the last task
        return s["cl"]["val"]["f1_macro"]["average"]
    return objective


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


# Lock the best trial: recipe -> configs/recipe.json, lambda/gamma -> configs/dywm.json.
def write_best(study, case, bb):
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"\n{'trial':>5} {'state':>9} {'val F1':>7} {'LR':>9} {'WD':>9} {'CLIP':>5} {'LS':>4} {'CW':>5} "
          f"{'lambda':>9} {'gamma':>6}")
    for t in study.trials:
        p = t.params
        v = f"{t.value:7.2f}" if t.value is not None else "      -"
        print(f"{t.number:>5} {t.state.name:>9} {v} {p.get('LR', 0):9.2e} {p.get('WD', 0):9.2e} "
              f"{p.get('CLIP', 0):5.2f} {p.get('LS', 0):4.1f} {str(p.get('CW_MODE', '-')):>5} "
              f"{p.get('lambda', 0):9.2e} {p.get('gamma', 0):6.2f}")
    if not done:
        print("No finished trial yet.")
        return
    b = study.best_trial
    crit = "Optuna TPE (DyWM), mean val macro-F1 after last task, order1 seed0"
    os.makedirs(C.CONFIG_DIR, exist_ok=True)
    rp = os.path.join(C.CONFIG_DIR, C.RECIPE_FILE)
    rec = _load(rp)
    rec.setdefault(case, {})[bb] = {"LR": b.params["LR"], "WD": b.params["WD"], "CLIP": b.params["CLIP"],
                                    "LS": b.params["LS"], "CW_MODE": b.params["CW_MODE"],
                                    "val_f1_macro": b.value, "trial": b.number,
                                    "n_complete": len(done), "n_trials": len(study.trials), "criterion": crit}
    json.dump(rec, open(rp, "w"), indent=2)
    dp = os.path.join(C.CONFIG_DIR, "dywm.json")
    dy = _load(dp)
    dy.setdefault(case, {})[bb] = {"lambda": b.params["lambda"], "gamma": b.params["gamma"],
                                   "val_f1_macro": b.value, "trial": b.number, "criterion": crit}
    # best finished trial per gamma: first look at whether tau helps (gamma = 0 is "DyWM w/o tau")
    per_g = {}
    for t in done:
        g = t.params["gamma"]
        if g not in per_g or t.value > per_g[g][0]:
            per_g[g] = (t.value, t.number)
    dy[case][bb]["best_val_f1_per_gamma"] = {str(g): v for g, (v, _) in sorted(per_g.items())}
    json.dump(dy, open(dp, "w"), indent=2)
    print(f"\nBest trial {b.number}: val macro-F1 {b.value:.2f}  {b.params}")
    print("Best val macro-F1 per gamma (finished trials): " +
          ", ".join(f"{g:+g}: {v:.2f} (t{n})" for g, (v, n) in sorted(per_g.items())))
    print(f"Locked -> {rp}  and  {dp}")
    edges = [k for k, (lo, hi) in SPACE.items() if b.params[k] < lo * 1.15 or b.params[k] > hi / 1.15]
    if edges:
        print(f"[WARN] best value near the edge of the search space for {edges}")
    if b.params["gamma"] == 0:
        print("[NOTE] best gamma = 0: in this case tau weighting did not improve validation F1")


def main():
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"BACKBONE": "vim_base", "RECIPE": "max", "CLIP_C": 10.0, "FISHER_MODE": "true",
                     "CLASS_BALANCED": True, "FISHER_MAX": 0, "TAU_MAX": 2000,
                     "N_TRIALS": 20, "SHOW": False})
    cfg = C.parse_cli(defaults)
    n_trials, show = cfg.pop("N_TRIALS"), cfg.pop("SHOW")
    case, bb = cfg["CASE"], cfg["BACKBONE"]
    os.makedirs(C.CONFIG_DIR, exist_ok=True)
    # persistent study (sqlite): an interrupted search resumes where it stopped
    storage = f"sqlite:///{os.path.join(C.CONFIG_DIR, f'optuna_dywm_{case}_{bb}.db')}"
    study = optuna.create_study(study_name=f"dywm_{case}_{bb}", storage=storage, load_if_exists=True,
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    stale = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
    if stale and not show:
        # a trial still marked RUNNING at start-up was interrupted (server down, Ctrl-C): mark it FAIL so it is
        # not counted, and its partial run folder (no summary.json) is simply left behind.
        # Never start two optuna_dywm.py processes for the same case at the same time.
        for t in stale:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
        print(f"Marked interrupted trial(s) {[t.number for t in stale]} as FAIL")
    if study.trials:
        # resumed study: re-seed the sampler, otherwise TPE replays the same random start-up proposals
        # (seed 0) and repeats trials that were already run
        study.sampler = optuna.samplers.TPESampler(seed=len(study.trials))
    finished = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE,
                                                       optuna.trial.TrialState.PRUNED)]
    left = max(n_trials - len(finished), 0)
    if not show and left > 0:
        print(f"Optuna DyWM {case}/{bb}: {len(finished)} finished, running {left} more trial(s)")
        study.optimize(make_objective(cfg), n_trials=left, catch=())
    write_best(study, case, bb)


if __name__ == "__main__":
    main()
