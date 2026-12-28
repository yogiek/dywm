#!/usr/bin/env bash
# run_optuna_dywm.sh -- Optuna DyWM (20 trials per case, order 1 seed 0, validation only), one case after another.
# Interrupted? Run the same command again: the sqlite study in configs/ resumes.
#   tmux new -s optuna
#   bash run_optuna_dywm.sh                    # breast -> skin -> blood
#   CASES="skin blood" bash run_optuna_dywm.sh
set -u
CASES=${CASES:-"breast skin blood"}
N_TRIALS=${N_TRIALS:-20}
mkdir -p logs
for c in $CASES; do
  echo "=== $(date '+%F %T')  Optuna DyWM: $c ==="
  python optuna_dywm.py CASE=$c N_TRIALS=$N_TRIALS 2>&1 | tee -a logs/optuna_dywm_$c.txt
done
echo "=== $(date '+%F %T')  done. Locked values: configs/recipe.json, configs/dywm.json ==="
