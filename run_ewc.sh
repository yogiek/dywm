#!/bin/bash
# run_ewc.sh -- EWC baseline: CNN5Block and ResNet50 on blood / breast / skin.
#   Stage 0  split manifests (once, shared by ALL methods)
#   Stage 1  lambda grid  (order 1, seed 0, criterion = val macro-F1)
#   Stage 2  lock lambda  -> configs/ewc_lambda.json
#   Stage 3  main runs    cases x orders (blood/breast 3, skin 2) x seeds (DIL_SEEDS) x 2 backbones
#   Stage 4  aggregate    -> results/all_runs.csv, results/results_summary.xlsx, Mean +/- SEM
# Finished runs are skipped automatically (summary.json exists), so the script can be restarted.
#
#   bash run_ewc.sh            # everything
#   STAGE=3 bash run_ewc.sh    # only from stage 3 on
#   seeds: 0,1,2 (fixed for ALL methods; override only with DIL_SEEDS=...)
#   BACKBONES=cnn bash run_ewc.sh       # only one backbone
#   EXTRA="FISHER_MAX=2000" bash run_ewc.sh   # extra KEY=VALUE passed to every train_ewc.py call
set -o pipefail
mkdir -p logs
STAGE=${STAGE:-0}
BACKBONES=${BACKBONES:-"cnn resnet50"}
CASES=${CASES:-"blood breast skin"}
LAMBDA_GRID=${LAMBDA_GRID:-"1 10 100 1000 10000"}
export DIL_SEEDS=${DIL_SEEDS:-"0,1,2"}
SEED_LIST=${DIL_SEEDS//,/ }
LOG=logs/ewc_$(date +%Y%m%d_%H%M).txt
echo "===== START $(date) =====" | tee -a $LOG

if [ $STAGE -le 0 ]; then
  python make_splits.py 2>&1 | tee -a $LOG || exit 1
fi

if [ $STAGE -le 1 ]; then
  for BB in $BACKBONES; do for CASE in $CASES; do for LAM in $LAMBDA_GRID; do
    echo -e "\n[GRID] $BB $CASE lambda=$LAM" | tee -a $LOG
    python train_ewc.py BACKBONE=$BB CASE=$CASE ORDER=1 SEED=0 GRID=1 EWC_LAMBDA=$LAM $EXTRA 2>&1 | tee -a $LOG || exit 1
  done; done; done
fi

if [ $STAGE -le 2 ]; then
  python select_lambda.py 2>&1 | tee -a $LOG || exit 1
fi

if [ $STAGE -le 3 ]; then
  for BB in $BACKBONES; do for CASE in $CASES; do
    # orders of the case from common.py (3 for blood/breast, 2 for skin)
    ORDERS=$(python -c "import common; print(' '.join(map(str, common.get_orders('$CASE'))))") || exit 1
    for ORDER in $ORDERS; do for SEED in $SEED_LIST; do
    echo -e "\n[RUN] $BB $CASE order=$ORDER seed=$SEED" | tee -a $LOG
    python train_ewc.py BACKBONE=$BB CASE=$CASE ORDER=$ORDER SEED=$SEED $EXTRA 2>&1 | tee -a $LOG || exit 1
  done; done; done; done
fi

python result.py METHOD=ewc 2>&1 | tee -a $LOG
echo -e "\n===== DONE $(date) =====" | tee -a $LOG
