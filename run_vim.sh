#!/bin/bash
# run_vim.sh -- run the Vision Mamba models (DyWM, its ablations, ViM-FT, ViM-EWC) on a chosen GPU.
# Needs configs/recipe.json and configs/dywm.json from optuna_dywm.py.
#
#   model      what                                             script / args                   sequences
#   dywm       DyWM (proposed)                                  train_dywm.py                   24
#   notau      DyWM w/o tau (gamma = 0)                         train_dywm.py GAMMA=0           24
#   ssm        ViM-SSM-EWC (conv1d, x_proj, dt_proj, A_log)     train_dywm.py SCOPE=ssm         24
#   proj       ViM-Proj-EWC (in_proj, out_proj)                 train_dywm.py SCOPE=proj        24
#   nocb       DyWM with standard Fisher (not class-balanced)  train_dywm.py CLASS_BALANCED=0    24
#   notau_nocb DyWM w/o tau, standard Fisher                train_dywm.py GAMMA=0 CLASS_BALANCED=0
#              (RQ4: run the nocb variant that matches the final proposed method, not both)
#   finetune   ViM-FT, no CL (lower bound)                      train_finetune.py               24
#   ewc        ViM-EWC, original EWC on all parameters          train_ewc.py (own lambda grid)  15 grid + 24
#
# Every sequence (model, case, order, seed) is CLAIMED with a lock folder in locks/ before it starts, so the
# SAME command can run on GPU 0 and GPU 1 at the same time: the two processes share the work and never
# train the same sequence twice. Finished sequences (summary.json) are skipped; a lock left by a crashed
# process is removed automatically. After a server crash simply start the same command(s) again.
#
#   tmux new -s g0     GPU=0 MODELS=dywm bash run_vim.sh          # both GPUs share the 24 DyWM blocks
#   tmux new -s g1     GPU=1 MODELS=dywm bash run_vim.sh
#   GPU=1 MODELS=dywm CASES=breast bash run_vim.sh               # only breast (9 blocks)
#   GPU=0 MODELS="notau ssm" CASES="skin" ORDERS=1 bash run_vim.sh
#   EXTRA="EPOCHS=1" ...                                          # quick test only
set -o pipefail
GPU=${GPU:?set GPU=0 or GPU=1}
export CUDA_VISIBLE_DEVICES=$GPU
BB=${BB:-vim_base}
CASES=${CASES:-"breast skin blood"}
MODELS=${MODELS:?set MODELS, e.g. MODELS=dywm  (dywm notau finetune ssm proj ewc)}
ORDERS=${ORDERS:-}                                   # empty = all orders of the case
EWC_GRID=${EWC_GRID:-"100 1000 10000 100000 1000000"}
export DIL_SEEDS=${DIL_SEEDS:-"0,1,2"}
SEED_LIST=${DIL_SEEDS//,/ }
# All ViM models: same backbone, tuned "max" recipe, task checkpoints kept (needed for RQ1 / analyses).
COMMON_ARGS="BACKBONE=$BB RECIPE=max SAVE_TASK_CKPT=1 ${EXTRA:-}"
mkdir -p logs locks
LOG=logs/vim_gpu${GPU}_$(date +%Y%m%d_%H%M).txt
echo "===== START $(date) | GPU $GPU | $BB | models: $MODELS | cases: $CASES =====" | tee -a $LOG
nvidia-smi -L 2>/dev/null | tee -a $LOG

# The locked Optuna values must exist; print them so the log records what was used.
for f in configs/recipe.json configs/dywm.json; do
  [ -f $f ] || { echo "$f missing: run run_optuna_dywm.sh first" | tee -a $LOG; exit 1; }
done
for CASE in $CASES; do
  python - "$CASE" "$BB" <<'EOF' 2>&1 | tee -a $LOG || exit 1
import json, sys
case, bb = sys.argv[1], sys.argv[2]
r = json.load(open("configs/recipe.json"))[case][bb]
d = json.load(open("configs/dywm.json"))[case][bb]
print(f"[LOCKED] {case}: LR {r['LR']:.2e} WD {r['WD']:.2e} CLIP {r['CLIP']:.2f} LS {r['LS']} CW {r['CW_MODE']} | "
      f"lambda {d['lambda']:.3g} gamma {d['gamma']:g}  (val F1 {d['val_f1_macro']:.2f})")
if "DyWM" not in r.get("criterion", "DyWM"):
    sys.exit(f"[STOP] recipe.json[{case}] was not written by optuna_dywm.py")
EOF
done

# ---------- claiming one sequence (atomic mkdir) ----------
CUR=""
trap '[ -n "$CUR" ] && rm -rf "$CUR"' EXIT
trap 'exit 130' INT TERM
claim () {                                   # $1 = lock name; 0 = claimed by us, 1 = busy elsewhere
  local d=locks/$1 p
  if mkdir "$d" 2>/dev/null; then echo $$ > "$d/pid"; CUR=$d; return 0; fi
  p=$(cat "$d/pid" 2>/dev/null)
  if [ -z "$p" ]; then                       # just created by the other process, or crashed while creating
    [ -n "$(find "$d" -maxdepth 0 -mmin +2 2>/dev/null)" ] || return 1
  elif kill -0 "$p" 2>/dev/null && grep -q run_vim "/proc/$p/cmdline" 2>/dev/null; then
    return 1                                 # owner still alive
  fi
  echo "[LOCK] removing stale lock $d (pid ${p:-?})" | tee -a $LOG
  rm -rf "$d"
  if mkdir "$d" 2>/dev/null; then echo $$ > "$d/pid"; CUR=$d; return 0; fi
  return 1
}
release () { [ -n "$CUR" ] && rm -rf "$CUR"; CUR=""; }

run_one () {                                 # $1 lock name, $2 label, rest = python command
  local name=$1 label=$2; shift 2
  claim "$name" || { echo "[BUSY] $label (running on the other GPU)" | tee -a $LOG; return 0; }
  echo -e "\n[RUN gpu$GPU] $label   $(date '+%F %T')" | tee -a $LOG
  "$@" 2>&1 | tee -a $LOG
  local rc=$?
  release
  [ $rc -eq 0 ] || { echo "[FAIL] $label (exit $rc)" | tee -a $LOG; exit $rc; }
}

orders_of () {
  if [ -n "$ORDERS" ]; then echo $ORDERS; return; fi
  python -c "import common; print(' '.join(map(str, common.get_orders('$1'))))"
}

# model name -> script and extra arguments
for M in $MODELS; do
  case $M in
    dywm)     SCRIPT=train_dywm.py;     ARG="" ;;
    notau)    SCRIPT=train_dywm.py;     ARG="GAMMA=0" ;;
    ssm)      SCRIPT=train_dywm.py;     ARG="SCOPE=ssm" ;;
    proj)     SCRIPT=train_dywm.py;     ARG="SCOPE=proj" ;;
    nocb)     SCRIPT=train_dywm.py;     ARG="CLASS_BALANCED=0" ;;
    notau_nocb) SCRIPT=train_dywm.py;   ARG="GAMMA=0 CLASS_BALANCED=0" ;;
    finetune) SCRIPT=train_finetune.py; ARG="" ;;
    ewc)      SCRIPT=train_ewc.py;      ARG="" ;;
    *) echo "unknown model $M (dywm notau nocb notau_nocb finetune ssm proj ewc)"; exit 1 ;;
  esac
  # ViM-EWC first needs its own lambda grid (order 1, seed 0, validation); select_lambda.py locks it.
  if [ "$M" == "ewc" ]; then                 # lambda grid (order 1, seed 0, validation) shared by both GPUs
    NG=$(echo $EWC_GRID | wc -w)
    for CASE in $CASES; do for L in $EWC_GRID; do
      run_one "ewcgrid_${CASE}_${L}" "ViM-EWC grid $CASE lambda=$L" \
        python $SCRIPT $COMMON_ARGS CASE=$CASE ORDER=1 SEED=0 EWC_LAMBDA=$L GRID=1 SAVE_TASK_CKPT=0
    done
      while [ $(ls results/ewc_grid_lam*/$BB/$CASE/o1/s0/summary.json 2>/dev/null | wc -l) -lt $NG ]; do
        echo "[WAIT] ViM-EWC grid $CASE: waiting for the other GPU to finish its grid runs" | tee -a $LOG
        sleep 300
      done
    done
    python select_lambda.py METHOD=ewc 2>&1 | tee -a $LOG || exit 1
  fi
  for CASE in $CASES; do for ORDER in $(orders_of $CASE); do for SEED in $SEED_LIST; do
    run_one "${M}_${CASE}_o${ORDER}_s${SEED}" "$M $BB $CASE order=$ORDER seed=$SEED" \
      python $SCRIPT $COMMON_ARGS $ARG CASE=$CASE ORDER=$ORDER SEED=$SEED
  done; done; done
done

# update results/all_runs.csv once at the end (flock: only one process at a time)
flock locks/result.lock python result.py 2>&1 | tee -a $LOG
echo -e "\n===== DONE GPU $GPU $(date) =====" | tee -a $LOG
