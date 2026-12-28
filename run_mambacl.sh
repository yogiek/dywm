#!/bin/bash
# run_mambacl.sh -- Mamba-CL (Cheng et al., IJCV / arXiv 2411.15469) on Vim-B, 24 blocks, with the same claiming/lock mechanism as
# run_vim.sh: the SAME command can run on several GPUs at once (one per GPU) and they share the blocks.
# Recipe of the paper/official code (see train_mambacl.py); no grid.
#
#   tmux new -s m0     GPU=0 bash run_mambacl.sh
#   tmux new -s m1     GPU=1 bash run_mambacl.sh
#   GPU=0 CASES=breast ORDERS=1 DIL_SEEDS=0 EXTRA="EPOCHS=2 TAG=smoke" bash run_mambacl.sh     # quick test
#   MODELS=mambacl_seq ...    the paper's "Mamba-Seq" baseline (same training, no projection) - optional
set -o pipefail
GPU=${GPU:?set GPU=0 or GPU=1}
export CUDA_VISIBLE_DEVICES=$GPU
BB=${BB:-vim_base}
CASES=${CASES:-"breast skin blood"}
MODELS=${MODELS:-mambacl}
ORDERS=${ORDERS:-}                                   # empty = all orders of the case
export DIL_SEEDS=${DIL_SEEDS:-"0,1,2"}
SEED_LIST=${DIL_SEEDS//,/ }
COMMON_ARGS="BACKBONE=$BB ${EXTRA:-}"
mkdir -p logs locks
LOG=logs/mambacl_gpu${GPU}_$(date +%Y%m%d_%H%M).txt
echo "===== START $(date) | GPU $GPU | $BB | models: $MODELS | cases: $CASES =====" | tee -a $LOG
nvidia-smi -L 2>/dev/null | tee -a $LOG

# record the exact code version used for this run
md5sum *.py > logs/code_mambacl_gpu${GPU}_$(date +%Y%m%d_%H%M).txt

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
  elif kill -0 "$p" 2>/dev/null && grep -q run_mambacl "/proc/$p/cmdline" 2>/dev/null; then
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

for M in $MODELS; do
  case $M in
    mambacl)     ARG="" ;;
    mambacl_seq) ARG="NULL=0" ;;
    *) echo "unknown model $M (mambacl mambacl_seq)"; exit 1 ;;
  esac
  for CASE in $CASES; do for ORDER in $(orders_of $CASE); do for SEED in $SEED_LIST; do
    run_one "${M}_${CASE}_o${ORDER}_s${SEED}" "$M $BB $CASE order=$ORDER seed=$SEED" \
      python train_mambacl.py $COMMON_ARGS $ARG CASE=$CASE ORDER=$ORDER SEED=$SEED
  done; done; done
done

flock locks/result.lock python result.py 2>&1 | tee -a $LOG
echo -e "\n===== DONE GPU $GPU $(date) =====" | tee -a $LOG
