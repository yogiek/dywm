"""
train_finetune.py -- fine-tuning lower bound (ViM-FT): sequential training with NO continual-learning
mechanism (common.CLMethod defaults). Default: Vim-B with the same tuned recipe as DyWM (RECIPE=max).
Task checkpoints are kept (SAVE_TASK_CKPT=1): they are the input of the RQ1 attribution analysis.

  python train_finetune.py CASE=breast ORDER=1 SEED=0
"""
import common as C

if __name__ == "__main__":
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"BACKBONE": "vim_base", "SAVE_TASK_CKPT": True, "RECIPE": "max"})
    # plain CLMethod = no penalty, no extra phase: the forgetting reference
    C.run_sequence(C.CLMethod(), C.parse_cli(defaults))
