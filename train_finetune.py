"""
Fine-tuning lower bound: sequential training with NO continual-learning mechanism
(common.CLMethod defaults). Default: Vim-B with the same performance recipe as ViM-STR-EWC.

  python train_finetune.py CASE=breast ORDER=1 SEED=0
"""
import common as C

if __name__ == "__main__":
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"BACKBONE": "vim_base", "SAVE_TASK_CKPT": True, "RECIPE": "max"})
    C.run_sequence(C.CLMethod(), C.parse_cli(defaults))
