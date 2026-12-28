# DyWM: Dynamics-Weighted Mamba Regularisation for Domain-Incremental Medical Image Classification

Code of the doctoral dissertation *"Mamba Continual Learning di Citra Medis menggunakan pendekatan Regularization"*
(Yogiek Indra). It contains the proposed method **DyWM**, its ablations, the Vision Mamba controls, every
baseline, and the analysis and statistics scripts used for the reported results.

DyWM is an EWC-type regulariser for a Vision Mamba (Vim-B) backbone. After each domain it computes:

- a **class-balanced true Fisher**, normalised to mean 1 within each parameter group; and
- a **memory-length weight** from the selective-scan dynamics.

The memory length of inner channel *j* and state *n* is `tau_jn = 1 / (mean Delta_j * |A_jn|)`. The weights are
`w = (tau / GM(tau))^gamma`, clipped to `[1/c, c]` and renormalised. They redistribute the protection inside each
parameter group: long-memory channels get more protection when `gamma > 0`, short-memory channels when `gamma < 0`.
The penalty for task *t* is

```
L = L_task + (lambda / 2) * sum_{k<t} sum_i  w_i^(k) F~_i^(k) (theta_i - theta*_i)^2
```

with `lambda` and `gamma` tuned once per case on validation data.

## Setting

| | |
|---|---|
| Scenario | Domain-incremental learning (same classes, new acquisition domain per task), no task id at test time |
| Cases | **blood** (5 WBC classes): PBC → Matek-19 → Raabin-WBC · **breast** (benign/malignant): BUSI → Breast-Lesions-USG → BUSI-WHU · **skin** (bcc, df, mel, nv): HAM10000 → Derm7pt |
| Protocol | One cyclic order per domain (3 + 3 + 2) × seeds 0, 1, 2 = **24 blocks** per method; stratified 60/20/20 split per domain and seed, identical for all methods (HAM10000 split by `lesion_id`) |
| Metrics | Matrix `R[t][j]` after every task; Avg, Forgetting (max over checkpoints), BWT; macro-F1 is the primary metric |
| Statistics | Paired by block: exact Wilcoxon signed-rank + Holm, Friedman / Nemenyi, McNemar (supporting) |

## Repository layout

All scripts sit in the repository root and import `common.py`. They take `KEY=VALUE` arguments (for example
`CASE=breast ORDER=1 SEED=0`).

| Group | Files |
|---|---|
| Shared pipeline | `common.py` (data, splits, training loop, evaluation, CL metrics, resume) · `dywm_core.py` (tau, DyWM weights, Fisher) · `vim_backbone.py`, `vim_variants.py` (Vision Mamba wrapper) |
| Data | `prepare_blood.py` (builds the three blood domains) · `make_splits.py` (split manifests) · `count_images.py` (class counts) · `check_split_leakage.py` (duplicate / leakage check) · `extract_isic2019.py` (optional MSK/BCN skin domain, not used in the final study) |
| Proposed method | `train_dywm.py` (DyWM and its ablations) · `optuna_dywm.py`, `run_optuna_dywm.sh` (one Optuna search per case, then locked) |
| Vision Mamba controls | `train_finetune.py` (ViM-FT, lower bound) · `train_ewc.py` (ViM-EWC with `BACKBONE=vim_base RECIPE=max`) · `joint_train.py` (joint training, upper reference) · `run_vim.sh` |
| Baselines | `train_ewc.py`, `train_lwf.py`, `train_packnet.py` (CNN, ResNet50) · `train_gc2.py` (GC2) · `train_sprompts.py` (S-Prompts) · `train_uniprompt.py` (UniPrompt-CL) · `train_mambacl.py` (Mamba-CL) · `select_lambda.py` · `run_*.sh` |
| Results | `result.py` (all runs → `results/all_runs.csv`, Excel) · `aggregate_results.py` (per-block table, LaTeX tables, checks) · `export_matrices.py` · `test.py` (evaluation from saved checkpoints) · `labels.json` (display names) |
| Statistics | `stats_tests.py` (pre-specified tests H2a–H2d, H3) · `rq4_perclass.py` (H4a/H4b, per-class forgetting) · `sig_test.py` (generic Wilcoxon / Friedman / McNemar) · `per_class_forgetting.py` (exploratory) |
| Analyses | `rq1_attribution.py`, `rq1_stats.py` (RQ1: forgetting attribution per Vim component) · `diagnose_forgetting.py` · `analyze_tau.py` · `recompute_mean_delta.py` |
| Efficiency | `benchmark_efficiency.py` (all methods, same GPU) · `measure_efficiency.py` (step-level, one method) · `collect_efficiency.py` (values recorded by the runs) |

## Installation

Two Python environments are used, because the Vision Mamba kernels and the transformer baselines need
different library versions. Both were used with Python 3.10, PyTorch 2.2 and CUDA 12.1 (NVIDIA A100 40 GB
and RTX GPUs).

### 1. Vision Mamba environment (DyWM, ablations, ViM controls, Mamba-CL, analyses)

```bash
conda create -n vim python=3.10 -y && conda activate vim
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Vision Mamba code and its CUDA kernels (official repository hustvl/Vim)
git clone https://github.com/hustvl/Vim.git third_party/Vim
ln -s third_party/Vim/vim vim                       # vim/models_mamba.py must be importable
pip install causal-conv1d==1.4.0 --no-build-isolation
pip install -e third_party/Vim/mamba-1p1p1 --no-build-isolation     # Vim's fork of mamba-ssm 1.1.1
export PYTHONPATH=$PWD/vim:$PWD:$PYTHONPATH         # vim/ is needed for its "rope" import
```

The CUDA extensions need `nvcc` 12.1 and a host compiler supported by it (gcc ≤ 12). Inside conda, for example:
`conda install -c nvidia cuda-nvcc=12.1` and `conda install -c conda-forge gcc_linux-64=11 gxx_linux-64=11`.

ImageNet weights: download `vim_b_midclstok_81p9acc.pth` from Hugging Face (`hustvl/Vim-base-midclstok`) into
`pretrained/`, or set `VIM_PRETRAINED=/path/to/checkpoint.pth`.

### 2. Baseline environment (ViT / DINOv2 baselines; CNN, ResNet50 and GC2 also run here)

```bash
conda create -n baseline python=3.10 -y && conda activate baseline
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-baselines.txt
```

## Data

Set `DIL_DATA_ROOT` to a folder with one sub-folder per domain and one sub-folder per class:

```
$DIL_DATA_ROOT/
  pbci/  matek/  raabin/        basophil/ eosinophil/ lymphocyte/ monocyte/ neutrophil/
  busi/  breast/  busiwhu/      benign/ malignant/
  ham10000/  derm/              bcc/ df/ mel/ nv/
  HAM10000_metadata.csv         (image_id, lesion_id: HAM10000 is split by lesion)
```

The datasets are public but are not redistributed here. Obtain them from their original sources and respect
their licences. `prepare_blood.py` builds the three blood domains from the original PBC, Matek-19 and
Raabin-WBC folders.

## Reproducing the experiments

Every training script skips a block whose `summary.json` already exists. After a kill (for example a SLURM
time limit), running the same command again resumes the block from the last finished task or from the last
in-task checkpoint (`RESUME_MIN`, default 15 minutes).

```bash
export DIL_DATA_ROOT=/path/to/DIL
python make_splits.py                              # 1. split manifests (once, shared by all methods)

bash run_optuna_dywm.sh                            # 2. Optuna per case -> configs/recipe.json, configs/dywm.json

GPU=0 MODELS=dywm bash run_vim.sh                  # 3. DyWM, 24 blocks (start on several GPUs to share blocks)
GPU=0 MODELS="notau nocb notau_nocb ssm proj finetune ewc" bash run_vim.sh     #    ablations and ViM controls
for c in blood breast skin; do for s in 0 1 2; do python joint_train.py CASE=$c SEED=$s; done; done

bash run_ewc.sh; bash run_lwf.sh; bash run_packnet.sh; bash run_gc2.sh         # 4. baselines
GPU=0 bash run_mambacl.sh
STAGE=grid bash run_sprompts.sh && bash run_sprompts.sh                        #    (baseline environment)
bash run_uniprompt.sh

python result.py                                   # 5. collect all runs
python aggregate_results.py                        #    rekap/per_block.csv + LaTeX tables + consistency checks
python stats_tests.py                              # 6. hypothesis tests (RQ2, RQ3)
python rq4_perclass.py                             #    per-class forgetting (RQ4)
python rq1_attribution.py METHOD=finetune && python rq1_stats.py METHOD=finetune    # 7. RQ1
CUDA_VISIBLE_DEVICES=0 python benchmark_efficiency.py METHODS=vim_base-dywm,vim_base-finetune   # 8. efficiency
```

A single block: `python train_dywm.py CASE=breast ORDER=1 SEED=0`. A quick smoke test:
`python train_dywm.py CASE=breast ORDER=1 SEED=0 DYWM_LAMBDA=1 GAMMA=1 EPOCHS=2 TAG=smoke`.

## Outputs

Each block writes to `results/<method_tag>/<backbone>/<case>/o<order>/s<seed>/`:

- `summary.json`: configuration, split hashes, the matrices `R` (val and test, all metrics), Avg / Forgetting / BWT,
  final per-domain metrics with per-class recall, efficiency figures and the software environment.
- `preds/t<k>_<domain>.npz`: test labels, predictions and probabilities after every task, used by the paired tests.
- `log.txt`, `figs/`: training log, loss curves and confusion matrices.

Model weights go to `saved_models/...`. Task checkpoints (`task{t}.pth`) are kept for the Vision Mamba models
because the RQ1 analyses need them.

## Adding a method

Subclass `common.CLMethod`, override the hooks you need, and call `common.run_sequence(method, cfg)`. The hooks
are `begin_task`, `train_mode`, `task_loss`, `penalty`, `after_backward`, `after_step`, `post_train`, `end_task`
and `forward_eval`. See `train_ewc.py` for a minimal example.

## Citation

If you use this code, please cite the dissertation (citation to be added).

## Licence

To be added. Re-implemented baselines follow their papers and official code (GC2, S-Prompts, UniPrompt-CL,
Mamba-CL); see the docstrings of the corresponding scripts.
