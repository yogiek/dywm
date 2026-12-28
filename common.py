"""
common.py -- shared pipeline of ALL Domain-Incremental Learning (DIL) methods in this study
(DyWM, its ablations, the ViM controls and every baseline).

Everything that must be IDENTICAL across methods lives here, so a fair comparison
(and a paired significance test) is guaranteed by construction:
  * datasets / domains / domain orders: 3 cases (blood 3 domains, breast 3 domains, skin 2 domains),
    one cyclic order per domain -> 3 + 3 + 2 orders, x 3 seeds = 24 blocks per method
  * per-seed stratified 60/20/20 split manifests (same split for every method, checked by a hash)
  * HAM10000 split by lesion_id (no lesion appears in two splits)
  * transforms, backbones (CNN5Block, ResNet50-ImageNet, Vision Mamba Vim-tiny/small/base)
  * training loop: early stopping on validation macro-F1 with two recipes,
      "standard" (Adam, plain CE, no augmentation; CNN/ResNet baselines) and
      "max" (online augmentation, AdamW, ReduceLROnPlateau, grad clipping, label smoothing,
             class-weighted CE; DyWM and the ViM controls)
  * evaluation after every task on ALL domains -> matrix R[t][j] for every metric
  * Average, Forgetting (max over checkpoints) and BWT (Lopez-Paz & Ranzato, 2017)
  * per-run summary.json + saved test predictions (for McNemar / bootstrap tests)
  * resume after a kill (e.g. a SLURM time limit), task-level and inside a task

A CL method is a subclass of CLMethod that overrides a few hooks (see train_ewc.py, train_dywm.py).
Run order for one sequence:
    for each task t:  begin_task -> train (task loss + penalty) -> post_train -> end_task
                      -> evaluate all domains
"""
import os
import sys
import json
import time
import copy
import random
import hashlib
import datetime
import io

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import (precision_score, recall_score, f1_score, confusion_matrix,
                             classification_report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================================
# 0. GLOBAL SETTINGS
# ==========================================================
# Data location: set the environment variable DIL_DATA_ROOT to the folder that holds one
# sub-folder per domain (pbci/, matek/, ..., each with one sub-folder per class).
DATA_ROOT    = os.environ.get("DIL_DATA_ROOT", "../dataset/DIL")
SPLIT_DIR    = "splits"
RESULTS_ROOT = "results"
CKPT_ROOT    = "saved_models"
CONFIG_DIR   = "configs"

IMG_EXT   = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
IMG_SIZE  = 224
RATIOS    = {"train": 0.60, "val": 0.20, "test": 0.20}
# Seeds used for every method. Change ONCE before the first run (decided: 3 seeds 0,1,2).
SEEDS     = [int(x) for x in os.environ.get("DIL_SEEDS", "0,1,2").split(",")]
# Data loading in the main process: deterministic and safe in containers with a small /dev/shm.
NUM_WORKERS = 0       # 0 = no worker subprocesses (safe for Docker with small /dev/shm)

# Metrics reported (all in percent). Balanced accuracy is NOT reported separately:
# for single-label multi-class it is identical to recall_macro.
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro",
           "precision_weighted", "recall_weighted", "f1_weighted"]

# ==========================================================
# 1. DOMAINS AND CASES
# ==========================================================
# Domain id -> display name and folder name under DATA_ROOT.
DOMAINS = {
    # blood (5 classes: basophil, eosinophil, lymphocyte, monocyte, neutrophil)
    "pbci":     {"name": "PBCI-DS (PBC, Barcelona)",        "dir": "pbci"},
    "matek":    {"name": "Matek-19 (LMU Munich)",           "dir": "matek"},
    "raabin":   {"name": "Raabin-WBC (Tehran)",             "dir": "raabin"},
    # breast (2 classes: benign, malignant)
    "busi":     {"name": "Breast Ultrasound MNIST (BUSI)",  "dir": "busi"},
    "breast":   {"name": "Breast-Lesions-USG",              "dir": "breast"},
    "busiwhu":  {"name": "BUSI-WHU",                        "dir": "busiwhu"},
    # skin (4 classes: bcc, df, mel, nv) -- 2 domains
    "ham10000": {"name": "HAM10000",                        "dir": "ham10000"},
    "derm":     {"name": "Derm7pt (dermoscopic)",           "dir": "derm"},
}

# Base order (order 1). The other orders are cyclic shifts, so every domain is
# first once: 3 domains -> A-B-C, B-C-A, C-A-B ; 2 domains (skin) -> A-B, B-A.
# Order 1 of every case. Orders 2..T are cyclic shifts (see get_order).
CASES = {
    "blood":  ["pbci", "matek", "raabin"],
    "breast": ["busi", "breast", "busiwhu"],
    "skin":   ["ham10000", "derm"],
}


def get_orders(case):
    """Order ids for a case: one cyclic order per domain (3 for blood/breast, 2 for skin)."""
    return list(range(1, len(CASES[case]) + 1))

# Domains that must be split by GROUP (e.g. several images of one lesion).
# HAM10000 has several images per lesion: images of one lesion must stay in one split.
GROUP_METADATA = {
    "ham10000": {"csv": os.path.join(DATA_ROOT, "HAM10000_metadata.csv"),
                 "image_col": "image_id", "group_col": "lesion_id"},
}


def get_order(case, order):
    base = CASES[case]
    k = (int(order) - 1) % len(base)
    return base[k:] + base[:k]


def domain_path(domain):
    return os.path.join(DATA_ROOT, DOMAINS[domain]["dir"])


# ==========================================================
# 2. CLI (KEY=VALUE, same style as before)
# ==========================================================
def parse_cli(defaults):
    """defaults: dict KEY -> default value; type of the default decides the cast."""
    cfg = dict(defaults)
    for token in sys.argv[1:]:
        if "=" not in token:
            print(f"[WARN] Ignoring unrecognized argument: {token}")
            continue
        k, v = token.split("=", 1)
        k = k.strip().upper()
        v = v.strip()
        if k in defaults and defaults[k] is not None:
            t = type(defaults[k])
            if t is bool:
                v = v.lower() in ("1", "true", "yes", "y")
            else:
                v = t(v)
        cfg[k] = v
        cfg.setdefault("_CLI_KEYS", []).append(k)
    return cfg


# Default command-line options shared by all training scripts (KEY=VALUE on the command line).
COMMON_DEFAULTS = {
    "CASE": "breast", "ORDER": 1, "SEED": 0, "BACKBONE": "cnn",
    "LR": 1e-4, "BATCH": 16, "EPOCHS": 300, "PATIENCE": 25,
    "PRETRAINED": True,      # only used by resnet50
    "SAVE_CKPT": True,       # save final model weights
    "SAVE_TASK_CKPT": False, # also keep the model after EVERY task (needed by test.py)
    "EVAL": True,            # evaluate after every task in the training process
    "TAG": "",               # optional suffix for the method folder (e.g. grid runs)
    # ---- training recipe. "standard" = baselines (Adam, CE, nothing else).
    # "max" = proposed + ViM controls: online augmentation, AdamW, ReduceLROnPlateau,
    #          grad clipping, label smoothing, class-weighted CE (values from configs/recipe.json)
    "RECIPE": "standard",
    "AUG": False, "OPT": "adam", "WD": 0.0, "SCHED": "none", "CLIP": 0.0, "LS": 0.0, "CW": False,
    # imbalance handling when CW=1: sqrt = weights 1/sqrt(n_c) (default), inv = 1/n_c,
    # la = logit adjustment / balanced softmax (Menon et al. 2021): CE(logits + LA_TAU*log prior)
    "CW_MODE": "sqrt", "LA_TAU": 1.0,
    "SAMPLER": "none",       # none | balanced (class-balanced sampling of the training split)
    # ---- resume after a kill (e.g. SLURM time limit). Two levels, both in the checkpoint folder:
    #   resume_seq.pt  : written after every FINISHED task (model, method state, R matrix, ...)
    #   resume_task.pt : written every RESUME_MIN minutes inside a task (model, optimizer, scheduler,
    #                    best model so far, epoch, patience, history) and once when training of the task ends
    # A restarted run continues from the last of them; both files are deleted when summary.json is written.
    "RESUME": True, "RESUME_MIN": 15.0,
}

# Fallback values of the "max" recipe when configs/recipe.json has no entry for the case/backbone.
MAX_RECIPE_DEFAULTS = {"AUG": True, "OPT": "adamw", "SCHED": "plateau", "CW": True, "CW_MODE": "sqrt",
                       "LR": 3e-5, "WD": 1e-4, "CLIP": 1.0, "LS": 0.1}
RECIPE_FILE = "recipe.json"          # configs/recipe.json[case][backbone]: tuned recipe values (Optuna)


def apply_recipe(cfg):
    """RECIPE=max: fill the recipe keys (tuned values if configs/recipe.json has them, otherwise
    MAX_RECIPE_DEFAULTS). Keys typed explicitly on the command line always win."""
    if cfg.get("RECIPE", "standard") != "max":
        return cfg
    cli = set(cfg.get("_CLI_KEYS", []))
    vals = dict(MAX_RECIPE_DEFAULTS)
    path = os.path.join(CONFIG_DIR, RECIPE_FILE)
    tuned = {}
    if os.path.exists(path):
        tuned = json.load(open(path)).get(cfg["CASE"], {}).get(cfg["BACKBONE"], {})
        vals.update({k: v for k, v in tuned.items() if k in ("LR", "WD", "CLIP", "LS", "CW_MODE")})
    for k, v in vals.items():
        if k not in cli:
            cfg[k] = v
    cfg["RECIPE_SOURCE"] = f"tuned ({path})" if tuned else "MAX_RECIPE_DEFAULTS (not tuned yet)"
    return cfg


# Full determinism (cuDNN benchmark off) so that every method sees the same randomness per seed.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================================
# 3. SPLIT MANIFESTS (per domain, per seed; identical for all methods)
# ==========================================================
def list_domain_files(domain):
    root = domain_path(domain)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Domain folder not found: {root}")
    items = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir):
            continue
        for f in sorted(os.listdir(cdir)):
            if f.lower().endswith(IMG_EXT):
                items.append((f"{cls}/{f}", cls))
    if not items:
        raise RuntimeError(f"No images found in {root}")
    return items


def _sha1(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _load_groups(domain, items):
    """Return dict relpath -> group id. Default: each image is its own group."""
    if domain not in GROUP_METADATA:
        return {rel: rel for rel, _ in items}
    meta = GROUP_METADATA[domain]
    if not os.path.exists(meta["csv"]):
        raise FileNotFoundError(
            f"{domain} must be split by {meta['group_col']}, but metadata file "
            f"{meta['csv']} was not found. Put HAM10000_metadata.csv there.")
    import csv
    stem2group = {}
    with open(meta["csv"], newline="") as fh:
        for row in csv.DictReader(fh):
            stem2group[row[meta["image_col"]].strip()] = row[meta["group_col"]].strip()
    groups, missing = {}, []
    for rel, _ in items:
        stem = os.path.splitext(os.path.basename(rel))[0]
        if stem in stem2group:
            groups[rel] = stem2group[stem]
        else:
            missing.append(rel)
    if missing:
        raise RuntimeError(f"{len(missing)} images of {domain} not in metadata, e.g. {missing[:3]}")
    return groups


def _stratified_group_split(items, groups, seed):
    """Per class: shuffle groups, fill test then val to their target image counts,
    rest -> train. Every class with >=3 groups gets >=1 group in val and test."""
    rng = np.random.RandomState(seed)
    out = {"train": [], "val": [], "test": []}
    by_cls = {}
    for rel, cls in items:
        by_cls.setdefault(cls, {}).setdefault(groups[rel], []).append(rel)
    for cls in sorted(by_cls):
        gdict = by_cls[cls]
        gids = sorted(gdict)
        rng.shuffle(gids)
        n = sum(len(gdict[g]) for g in gids)
        if len(gids) < 3:
            print(f"[WARN] class '{cls}' has only {len(gids)} group(s); all go to train.")
            for g in gids:
                out["train"] += [[r, cls] for r in gdict[g]]
            continue
        # Fill test first, then val, group by group, until each reaches its target share of the class.
        tgt_test = max(1, int(round(RATIOS["test"] * n)))
        tgt_val  = max(1, int(round(RATIOS["val"] * n)))
        cnt = {"test": 0, "val": 0}
        for i, g in enumerate(gids):
            remaining_groups = len(gids) - i
            if cnt["test"] < tgt_test and remaining_groups > 2:
                s = "test"
            elif cnt["val"] < tgt_val and remaining_groups > 1:
                s = "val"
            else:
                s = "train"
            if s in cnt:
                cnt[s] += len(gdict[g])
            out[s] += [[r, cls] for r in sorted(gdict[g])]
    for s in out:
        out[s].sort()
    return out


def get_split(domain, seed, verbose=False):
    """Load (or create once) the split manifest for (domain, seed)."""
    os.makedirs(SPLIT_DIR, exist_ok=True)
    path = os.path.join(SPLIT_DIR, f"{domain}_s{seed}.json")
    items = list_domain_files(domain)
    # Fingerprint of the file list: a manifest is refused if the dataset folder changed after it was made.
    file_fp = _sha1(items)
    if os.path.exists(path):
        with open(path) as fh:
            man = json.load(fh)
        if man["file_fingerprint"] != file_fp:
            raise RuntimeError(
                f"Files in {domain_path(domain)} changed since {path} was created. "
                f"Delete the manifests of this domain (splits/{domain}_s*.json) and ALL "
                f"results that used them, then rerun.")
        return man
    groups = _load_groups(domain, items)
    sp = _stratified_group_split(items, groups, seed)
    counts = {s: {} for s in sp}
    for s in sp:
        for _, c in sp[s]:
            counts[s][c] = counts[s].get(c, 0) + 1
    man = {
        "domain": domain, "seed": seed, "ratios": RATIOS,
        "grouped_by": GROUP_METADATA.get(domain, {}).get("group_col"),
        "classes": sorted({c for _, c in items}),
        "file_fingerprint": file_fp,
        "train": sp["train"], "val": sp["val"], "test": sp["test"],
        "counts": counts,
    }
    # The split hash is stored in every summary.json; aggregate_results.py checks that all methods match.
    man["split_hash"] = _sha1({"domain": domain, **{s: man[s] for s in ("train", "val", "test")}})
    with open(path, "w") as fh:
        json.dump(man, fh, indent=1)
    if verbose:
        print(f" Created split {path}")
    return man


# All domains of a case share one label space (union of the class names).
def get_global_classes(case):
    sets = {d: set(get_split(d, SEEDS[0])["classes"]) for d in CASES[case]}
    allc = sorted(set().union(*sets.values()))
    for d, s in sets.items():
        if s != set(allc):
            print(f"[WARN] domain '{d}' classes {sorted(s)} differ from union {allc}")
    return allc


# ==========================================================
# 4. DATA
# ==========================================================
NORM = {
    "cnn":      ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    "resnet50": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),   # ImageNet
    "vim":      ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),   # Vim was pretrained with ImageNet mean/std
}
VIM_BACKBONES = ("vim_tiny", "vim_small", "vim_base")


def is_vim(backbone):
    return backbone in VIM_BACKBONES


def backbone_name(backbone):
    if is_vim(backbone):
        return f"Vision Mamba Vim-{backbone.split('_')[1]} (ImageNet)"
    return {"cnn": "CNN Custom 5-Block", "resnet50": "ResNet50 (ImageNet)"}[backbone]


def get_transform(backbone, aug=False):
    """aug=True -> ONLINE augmentation of the training split only (a new random variant every epoch;
    no image is duplicated or saved, val/test are never augmented). One set for all cases, chosen so
    that it is valid for microscopy, dermoscopy AND ultrasound:
      horizontal flip; rotation +-15 deg, shift 5 %, scale 0.9-1.1 (no vertical flip / 90-deg rotation:
      ultrasound has a fixed top-to-bottom depth axis); mild brightness/contrast +-0.2 (acquisition
      variation); mild saturation +-0.2 and hue +-0.02 (stain/camera colour variation; no effect on
      grey-scale ultrasound)."""
    mean, std = NORM["vim" if is_vim(backbone) else backbone]
    ops = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if aug:
        ops += [transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(ops)


class ManifestDataset(Dataset):
    def __init__(self, domain, entries, class_to_idx, transform):
        self.root = domain_path(domain)
        self.samples = [(os.path.join(self.root, rel), class_to_idx[c]) for rel, c in entries]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def make_loaders(domain, seed, backbone, class_to_idx, batch, aug=False, sampler="none"):
    """sampler='balanced': class-balanced WeightedRandomSampler for the training split
    (each class drawn equally often; epoch length = training-set size)."""
    man = get_split(domain, seed)
    tf, tf_aug = get_transform(backbone), get_transform(backbone, aug=aug)
    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()
    out = {}
    for s in ("train", "val", "test"):
        ds = ManifestDataset(domain, man[s], class_to_idx, tf_aug if s == "train" else tf)
        smp = None
        if s == "train" and sampler == "balanced":
            lab = np.array([y for _, y in ds.samples])
            cnt = np.bincount(lab)
            w = torch.tensor(1.0 / cnt[lab], dtype=torch.double)
            smp = torch.utils.data.WeightedRandomSampler(w, num_samples=len(lab), replacement=True, generator=g)
        out[s] = DataLoader(ds, batch_size=batch, shuffle=(s == "train" and smp is None), sampler=smp,
                            num_workers=NUM_WORKERS, pin_memory=pin,
                            generator=g if (s == "train" and smp is None) else None)
    # same training images WITHOUT augmentation (Fisher / importance estimation)
    # Non-augmented, non-shuffled copy of the training split, used for Fisher / tau estimation.
    out["train_noaug"] = DataLoader(ManifestDataset(domain, man["train"], class_to_idx, tf),
                                    batch_size=batch, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin)
    out["split_hash"] = man["split_hash"]
    out["counts"] = man["counts"]
    return out


# ==========================================================
# 5. BACKBONES
# ==========================================================
class CNN5Block(nn.Module):
    def __init__(self, num_classes, in_channels=3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        self.features = nn.Sequential(
            block(in_channels, 32), block(32, 64), block(64, 128),
            block(128, 256), block(256, 512),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.global_pool(self.features(x)).flatten(1))


def build_model(backbone, num_classes, pretrained=True):
    # Vision Mamba is built by vim_backbone.py (wrapper around the hustvl/Vim code).
    if is_vim(backbone):                       # needs vim_backbone.py + vim_variants.py (Vision Mamba code)
        import vim_backbone
        return vim_backbone.build(backbone.split("_")[1], num_classes, pretrained)
    if backbone == "cnn":
        return CNN5Block(num_classes)
    if backbone == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unknown BACKBONE={backbone} (use cnn, resnet50, {', '.join(VIM_BACKBONES)})")


def model_stats(model):
    total = sum(p.numel() for p in model.parameters())
    gflops = None
    # thop cannot count the fused selective-scan kernels -> analytic GMACs for Vision Mamba.
    if hasattr(model, "layers") and any(hasattr(m, "A_log") for m in model.modules()):
        import vim_backbone                    # thop cannot see Mamba's fused CUDA kernels
        return total, vim_backbone.count_gmacs(model, IMG_SIZE)
    try:
        from thop import profile
        m = copy.deepcopy(model).to(DEVICE).eval()
        dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE)
        flops, _ = profile(m, inputs=(dummy,), verbose=False)
        gflops = flops / 1e9          # thop reports MACs; kept as in the earlier pipeline
        del m
    except ImportError:
        print("[WARN] 'thop' not installed -> GFLOPs not reported (pip install thop)")
    except Exception as e:
        print(f"[WARN] GFLOPs failed: {e}")
    return total, gflops


# ==========================================================
# 6. METRICS
# ==========================================================
def compute_metrics(y_true, y_pred, num_classes, class_names=None):
    labels = list(range(num_classes))
    kw = dict(labels=labels, zero_division=0)
    return {
        "accuracy":           100.0 * float(np.mean(y_true == y_pred)),
        "precision_macro":    100.0 * precision_score(y_true, y_pred, average="macro", **kw),
        "recall_macro":       100.0 * recall_score(y_true, y_pred, average="macro", **kw),
        "f1_macro":           100.0 * f1_score(y_true, y_pred, average="macro", **kw),
        "precision_weighted": 100.0 * precision_score(y_true, y_pred, average="weighted", **kw),
        "recall_weighted":    100.0 * recall_score(y_true, y_pred, average="weighted", **kw),
        "f1_weighted":        100.0 * f1_score(y_true, y_pred, average="weighted", **kw),
        # Per-class recall is kept for the per-class forgetting analysis (minority classes).
        "per_class_recall":   (100.0 * recall_score(y_true, y_pred, average=None, **kw)).tolist(),
        "confusion_matrix":   confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "support":            int(len(y_true)),
        "report_str":         classification_report(
            y_true, y_pred, labels=labels, digits=4, zero_division=0,
            target_names=class_names or [str(i) for i in labels]),
    }


@torch.no_grad()
def predict(method, model, loader):
    model.eval()
    ys, ps, probs = [], [], []
    t0 = time.time()
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        logits = method.forward_eval(model, x)
        pr = torch.softmax(logits, 1)
        probs.append(pr.cpu().numpy())
        ps.append(pr.argmax(1).cpu().numpy())
        ys.append(y.numpy())
    elapsed = time.time() - t0
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(probs), elapsed


# Continual-learning metrics from the matrix R (row t = model after task t, column j = domain j).
def cl_metrics(R):
    """R: T x T list (row = model after task t, col = domain j). Returns
    average (final row), forgetting (max-over-checkpoints), BWT (Lopez-Paz)."""
    R = np.asarray(R, dtype=float)
    T = R.shape[0]
    avg = float(R[T - 1].mean())
    forg_i, bwt_i = [], []
    for i in range(T - 1):
        # Forgetting of domain i: best value at any earlier checkpoint minus the final value.
        forg_i.append(float(R[i:T - 1, i].max() - R[T - 1, i]))
        # BWT of domain i: final value minus the value right after learning domain i.
        bwt_i.append(float(R[T - 1, i] - R[i, i]))
    return {
        "average": avg,
        "forgetting": float(np.mean(forg_i)) if forg_i else None,
        "bwt": float(np.mean(bwt_i)) if bwt_i else None,
        "forgetting_per_domain": forg_i,
        "bwt_per_domain": bwt_i,
    }


# ==========================================================
# 7. CL METHOD INTERFACE
# ==========================================================
class CLMethod:
    """Override the hooks you need. Default = plain fine-tuning."""
    name = "finetune"

    def hparams(self):
        return {}

    def setup(self, domains, loaders, classes, res_dir):
        """Called once before task 1 (e.g. to keep references for extra evaluations)."""
        pass

    def begin_task(self, model, t, domain, loaders):
        pass

    def train_mode(self, model):
        """Called at the start of every training epoch (e.g. keep frozen BN in eval mode)."""
        model.train()

    def post_train(self, model, t, domain, loaders, cfg, num_classes, is_last):
        """Optional extra training phase after the main one (e.g. PackNet prune + retrain).
        Return a dict (may contain 'train_time_sec') or None."""
        return None

    def task_loss(self, outputs, labels):
        """Override to replace the recipe's task loss (return None = use the recipe's CE)."""
        return None

    def penalty(self, model, images, labels, outputs):
        """Extra loss term added to CE (return None for no term)."""
        return None

    def after_backward(self, model):
        """E.g. gradient masking (PackNet)."""
        pass

    def after_step(self, model):
        pass

    def end_task(self, model, t, domain, loaders, is_last):
        pass

    def forward_eval(self, model, x):
        """Logits used for ALL evaluation (val + test). Domain-agnostic: no task id."""
        return model(x)

    def make_optimizer(self, model, lr):
        return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


# ==========================================================
# 8. LOGGING HELPERS (stdout is also written to <run dir>/log.txt)
# ==========================================================
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def _peak_mb():
    return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0


def _safe(s):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)


def save_curves(history, best_epoch, title, path_prefix):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep, [h["train_loss"] for h in history], marker="o", ms=3, label="Train Loss")
    ax.plot(ep, [h["val_loss"] for h in history], marker="o", ms=3, label="Val Loss")
    ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch {best_epoch}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title(title, fontsize=9)
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(path_prefix + "_loss.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ep, [h["val_f1"] for h in history], marker="o", ms=3, color="green", label="Val Macro-F1")
    ax.axvline(best_epoch, color="gray", ls="--", lw=1, label=f"best epoch {best_epoch}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Macro-F1 (%)"); ax.set_title(title, fontsize=9)
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(path_prefix + "_valf1.png", dpi=150); plt.close(fig)


def save_confusion_matrix(cm, class_names, path, title):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(1.2 + 0.9 * len(class_names), 1.0 + 0.8 * len(class_names)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)
    th = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > th else "black")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ==========================================================
# 9. TRAINING ONE TASK (no tricks: Adam, CE, early stopping on val macro-F1)
# ==========================================================
@torch.no_grad()
def _val_pass(method, model, loader, num_classes):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot, n, ys, ps = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        out = method.forward_eval(model, x)
        tot += ce(out, y).item()
        n += y.size(0)
        ys.append(y.cpu().numpy()); ps.append(out.argmax(1).cpu().numpy())
    yt, yp = np.concatenate(ys), np.concatenate(ps)
    m = compute_metrics(yt, yp, num_classes)
    return tot / max(n, 1), m["accuracy"], m["f1_macro"]


def _class_weights(loader, num_classes, mode="sqrt"):
    labels = np.array([y for _, y in loader.dataset.samples])
    cnt = np.bincount(labels, minlength=num_classes).astype(float)
    w = np.zeros(num_classes)
    p = cnt > 0
    w[p] = 1.0 / (np.sqrt(cnt[p]) if mode == "sqrt" else cnt[p])
    w[p] /= w[p].mean()                              # mean 1 over the classes present in this task
    return torch.tensor(w, dtype=torch.float32, device=DEVICE), cnt


# ---------------------------------------------------------- resume helpers
# Method attributes that are rebuilt on restart and must not be pickled into the resume files.
_RESUME_SKIP = {"loaders", "loaders_", "domains", "domains_", "res_dir", "trial", "opt", "cfg"}
# A resume file is only used if these settings are unchanged (otherwise the run stops with a message).
_RESUME_KEYS = ("CASE", "ORDER", "SEED", "BACKBONE", "LR", "BATCH", "EPOCHS", "PATIENCE", "AUG", "OPT", "WD",
                "SCHED", "CLIP", "LS", "CW", "CW_MODE", "LA_TAU", "SAMPLER", "RECIPE")


def _rng_state():
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _cpu_byte(t):
    """RNG states must be CPU ByteTensors; torch.load(map_location=cuda) moves them to the GPU"""
    return t.detach().to("cpu", torch.uint8) if torch.is_tensor(t) else t


def _set_rng_state(st):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(_cpu_byte(st["torch"]))
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([_cpu_byte(x) for x in st["cuda"]])
        except Exception as e:
            print(f" [RESUME] CUDA RNG state not restored ({type(e).__name__}); training continues")


def _loader_gen(loader):
    """the torch.Generator that drives shuffling / balanced sampling of a training loader (or None)"""
    return loader.generator if loader.generator is not None else getattr(loader.sampler, "generator", None)


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _method_state(method):
    """everything a method keeps between tasks (Fisher, anchors, old models, ...), except loaders etc."""
    out = {}
    for k, v in method.__dict__.items():
        if k in _RESUME_SKIP:
            continue
        try:
            torch.save(v, io.BytesIO())
            out[k] = v
        except Exception as e:                               # not picklable -> not part of the state
            print(f" [RESUME] method attribute '{k}' not saved ({type(e).__name__})")
    return out


def _resume_sig(cfg, method):
    return {"method": method.name, **{k: cfg.get(k) for k in _RESUME_KEYS}}


def train_task(method, model, loaders, cfg, num_classes, resume_path=None, resume_sig=None):
    """Train the model on ONE domain (task) with early stopping on validation macro-F1.
    The best model (in memory) is loaded back at the end. With resume_path the state is saved every
    RESUME_MIN minutes and once when training ends, so a killed job continues where it stopped."""
    # Optimizer: AdamW for the "max" recipe, otherwise the method's own optimizer (default Adam).
    if cfg.get("OPT", "adam") == "adamw":
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=cfg["LR"], weight_decay=cfg.get("WD", 0.0))
    else:
        opt = method.make_optimizer(model, cfg["LR"])
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)
             if cfg.get("SCHED", "none") == "plateau" else None)
    cw, la_shift = None, None
    # Class imbalance: class-weighted CE (sqrt / inv) or logit-adjusted CE (la).
    if cfg.get("CW", False):
        mode = cfg.get("CW_MODE", "sqrt")
        if mode == "la":
            labels = np.array([y for _, y in loaders["train"].dataset.samples])
            cnt = np.maximum(np.bincount(labels, minlength=num_classes).astype(float), 1.0)
            prior = cnt / cnt.sum()
            la_shift = torch.tensor(float(cfg.get("LA_TAU", 1.0)) * np.log(prior), dtype=torch.float32,
                                    device=DEVICE)
            print(f" Logit-adjusted CE (tau={cfg.get('LA_TAU', 1.0)}): train prior "
                  f"{[round(x, 4) for x in prior.tolist()]}  (applied in training only)")
        elif mode in ("sqrt", "inv"):
            cw, cnt = _class_weights(loaders["train"], num_classes, mode)
            print(f" Class-weighted CE ({mode}): counts {cnt.astype(int).tolist()} -> weights "
                  f"{[round(x, 3) for x in cw.tolist()]}")
        else:
            raise SystemExit("CW_MODE must be sqrt, inv or la")
    ls, clip = float(cfg.get("LS", 0.0)), float(cfg.get("CLIP", 0.0))
    best_f1, best_acc, best_epoch, best_state, patience = -1.0, 0.0, 0, None, 0
    history = []
    t_start = time.time()
    start_epoch, every = 1, 60.0 * float(cfg.get("RESUME_MIN", 15.0))
    # Resume inside this task (model, optimizer, scheduler, best model, patience, RNG and loader states).
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=DEVICE, weights_only=False)
        if ck.get("sig") != resume_sig:
            raise SystemExit(f"{resume_path} was written with another configuration:\n  {ck.get('sig')}\n"
                             f"  now {resume_sig}\nDelete it (or run with RESUME=0) to start this task again.")
        model.load_state_dict(ck["model"])
        best_f1, best_acc, best_epoch, patience = ck["best_f1"], ck["best_acc"], ck["best_epoch"], ck["patience"]
        best_state, history = ck["best_state"], ck["history"]
        t_start = time.time() - ck["elapsed"]
        if ck.get("finished"):
            print(f"\n [RESUME] training of this task had finished (best epoch {best_epoch}); "
                  f"continuing with the steps after training")
            return {"best_epoch": best_epoch, "best_val_f1": best_f1, "best_val_acc": best_acc,
                    "epochs_run": len(history), "train_time_sec": ck["elapsed"], "history": history,
                    "resumed": True}
        opt.load_state_dict(ck["opt"])
        if sched is not None and ck.get("sched") is not None:
            sched.load_state_dict(ck["sched"])
        _set_rng_state(ck["rng"])
        if ck.get("gen") is not None and _loader_gen(loaders["train"]) is not None:
            _loader_gen(loaders["train"]).set_state(_cpu_byte(ck["gen"]))
        start_epoch = ck["epoch"] + 1
        print(f"\n [RESUME] continuing this task at epoch {start_epoch} (best val macro-F1 {best_f1:.2f} at "
              f"epoch {best_epoch}, patience {patience}/{cfg['PATIENCE']}, {ck['elapsed'] / 60:.0f} min done)")

    def _save(epoch, finished):
        if not resume_path:
            return
        _atomic_save({"sig": resume_sig, "epoch": epoch, "finished": finished, "model": model.state_dict(),
                      "opt": None if finished else opt.state_dict(),
                      "sched": None if (finished or sched is None) else sched.state_dict(),
                      "best_f1": best_f1, "best_acc": best_acc, "best_epoch": best_epoch, "patience": patience,
                      "best_state": None if finished else best_state, "history": history,
                      "elapsed": time.time() - t_start, "rng": _rng_state(),
                      "gen": None if _loader_gen(loaders["train"]) is None
                      else _loader_gen(loaders["train"]).get_state()}, resume_path)

    last_save = time.time()
    for epoch in range(start_epoch, cfg["EPOCHS"] + 1):
        ep0 = time.time()
        print(f"\nEpoch [{epoch}/{cfg['EPOCHS']}] started at {_now()} | LR={opt.param_groups[0]['lr']:.8f}")
        method.train_mode(model)
        sum_ce = sum_pen = 0.0
        n = 0
        for x, y in loaders["train"]:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            # Task loss: the method may replace it; otherwise CE with the recipe's weights / smoothing.
            loss_ce = method.task_loss(out, y)
            if loss_ce is None:
                logits = out + la_shift if la_shift is not None else out
                loss_ce = nn.functional.cross_entropy(logits, y, weight=cw, label_smoothing=ls)
            # Regularisation term of the CL method (e.g. the DyWM / EWC quadratic penalty).
            pen = method.penalty(model, x, y, out)
            loss = loss_ce if pen is None else loss_ce + pen
            loss.backward()
            # Hook between backward and step (e.g. PackNet gradient masks).
            method.after_backward(model)
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            method.after_step(model)
            bs = x.size(0)
            sum_ce += loss_ce.item() * bs
            sum_pen += (pen.item() if pen is not None else 0.0) * bs
            n += bs
        tr_ce, tr_pen = sum_ce / n, sum_pen / n
        val_loss, val_acc, val_f1 = _val_pass(method, model, loaders["val"], num_classes)
        rec = {"epoch": epoch, "train_loss": tr_ce + tr_pen, "train_ce": tr_ce, "train_penalty": tr_pen,
               "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1, "sec": time.time() - ep0}
        history.append(rec)
        if sched is not None:
            sched.step(val_f1)
        extra = f"  [CE {tr_ce:.4f} + {method.name.upper()} penalty {tr_pen:.4f}]" if tr_pen > 0 else ""
        print(f"Epoch [{epoch}/{cfg['EPOCHS']}]  Train Loss: {rec['train_loss']:.4f}  Val Loss: {val_loss:.4f}  "
              f"Val Acc: {val_acc:.2f}%  Val Macro-F1: {val_f1:.2f}%{extra}")
        print(f"Epoch time: {rec['sec']:.2f} sec    GPU Peak Memory: {_peak_mb():.2f} MB")
        # Model selection on validation macro-F1 only; the test split is never used for training decisions.
        if val_f1 > best_f1:
            print(f"Validation Macro-F1 improved {max(best_f1, 0):.2f}% -> {val_f1:.2f}%")
            best_f1, best_acc, best_epoch, patience = val_f1, val_acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print("Saved best model (in memory) based on Macro-F1.")
        else:
            patience += 1
            print(f"No improvement ({patience}/{cfg['PATIENCE']})")
            if patience >= cfg["PATIENCE"]:
                print(f"\nEarly stopping triggered at epoch {epoch} "
                      f"(no Val Macro-F1 improvement in {cfg['PATIENCE']} epochs).")
                break
        # Periodic resume checkpoint (every RESUME_MIN minutes).
        if resume_path and time.time() - last_save >= every:
            sys.stdout.flush()                               # log lines of this epoch reach log.txt first
            _save(epoch, False)
            last_save = time.time()
            print(f" [RESUME] state saved after epoch {epoch}")
        sys.stdout.flush()
    # Continue with the best epoch's weights.
    model.load_state_dict(best_state)
    _save(len(history) and history[-1]["epoch"], True)
    return {"best_epoch": best_epoch, "best_val_f1": best_f1, "best_val_acc": best_acc,
            "epochs_run": len(history), "train_time_sec": time.time() - t_start, "history": history}


# ==========================================================
# 10. PRINTING EVALUATION AND FINAL CL RESULTS
# ==========================================================
PRINT_METRICS = [("precision_macro", "Precision Macro"), ("recall_macro", "Recall Macro"),
                 ("accuracy", "Accuracy"), ("f1_macro", "Macro F1")]


def print_domain_block(name, m, t, seen):
    tag = "" if seen else "  [not trained on yet: zero-shot]"
    print(f"\n===================== Testing {name} (checkpoint after Task {t}){tag} =====================")
    for k, lab in PRINT_METRICS:
        print(f" {lab} on {name}: {m[k]:.2f}%")
    print(f" Inference time on {name}: {m['inference_time_sec']:.2f} sec")
    if seen:
        print(f"\n Classification report:\n{m['report_str']}")


def print_final_results(summary):
    names = summary["domain_names"]
    T = len(names)
    R = summary["matrix"]["test"]
    cl = summary["cl"]["test"]
    print("\n===================== CONTINUAL LEARNING RESULTS (test set) =====================")
    print(" Task i = i-th domain of this order: " + " -> ".join(f"T{i + 1} {n}" for i, n in enumerate(names)))
    for k, lab in PRINT_METRICS:
        print()
        for i in range(T):
            print(f"{'Task ' + str(i + 1) + ' ' + lab:<26}: {R[k][T - 1][i]:.2f}%")
        print(f"{'Average ' + lab:<26}: {cl[k]['average']:.2f}%")
    print()
    for k, lab in [("precision_weighted", "Precision Weighted"), ("recall_weighted", "Recall Weighted"),
                   ("f1_weighted", "F1 Weighted")]:
        print(f"{'Average ' + lab:<26}: {cl[k]['average']:.2f}%")
    print("\n Paper-style Output:")
    print(f"Precision Macro (%) {cl['precision_macro']['average']:.2f}")
    print(f"Recall Macro (%)    {cl['recall_macro']['average']:.2f}")
    print(f"ACC (%)             {cl['accuracy']['average']:.2f}")
    print(f"Macro-F1 (%)        {cl['f1_macro']['average']:.2f}")
    print(f"Forgetting ACC (%)  {cl['accuracy']['forgetting']:.2f}")
    print(f"Forgetting F1 (%)   {cl['f1_macro']['forgetting']:.2f}")
    print(f"BWT ACC (%)         {cl['accuracy']['bwt']:.2f}")
    print("\n Forgetting = max over checkpoints k in [i, T-1] of R[k,i] - R[T,i]  (positive = forgot)")
    print(" BWT        = R[T,i] - R[i,i]                                        (negative = forgot)")
    for i in range(T - 1):
        print()
        for k, lab in PRINT_METRICS:
            print(f" {'Forgetting (' + lab + ', Task ' + str(i + 1) + ')':<38}= {cl[k]['forgetting_per_domain'][i]:6.2f}%")
        for k, lab in [("accuracy", "Accuracy"), ("f1_macro", "Macro F1")]:
            print(f" {'BWT (' + lab + ', Task ' + str(i + 1) + ')':<38}= {cl[k]['bwt_per_domain'][i]:6.2f}%")
    print("\n Average over tasks 1..T-1:")
    for k, lab in PRINT_METRICS:
        print(f" Forgetting {lab:<16}: {cl[k]['forgetting']:6.2f}%")
    print(f" BWT Accuracy               : {cl['accuracy']['bwt']:6.2f}%")
    print(f" BWT Macro F1               : {cl['f1_macro']['bwt']:6.2f}%")
    e = summary["efficiency"]
    print("\n Efficiency:")
    print(f" Total Params      : {e['params']:,}")
    print(f" GFLOPs            : {e['gflops']:.2f}" if e["gflops"] is not None else " GFLOPs            : n/a")
    print(f" Total train time  : {datetime.timedelta(seconds=int(e['train_time_sec']))}")
    print(f" Peak GPU Memory   : {e['peak_gpu_mem_mb'] or 0:.2f} MB")
    print(f" Inference         : {e['inference_ms_per_image']:.3f} ms/image")
    print("==========================================================================")


# ==========================================================
# 11. FULL SEQUENCE (all tasks of one case/order/seed)
# ==========================================================
def env_info():
    """Software/hardware of this run -- methods may run in different conda envs or servers."""
    import platform
    import torchvision
    return {"host": platform.node(), "python": platform.python_version(),
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def run_dirs(method_tag, cfg):
    sub = os.path.join(method_tag, cfg["BACKBONE"], cfg["CASE"], f"o{cfg['ORDER']}", f"s{cfg['SEED']}")
    return os.path.join(RESULTS_ROOT, sub), os.path.join(CKPT_ROOT, sub)


def _method_tag(method, cfg):
    return method.name + (f"_{cfg['TAG']}" if cfg.get("TAG") else "")


class _Run:
    """Everything one sequence needs (shared by training and test-from-checkpoint)."""

    def __init__(self, method, cfg):
        cfg = apply_recipe(cfg)
        self.method, self.cfg = method, cfg
        self.tag = _method_tag(method, cfg)
        self.res_dir, self.ckpt_dir = run_dirs(self.tag, cfg)
        self.case, self.order, self.seed, self.backbone = cfg["CASE"], cfg["ORDER"], cfg["SEED"], cfg["BACKBONE"]
        if self.order not in get_orders(self.case):
            raise SystemExit(f"ORDER={self.order} invalid for CASE={self.case} (use {get_orders(self.case)})")
        self.domains = get_order(self.case, self.order)
        self.names = [DOMAINS[d]["name"] for d in self.domains]
        self.classes = get_global_classes(self.case)
        self.C = len(self.classes)
        self.c2i = {c: i for i, c in enumerate(self.classes)}
        self.T = len(self.domains)
        self.summary_path = os.path.join(self.res_dir, "summary.json")
        self.train_info_path = os.path.join(self.res_dir, "train_info.json")
        for sub in ("", "preds", "figs"):
            os.makedirs(os.path.join(self.res_dir, sub), exist_ok=True)

    def header(self, title):
        cfg = self.cfg
        print(f"===== START: {datetime.datetime.now().isoformat(timespec='seconds')} =====")
        print(f"==================== {self.tag.upper()} | {title} ====================")
        print(f" Backbone        : {backbone_name(self.backbone)}")
        print(f" Case            : {self.case}   Order {self.order}: " + " -> ".join(self.names))
        print(f" Seed            : {self.seed}")
        print(f" Device          : {DEVICE}")
        print(f" Global classes  : {self.classes}  (NUM_CLASSES={self.C})")
        print(f" LR={cfg['LR']}  EPOCHS={cfg['EPOCHS']}  BATCH={cfg['BATCH']}  PATIENCE={cfg['PATIENCE']}")
        print(f" Method HP       : {self.method.hparams()}")
        if cfg.get("RECIPE", "standard") != "standard":
            print(f" Recipe          : {cfg['RECIPE']} [{cfg.get('RECIPE_SOURCE', 'method defaults')}]  "
                  f"SAMPLER={cfg.get('SAMPLER', 'none')} AUG={cfg['AUG']} OPT={cfg['OPT']} "
                  f"WD={cfg['WD']} SCHED={cfg['SCHED']} CLIP={cfg['CLIP']} LS={cfg['LS']} CW={cfg['CW']} "
                  f"CW_MODE={cfg.get('CW_MODE')}")
        else:
            print(" Recipe          : standard (Adam, plain CE, no augmentation)")
        print("=================================================================")
        set_seed(self.seed)
        self.loaders = {d: make_loaders(d, self.seed, self.backbone, self.c2i, self.cfg["BATCH"],
                                        aug=cfg.get("AUG", False), sampler=cfg.get("SAMPLER", "none"))
                        for d in self.domains}
        for d in self.domains:
            print(f" Split {d:<9} {self.loaders[d]['counts']}  (hash {self.loaders[d]['split_hash'][:10]})")
        self.model = build_model(self.backbone, self.C, cfg.get("PRETRAINED", True)).to(DEVICE)
        self.n_params, self.gflops = model_stats(self.model)
        self.R = {s: {m: [[None] * self.T for _ in range(self.T)] for m in METRICS} for s in ("val", "test")}
        self.final_test, self.infer_time, self.infer_n = {}, 0.0, 0

    def task_ckpt(self, t):
        return os.path.join(self.ckpt_dir, f"task{t + 1}.pth")

    # ---- evaluation of the model after task t on ALL domains -> row t of R ----
    def evaluate(self, t):
        method, model, C, classes = self.method, self.model, self.C, self.classes
        print(f"\n[Task {t + 1}/{self.T}] Evaluating checkpoint after Task {t + 1} on all domains (test set) ...")
        for j, dj in enumerate(self.domains):
            yv, pv, _, _ = predict(method, model, self.loaders[dj]["val"])
            mv = compute_metrics(yv, pv, C, classes)
            yt, yp, pr, el = predict(method, model, self.loaders[dj]["test"])
            m = compute_metrics(yt, yp, C, classes)
            m["inference_time_sec"] = el
            for k in METRICS:
                self.R["val"][k][t][j] = mv[k]
                self.R["test"][k][t][j] = m[k]
            # Test predictions and probabilities of every (checkpoint, domain) pair, for paired significance tests.
            np.savez_compressed(os.path.join(self.res_dir, "preds", f"t{t + 1}_{dj}.npz"),
                                y_true=yt.astype(np.int16), y_pred=yp.astype(np.int16),
                                probs=pr.astype(np.float16))
            self.infer_time += el
            self.infer_n += len(yt)
            seen = j <= t
            print_domain_block(self.names[j], m, t + 1, seen)
            if seen:
                cm_path = os.path.join(self.res_dir, "figs", f"confmat_t{t + 1}_{_safe(dj)}.png")
                save_confusion_matrix(m["confusion_matrix"], classes, cm_path,
                                      f"{self.names[j]} (after Task {t + 1})")
                print(f" Saved {cm_path}")
            if t == self.T - 1:
                self.final_test[dj] = {k: v for k, v in m.items() if k != "report_str"}
        sys.stdout.flush()

    def finish(self, per_task, peak_all, evaluated_from):
        summary = {
            "method": self.method.name, "method_tag": self.tag, "backbone": self.backbone,
            "case": self.case, "order": self.order, "seed": self.seed,
            "domains": self.domains, "domain_names": self.names,
            "classes": self.classes, "config": self.cfg, "hparams": self.method.hparams(),
            "split_hash": {d: self.loaders[d]["split_hash"] for d in self.domains},
            "split_counts": {d: self.loaders[d]["counts"] for d in self.domains},
            "matrix": self.R,
            "final_test": self.final_test,
            "cl": {s: {k: cl_metrics(self.R[s][k]) for k in METRICS} for s in ("val", "test")},
            "efficiency": {
                "params": self.n_params, "gflops": self.gflops,
                "train_time_sec": sum(p["train_time_sec"] for p in per_task),
                "peak_gpu_mem_mb": peak_all if torch.cuda.is_available() else None,
                "inference_ms_per_image": 1000.0 * self.infer_time / max(self.infer_n, 1),
            },
            "tasks": per_task,
            "evaluated_from": evaluated_from,
            "env": env_info(),
            "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        print_final_results(summary)
        tmp = self.summary_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(summary, fh, indent=1)
        # Atomic write: summary.json exists only for finished runs (aggregate_results.py relies on it).
        os.replace(tmp, self.summary_path)      # atomic: summary exists only if the run finished
        print(f"\nSaved detailed continual learning metrics to: {self.summary_path}")
        print(f"===== DONE: {datetime.datetime.now().isoformat(timespec='seconds')} =====")
        return summary


def _with_log(run, fname, fn, mode="w"):
    log_fh = open(os.path.join(run.res_dir, fname), mode)
    old_stdout = sys.stdout
    sys.stdout = _Tee(old_stdout, log_fh)
    try:
        return fn()
    finally:
        sys.stdout = old_stdout
        log_fh.close()


def run_sequence(method, cfg):
    """Train all tasks of one (case, order, seed).
       EVAL=1 (default): evaluate after every task in the same process -> summary.json
       EVAL=0          : only train (+ save task checkpoints); run test.py afterwards
       SAVE_TASK_CKPT=1: keep the model after EVERY task (needed by test.py)"""
    run = _Run(method, cfg)
    do_eval = cfg.get("EVAL", True)
    if os.path.exists(run.summary_path):
        print(f"[SKIP] already done: {run.summary_path}")
        return json.load(open(run.summary_path))
    if not do_eval and os.path.exists(run.train_info_path) and json.load(open(run.train_info_path)).get("complete"):
        print(f"[SKIP] already trained (run test.py next): {run.train_info_path}")
        return None
    # Resume is active only when checkpoints are saved (it is off for Optuna trials, SAVE_CKPT=0).
    resuming = cfg.get("RESUME", True) and cfg.get("SAVE_CKPT", True) and (os.path.exists(os.path.join(run.ckpt_dir, "resume_seq.pt")) or
                                            os.path.exists(os.path.join(run.ckpt_dir, "resume_task.pt")))
    if resuming:
        with open(os.path.join(run.res_dir, "log.txt"), "a") as fh:
            fh.write(f"\n\n########## RESUMED {datetime.datetime.now().isoformat(timespec='seconds')} ##########\n")
    return _with_log(run, "log.txt", lambda: _train_sequence(run, do_eval), mode="a" if resuming else "w")


def _train_sequence(run, do_eval):
    """All tasks of one block, in order; continues from resume_seq.pt / resume_task.pt if present."""
    method, cfg = run.method, run.cfg
    run.header("TRAINING" if not do_eval else "TRAINING + EVALUATION")
    model, T = run.model, run.T
    method.setup(run.domains, run.loaders, run.classes, run.res_dir)
    per_task, peak_all = [], 0.0
    save_task = cfg.get("SAVE_TASK_CKPT", False) and cfg.get("SAVE_CKPT", True)
    use_resume = bool(cfg.get("RESUME", True)) and bool(cfg.get("SAVE_CKPT", True))   # off for Optuna trials
    seq_path = os.path.join(run.ckpt_dir, "resume_seq.pt")
    task_path = os.path.join(run.ckpt_dir, "resume_task.pt")
    sig = _resume_sig(cfg, method)
    if save_task or use_resume:
        os.makedirs(run.ckpt_dir, exist_ok=True)
    t_first = 0
    if use_resume and os.path.exists(seq_path):
        ck = torch.load(seq_path, map_location=DEVICE, weights_only=False)
        if ck.get("sig") != sig:
            raise SystemExit(f"{seq_path} was written with another configuration:\n  {ck.get('sig')}\n  now {sig}\n"
                             f"Delete {run.ckpt_dir}/resume_*.pt (or RESUME=0) to start the sequence again.")
        model.load_state_dict(ck["model"])
        for k, v in ck["method"].items():
            setattr(method, k, v)
        per_task, peak_all, run.R = ck["per_task"], ck["peak_all"], ck["R"]
        run.final_test, run.infer_time, run.infer_n = ck["final_test"], ck["infer_time"], ck["infer_n"]
        _set_rng_state(ck["rng"])
        for d, st in ck.get("gens", {}).items():
            g = _loader_gen(run.loaders[d]["train"])
            if g is not None and st is not None:
                g.set_state(_cpu_byte(st))
        t_first = ck["t_done"] + 1
        print(f"\n [RESUME] tasks 1..{t_first} already finished -> continuing with task {t_first + 1}/{T}")
    if use_resume and t_first == 0 and not os.path.exists(seq_path) and os.path.exists(task_path):
        print("\n [RESUME] continuing inside task 1")

    for t, dom in enumerate(run.domains):
        if t < t_first:
            continue
        print(f"\n[Task {t + 1}/{T}] Training on {run.names[t]} ...")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        # 1) method preparation for task t (e.g. freezing, new prompts / heads)
        method.begin_task(model, t, dom, run.loaders[dom])
        # 2) training on the new domain
        info = train_task(method, model, run.loaders[dom], cfg, run.C,
                          resume_path=task_path if use_resume else None, resume_sig={**sig, "task": t})
        save_curves(info["history"], info["best_epoch"],
                    f"{run.tag} {run.backbone} | {run.case} o{run.order} s{run.seed} | Task {t + 1} - {run.names[t]}",
                    os.path.join(run.res_dir, "figs", f"task{t + 1}_{dom}"))
        # 3) optional extra phase (e.g. PackNet prune + retrain, DUCT merging, GC2 stage 2)
        post = method.post_train(model, t, dom, run.loaders[dom], cfg, run.C, is_last=(t == T - 1))
        if post:
            info["post_train"] = post
            info["train_time_sec"] += post.get("train_time_sec", 0.0)
        # 4) consolidation after the task (e.g. Fisher + tau for DyWM, anchors for EWC)
        method.end_task(model, t, dom, run.loaders[dom], is_last=(t == T - 1))
        peak = _peak_mb()
        peak_all = max(peak_all, peak)
        info.update({"task": t + 1, "domain": dom, "peak_gpu_mem_mb": peak})
        per_task.append(info)
        print("\n===================== TRAINING COMPLETE =====================")
        print(f" Backbone          : {backbone_name(run.backbone)} ({run.tag})")
        print(f" Case              : {run.case} (order {run.order}, seed {run.seed})")
        print(f" Task              : {t + 1} - {run.names[t]}")
        print(f" Finished at       : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f" Total time        : {datetime.timedelta(seconds=int(info['train_time_sec']))}")
        print(f" Peak GPU Memory   : {peak:.2f} MB")
        print(f" Total Params      : {run.n_params:,}")
        print(f" GFLOPs            : {run.gflops:.2f}" if run.gflops is not None else " GFLOPs            : n/a")
        print(f" Best epoch        : {info['best_epoch']} / {info['epochs_run']} run")
        print(f" Best Val Accuracy : {info['best_val_acc']:.2f}%")
        print(f" Best Val Macro-F1 : {info['best_val_f1']:.2f}%")
        print("============================================================")
        if save_task:
            torch.save(model.state_dict(), run.task_ckpt(t))
            print(f" Saved checkpoint after Task {t + 1}: {run.task_ckpt(t)}")
        with open(run.train_info_path, "w") as fh:          # progressive: test.py reads train time from here
            json.dump({"tasks": per_task, "peak_gpu_mem_mb": peak_all, "complete": t == T - 1,
                       "config": cfg, "hparams": method.hparams(), "env": env_info()}, fh, indent=1)
        # 5) evaluation of this checkpoint on ALL domains (fills row t of R)
        if do_eval:
            run.evaluate(t)
        if use_resume:
            # Task-level resume point: everything needed to start the next task after a kill.
            _atomic_save({"sig": sig, "t_done": t, "model": model.state_dict(), "method": _method_state(method),
                          "per_task": per_task, "peak_all": peak_all, "R": run.R, "final_test": run.final_test,
                          "infer_time": run.infer_time, "infer_n": run.infer_n, "rng": _rng_state(),
                          "gens": {d: (None if _loader_gen(run.loaders[d]["train"]) is None
                                       else _loader_gen(run.loaders[d]["train"]).get_state())
                                   for d in run.domains}}, seq_path)
            if os.path.exists(task_path):
                os.remove(task_path)
            print(f" [RESUME] sequence state saved after task {t + 1}")

    if cfg.get("SAVE_CKPT", True):
        os.makedirs(run.ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(run.ckpt_dir, "final.pth"))
    if not do_eval:
        _clear_resume(run)
        print(f"\nTraining finished. Evaluate with:  python test.py METHOD={run.tag} BACKBONE={run.backbone} "
              f"CASE={run.case} ORDER={run.order} SEED={run.seed}")
        print(f"===== DONE: {datetime.datetime.now().isoformat(timespec='seconds')} =====")
        return None
    summary = run.finish(per_task, peak_all, evaluated_from="in-process after every task")
    _clear_resume(run)
    return summary


def _clear_resume(run):
    for f in ("resume_seq.pt", "resume_task.pt"):
        p = os.path.join(run.ckpt_dir, f)
        if os.path.exists(p):
            os.remove(p)


# Test-only path (test.py): rebuild R from the saved task checkpoints.
def evaluate_sequence(method, cfg, overwrite=False):
    """Test only: rebuild R[t][j] from the saved task checkpoints (saved_models/.../task{t}.pth).
    Training statistics (time, best epochs) are read from results/.../train_info.json."""
    run = _Run(method, cfg)
    if os.path.exists(run.summary_path) and not overwrite:
        print(f"[SKIP] summary exists (use OVERWRITE=1 to re-evaluate): {run.summary_path}")
        return json.load(open(run.summary_path))
    missing = [run.task_ckpt(t) for t in range(run.T) if not os.path.exists(run.task_ckpt(t))]
    if missing:
        raise SystemExit("Missing task checkpoints (train with SAVE_TASK_CKPT=1):\n  " + "\n  ".join(missing))
    info = json.load(open(run.train_info_path)) if os.path.exists(run.train_info_path) else {}
    if info.get("hparams") and not method.hparams():
        method.hparams = lambda: info["hparams"]
    if not info.get("complete"):
        print("[WARN] train_info.json missing or incomplete -> training time / best epochs not reported")

    def _go():
        run.header("TEST FROM CHECKPOINTS")
        for t in range(run.T):
            state = torch.load(run.task_ckpt(t), map_location=DEVICE)
            run.model.load_state_dict(state, strict=True)
            print(f"\n Loaded {run.task_ckpt(t)}")
            run.evaluate(t)
        per_task = info.get("tasks", [{"train_time_sec": 0.0} for _ in range(run.T)])
        return run.finish(per_task, info.get("peak_gpu_mem_mb", 0.0), evaluated_from="task checkpoints (test.py)")

    return _with_log(run, "log_test.txt", _go)
