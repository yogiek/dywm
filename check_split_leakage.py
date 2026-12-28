"""
check_split_leakage.py -- leakage checker + group-aware (patient/lesion-level) splitter for the DIL
datasets of this study (standalone; does not import common.py).

MODE=check  -- scan an existing <split_dir>/{train,val,test}/<class>/ tree
    * exact duplicates across splits (identical file bytes, MD5)
    * near-duplicates across splits (same image resized/re-encoded, via an
      8x8 average-hash; Hamming distance <= NEAR_DIST, default 0 = identical hash)
    * per-split / per-class counts
  Example:
    python check_split_leakage.py MODE=check SPLIT=../dataset/DIL/ham10000_split

MODE=cross  -- duplicates BETWEEN two different datasets/domains (e.g. is
    BUS-WHU partly the same images as BUSI?). In domain-incremental learning,
    shared images make two "domains" overlap and hide forgetting.
  Example:
    python check_split_leakage.py MODE=cross A=../dataset/DIL/busi B=../dataset/DIL/busiwhu

MODE=group_split  -- build a NEW stratified split where all images of the
    same group (lesion / patient) land in the SAME split.
    Needs a CSV mapping image file name (without extension) to a group id.
    For HAM10000 use HAM10000_metadata.csv (IMG_COL=image_id GROUP_COL=lesion_id).
  Example:
    python check_split_leakage.py MODE=group_split \
        SOURCE=../dataset/DIL/ham10000 OUT=../dataset/DIL/ham10000_split_grouped \
        CSV=HAM10000_metadata.csv IMG_COL=image_id GROUP_COL=lesion_id \
        TRAIN=0.7 VAL=0.1 TEST=0.2
    Images whose name is NOT in the CSV (e.g. augmented copies stored in the
    source folder) are listed and EXCLUDED -- augmentation must happen only
    on the training split, at training time.
  Note: the training pipeline (common.py) already splits HAM10000 by lesion_id
  itself (splits/<domain>_s<seed>.json); this mode is a standalone tool for
  building and inspecting a grouped split as image folders.
"""

import os
import sys
import csv
import shutil
import hashlib
from collections import defaultdict

import numpy as np
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def parse_cli():
    out = {}
    for t in sys.argv[1:]:
        if "=" in t:
            k, v = t.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out


def list_images(root):
    """Yield (class_name, path) for root/<class>/<image>."""
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXT):
                yield cls, os.path.join(d, f)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# 8x8 average hash: identical for resized / re-encoded copies of the same image.
def ahash(path, size=8):
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32)
    bits = (a > a.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


# ----------------------------------------------------------------------
# MODE=check
# ----------------------------------------------------------------------

def check(split_dir, near_dist=0):
    splits = [s for s in ("train", "val", "test") if os.path.isdir(os.path.join(split_dir, s))]
    if not splits:
        raise SystemExit(f"No train/val/test folders under {split_dir}")

    exact = defaultdict(list)   # md5 -> [(split, cls, path)]
    near = defaultdict(list)    # ahash -> [(split, cls, path)]
    counts = defaultdict(lambda: defaultdict(int))
    for s in splits:
        for cls, p in list_images(os.path.join(split_dir, s)):
            counts[s][cls] += 1
            exact[md5(p)].append((s, cls, p))
            try:
                near[ahash(p)].append((s, cls, p))
            except Exception as e:  # unreadable image
                print(f"[WARN] cannot read {p}: {e}")

    print(f"\n=== Counts per split / class: {split_dir} ===")
    classes = sorted({c for s in counts for c in counts[s]})
    print(f"{'class':<28}" + "".join(f"{s:>8}" for s in splits))
    for c in classes:
        print(f"{c:<28}" + "".join(f"{counts[s].get(c, 0):>8}" for s in splits))
    print(f"{'TOTAL':<28}" + "".join(f"{sum(counts[s].values()):>8}" for s in splits))

    def report(groups, title):
        # the same image in more than one split = leakage
        cross = [g for g in groups.values() if len({x[0] for x in g}) > 1]
        within = [g for g in groups.values() if len(g) > 1 and len({x[0] for x in g}) == 1]
        label_conflict = [g for g in groups.values() if len({x[1] for x in g}) > 1]
        print(f"\n--- {title} ---")
        print(f"groups spanning >1 split (LEAKAGE)   : {len(cross)}")
        print(f"duplicate groups within one split    : {len(within)}")
        print(f"duplicate groups with different label: {len(label_conflict)}")
        for g in cross[:15]:
            print("   " + " | ".join(f"{s}/{c}/{os.path.basename(p)}" for s, c, p in g))
        if len(cross) > 15:
            print(f"   ... and {len(cross) - 15} more")
        return len(cross)

    n_exact = report(exact, "Exact duplicates (identical bytes)")
    if near_dist == 0:
        n_near = report(near, "Near duplicates (identical 8x8 average-hash: resized / re-encoded copies)")
    else:
        # brute-force Hamming search (fine for a few thousand images)
        items = [(h, x) for h, xs in near.items() for x in xs]
        pairs = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i][1][0] != items[j][1][0] and bin(items[i][0] ^ items[j][0]).count("1") <= near_dist:
                    pairs += 1
        print(f"\n--- Near duplicates (Hamming <= {near_dist}) across splits: {pairs} pairs ---")
        n_near = pairs

    print("\nVERDICT:", "LEAKAGE FOUND -- rebuild this split (see MODE=group_split)."
          if (n_exact or n_near) else "no cross-split duplicates detected.")
    print("Note: this cannot detect different images of the SAME lesion/patient. "
          "For HAM10000 (multiple images per lesion_id) use MODE=group_split.")


# ----------------------------------------------------------------------
# MODE=cross
# ----------------------------------------------------------------------

def _walk_any(root):
    """All images below root (any depth): works for source dirs and split dirs."""
    for dp, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                yield os.path.join(dp, f)


def cross(a_dir, b_dir):
    def index(root):
        ex, nr = defaultdict(list), defaultdict(list)
        n = 0
        for p in _walk_any(root):
            n += 1
            ex[md5(p)].append(p)
            try:
                nr[ahash(p)].append(p)
            except Exception as e:
                print(f"[WARN] cannot read {p}: {e}")
        return ex, nr, n

    ea, na, n_a = index(a_dir)
    eb, nb, n_b = index(b_dir)
    exact = set(ea) & set(eb)
    near = set(na) & set(nb)
    print(f"A = {a_dir}  ({n_a} images)")
    print(f"B = {b_dir}  ({n_b} images)")
    print(f"exact duplicates shared by A and B : {len(exact)}")
    print(f"near duplicates (same 8x8 aHash)   : {len(near)}")
    for h in list(near)[:15]:
        print(f"   {os.path.relpath(na[h][0], a_dir)}  <->  {os.path.relpath(nb[h][0], b_dir)}")
    print("Note: 8x8 aHash can give false positives on very uniform images; "
          "inspect the listed pairs visually before removing anything.")


# ----------------------------------------------------------------------
# MODE=group_split
# ----------------------------------------------------------------------

def group_split(source, out, csv_path, img_col, group_col, train, val, test, seed=42):
    from sklearn.model_selection import StratifiedGroupKFold

    if os.path.exists(out):
        raise SystemExit(f"{out} already exists -- choose a new OUT folder (never overwrite the old split).")
    assert abs(train + val + test - 1.0) < 1e-6, "TRAIN+VAL+TEST must sum to 1"

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        mapping = {row[img_col].strip(): row[group_col].strip() for row in csv.DictReader(f)}

    paths, labels, groups, unmatched = [], [], [], []
    for cls, p in list_images(source):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem in mapping:
            paths.append((cls, p))
            labels.append(cls)
            groups.append(mapping[stem])
        else:
            unmatched.append(p)

    print(f"Matched images : {len(paths)}  | groups: {len(set(groups))}")
    print(f"Unmatched (EXCLUDED, e.g. augmented copies): {len(unmatched)}")
    for p in unmatched[:10]:
        print(f"   {p}")
    if not paths:
        raise SystemExit("No image matched the CSV -- check IMG_COL / file names.")

    y = np.array(labels)
    g = np.array(groups)
    idx_all = np.arange(len(paths))

    # 1) test fold
    k_test = max(2, int(round(1.0 / test)))
    # 1) test fold, 2) val fold from the rest; groups never cross folds, classes stay stratified
    sgkf = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(idx_all, y, g))
    # 2) val fold from the rest
    val_frac_of_rest = val / (train + val)
    k_val = max(2, int(round(1.0 / val_frac_of_rest)))
    sgkf2 = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(sgkf2.split(rest_idx, y[rest_idx], g[rest_idx]))
    train_idx, val_idx = rest_idx[tr_rel], rest_idx[va_rel]

    # safety check: no group in two splits
    assert not (set(g[train_idx]) & set(g[test_idx])), "group leak train/test"
    assert not (set(g[train_idx]) & set(g[val_idx])), "group leak train/val"
    assert not (set(g[val_idx]) & set(g[test_idx])), "group leak val/test"

    for name, ids in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        for i in ids:
            cls, p = paths[i]
            d = os.path.join(out, name, cls)
            os.makedirs(d, exist_ok=True)
            shutil.copy(p, d)
        print(f"{name:<5}: {len(ids):>6} images, {len(set(g[ids])):>6} groups")
    print(f"\nGroup-level split written to {out}. Run MODE=check on it to confirm.")


if __name__ == "__main__":
    a = parse_cli()
    mode = a.get("MODE", "check").lower()
    if mode == "check":
        check(a["SPLIT"], near_dist=int(a.get("NEAR_DIST", 0)))
    elif mode == "cross":
        cross(a["A"], a["B"])
    elif mode == "group_split":
        group_split(a["SOURCE"], a["OUT"], a["CSV"],
                    a.get("IMG_COL", "image_id"), a.get("GROUP_COL", "lesion_id"),
                    float(a.get("TRAIN", 0.7)), float(a.get("VAL", 0.1)), float(a.get("TEST", 0.2)),
                    seed=int(a.get("SEED", 42)))
    else:
        raise SystemExit("MODE must be check, cross or group_split")
