"""
extract_isic2019.py -- build a single-source skin domain (MSK or BCN) from the ISIC 2019 training set.

ISIC 2019 training (25,331 dermoscopic images) = HAM10000 (Vienna/Queensland)
+ BCN_20000 (Barcelona) + MSK (Memorial Sloan Kettering, New York).
Source is taken from `lesion_id` in ISIC_2019_Training_Metadata.csv:
    HAM_xxxxx -> HAM,  BCN_xxxxx -> BCN,  MSK*_xxxxx -> MSK,
    empty lesion_id -> MSK (these are MSK images without a lesion id; checked
    below: they must not be HAM10000 images).

Needed files (https://challenge.isic-archive.com/data/#2019, "Training Data"):
    ISIC_2019_Training_Input/            (images)
    ISIC_2019_Training_GroundTruth.csv
    ISIC_2019_Training_Metadata.csv

Usage:
    python extract_isic2019.py ISIC_DIR=/path/to/isic2019                  # dry-run: counts only
    python extract_isic2019.py ISIC_DIR=/path/to/isic2019 SOURCE=MSK COPY=1
    python extract_isic2019.py ISIC_DIR=/path/to/isic2019 SOURCE=BCN COPY=1 OUT=bcn

Output: $DIL_DATA_ROOT/<out>/{bcc,df,mel,nv}/  +  $DIL_DATA_ROOT/<out>_metadata.csv (image, lesion_id).
Note: the final study uses only HAM10000 and Derm7pt for the skin case (common.CASES); an MSK / BCN domain
built here is not used. To use it, add the domain to common.DOMAINS / CASES and its metadata file to
common.GROUP_METADATA (split by lesion).
"""
import os
import sys
import csv
import shutil
from collections import Counter, defaultdict
import common as C

CLASS_MAP = {"MEL": "mel", "NV": "nv", "BCC": "bcc", "DF": "df"}   # others dropped
DX_COLS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]


# Source dataset from the lesion id prefix (HAM / BCN / MSK).
def source_of(lesion_id):
    if not lesion_id:
        return "MSK"
    p = lesion_id.split("_")[0].upper()
    if p.startswith("MSK"):
        return "MSK"
    if p in ("HAM", "BCN"):
        return p
    return "OTHER"


def main():
    args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    isic = args.get("ISIC_DIR")
    if not isic:
        raise SystemExit(__doc__)
    src_sel = args.get("SOURCE", "MSK").upper()
    out = args.get("OUT", src_sel.lower())
    do_copy = args.get("COPY", "0") == "1"

    gt = {}
    with open(os.path.join(isic, "ISIC_2019_Training_GroundTruth.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            # one-hot ground truth -> diagnosis code
            dx = [c for c in DX_COLS if float(r[c]) == 1.0]
            gt[r["image"]] = dx[0] if dx else None
    meta = {}
    with open(os.path.join(isic, "ISIC_2019_Training_Metadata.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            meta[r["image"]] = (r.get("lesion_id") or "").strip()

    img_dir = os.path.join(isic, "ISIC_2019_Training_Input")
    files = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir) if f.lower().endswith(C.IMG_EXT)}

    # sanity: images without lesion_id must not be HAM10000 images
    ham_ids = set()
    ham_meta = os.path.join(C.DATA_ROOT, "HAM10000_metadata.csv")
    if os.path.exists(ham_meta):
        with open(ham_meta, newline="") as fh:
            ham_ids = {r["image_id"].strip() for r in csv.DictReader(fh)}

    table = defaultdict(Counter)
    no_lesion = 0
    clash = 0
    for img, dx in gt.items():
        lid = meta.get(img, "")
        s = source_of(lid)
        if not lid:
            no_lesion += 1
            if img.replace("_downsampled", "") in ham_ids:
                clash += 1
        table[s][dx] += 1
    print(f"ISIC 2019 training: {len(gt)} images, {len(files)} image files found")
    print(f"Images without lesion_id (assigned to MSK): {no_lesion}; of these in HAM10000: {clash}")
    print(f"\n{'source':<8}" + "".join(f"{c:>7}" for c in DX_COLS) + f"{'total':>8}")
    for s in sorted(table):
        print(f"{s:<8}" + "".join(f"{table[s][c]:>7}" for c in DX_COLS) + f"{sum(table[s].values()):>8}")
    if clash:
        print("[WARN] some lesion-less images are HAM10000 images -> source rule unreliable, check!")

    # images of the chosen source with one of the 4 classes; lesion id (or the image id) as group
    sel = [(img, CLASS_MAP[dx], meta.get(img, "") or img) for img, dx in gt.items()
           if source_of(meta.get(img, "")) == src_sel and dx in CLASS_MAP]
    cnt = Counter(c for _, c, _ in sel)
    print(f"\nSelected {src_sel} -> '{out}': {dict(sorted(cnt.items()))}, total {len(sel)}, "
          f"lesions {len({l for _, _, l in sel})}")
    missing = [img for img, _, _ in sel if img not in files]
    if missing:
        raise SystemExit(f"{len(missing)} selected images not found in {img_dir}, e.g. {missing[:3]}")
    if not do_copy:
        print("Dry-run only. Add COPY=1 to create the domain folder.")
        return

    out_dir = os.path.join(C.DATA_ROOT, out)
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} already exists -- rename/remove the old folder first.")
    for c in sorted(set(CLASS_MAP.values())):
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
    for img, c, _ in sel:
        shutil.copy2(os.path.join(img_dir, files[img]), os.path.join(out_dir, c, files[img]))
    meta_out = os.path.join(C.DATA_ROOT, f"{out}_metadata.csv")
    with open(meta_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "lesion_id"])
        for img, _, lid in sel:
            w.writerow([img, lid])
    print(f"Copied {len(sel)} images to {out_dir}\nWrote {meta_out}")


if __name__ == "__main__":
    main()
