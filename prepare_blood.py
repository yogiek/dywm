"""
prepare_blood.py -- build the 3 BLOOD domains (5 white-blood-cell classes) for domain-incremental learning:
    pbci   <- PBCI-DS / PBC (Acevedo et al., Barcelona) : erythroblast, platelet and ig are dropped
    matek  <- Matek-19 / AML-Cytomorphology_LMU         : folder codes mapped to the 5 classes
    raabin <- Raabin-WBC (Train + TestA, WITHOUT Test-B)

Output: <OUT_ROOT>/{pbci,matek,raabin}/{basophil,eosinophil,lymphocyte,monocyte,neutrophil}/
(folder names = common.DOMAINS[...]["dir"]; OUT_ROOT should be the DIL_DATA_ROOT used for training)

Usage:
    python prepare_blood.py                # dry run: only prints the number of images per class
    python prepare_blood.py --copy         # copies the files

Set the SRC_* paths below to the location of the original datasets. Console messages are in Indonesian.
"""
import os
import sys
import shutil
from collections import Counter

# ---------------------------------------------------------------
# SOURCE PATHS (adapt to your machine)
# ---------------------------------------------------------------
SRC_PBC    = "../dataset/DIL/blood"                       # original PBC dataset (all its class folders)
SRC_MATEK  = "../dataset/raw/AML-Cytomorphology_LMU"       # folder with BAS, EOS, LYT, ...
SRC_RAABIN = "../dataset/raw/Raabin-WBC"                   # folder with Train, TestA, Test-B
OUT_ROOT   = "../dataset/DIL"

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
TARGET_CLASSES = ["basophil", "eosinophil", "lymphocyte", "monocyte", "neutrophil"]

# ---------------------------------------------------------------
# SOURCE FOLDER NAME -> TARGET CLASS (None = dropped)
# ---------------------------------------------------------------
PBC_MAP = {
    "basophil": "basophil", "eosinophil": "eosinophil", "lymphocyte": "lymphocyte",
    "monocyte": "monocyte", "neutrophil": "neutrophil",
    "erythroblast": None, "platelet": None, "ig": None,
}

# Matek-19 codes -- check against abbreviations.txt of the dataset
MATEK_MAP = {
    "BAS": "basophil",
    "EOS": "eosinophil",
    "LYT": "lymphocyte",      # typical lymphocyte
    "LYA": None,              # atypical lymphocyte -> dropped
    "MON": "monocyte",
    "NGS": "neutrophil",      # segmented neutrophil
    "NGB": "neutrophil",      # band neutrophil
    # all other codes (blasts, promyelocytes, myelocytes, erythroblasts, smudge cells, ...) are dropped
    "EBO": None, "KSC": None, "MMZ": None, "MOB": None, "MYB": None,
    "MYO": None, "PMB": None, "PMO": None,
}

RAABIN_MAP = {
    "Basophil": "basophil", "Eosinophil": "eosinophil", "Lymphocyte": "lymphocyte",
    "Monocyte": "monocyte", "Neutrophil": "neutrophil",
}
RAABIN_SPLITS = ["Train", "TestA"]   # Test-B deliberately NOT used


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def collect(src_root, mapping, subdirs=(None,)):
    """Return [(source path, target class, target file name)] and the set of folders missing from the mapping."""
    jobs, unknown = [], set()
    for sub in subdirs:
        base = os.path.join(src_root, sub) if sub else src_root
        if not os.path.isdir(base):
            print(f"[ERROR] Folder tidak ditemukan: {base}")
            sys.exit(1)
        for cls in sorted(os.listdir(base)):
            cdir = os.path.join(base, cls)
            if not os.path.isdir(cdir):
                continue
            if cls not in mapping:
                unknown.add(cls)
                continue
            tgt = mapping[cls]
            if tgt is None:
                continue
            prefix = f"{sub}_" if sub else ""            # Raabin: split name in the file name avoids clashes
            for f in list_images(cdir):
                jobs.append((os.path.join(cdir, f), tgt, prefix + f))
    return jobs, unknown


def run_domain(name, jobs, unknown, do_copy):
    print(f"\n=== {name} ===")
    if unknown:
        print(f"[WARN] Folder tidak ada di mapping (dilewati, mohon dicek): {sorted(unknown)}")
    cnt = Counter(t for _, t, _ in jobs)
    for c in TARGET_CLASSES:
        print(f"  {c:<11}: {cnt.get(c, 0):>6}")
    print(f"  {'TOTAL':<11}: {sum(cnt.values()):>6}")

    # two source files must never get the same target name
    dst_names = Counter((t, n) for _, t, n in jobs)
    dup = [k for k, v in dst_names.items() if v > 1]
    if dup:
        print(f"[ERROR] {len(dup)} nama file tujuan bentrok, contoh: {dup[:3]}")
        sys.exit(1)

    if not do_copy:
        return
    out_dir = os.path.join(OUT_ROOT, name)
    # never mix with an existing folder
    if os.path.exists(out_dir):
        print(f"[ERROR] {out_dir} sudah ada. Hapus/ganti nama dulu agar tidak tercampur.")
        sys.exit(1)
    for c in TARGET_CLASSES:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
    for src, tgt, fname in jobs:
        shutil.copy2(src, os.path.join(out_dir, tgt, fname))
    print(f"  -> disalin ke {out_dir}")


def main():
    do_copy = "--copy" in sys.argv
    print("MODE:", "COPY" if do_copy else "DRY-RUN (tidak ada file disalin)")

    run_domain("pbci",   *collect(SRC_PBC, PBC_MAP), do_copy)
    run_domain("matek",  *collect(SRC_MATEK, MATEK_MAP), do_copy)
    run_domain("raabin", *collect(SRC_RAABIN, RAABIN_MAP, subdirs=RAABIN_SPLITS), do_copy)

    print("\nSelesai. Split 60/20/20 per seed dibuat oleh make_splits.py (splits/<domain>_s<seed>.json).")


if __name__ == "__main__":
    main()
