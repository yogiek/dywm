"""
count_images.py -- number of images per class and domain (dataset description), READ-ONLY.

Run it from the folder that holds common.py and splits/ (the folder used for training), with the
same DIL_DATA_ROOT:
    python count_images.py
    python count_images.py SEEDS=0,1,2      (default: the seeds of common.SEEDS)

What is counted:
  1. Total images per class and domain, read directly from the dataset folders.
  2. Train/val/test counts per class from the manifests splits/<domain>_s<seed>.json
     (no manifest is created; a missing domain/seed manifest is only reported).
  3. Class shares of the training split and a minority flag (share < 1/K), used for the
     minority-class analysis.

Output (folder counts/):
  counts_per_class.csv   one row per (case, domain, class)
  split_per_seed.csv     one row per (case, domain, seed, class)
  tables.tex             one LaTeX table per case (rows = domains, columns = classes + total)
Console messages and the LaTeX tables are in Indonesian (as used in the dissertation).
"""
import os
import sys
import csv
import json

import common as C

OUT_DIR = "counts"


def parse_seeds():
    for tok in sys.argv[1:]:
        if tok.upper().startswith("SEEDS="):
            return [int(x) for x in tok.split("=", 1)[1].split(",") if x.strip()]
    return list(C.SEEDS)


# Read an existing split manifest; never create one (unlike common.get_split).
def read_manifest(domain, seed):
    path = os.path.join(C.SPLIT_DIR, f"{domain}_s{seed}.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def tex_escape(s):
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def main():
    seeds = parse_seeds()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows_cls, rows_split, tex = [], [], []
    print(f"DIL_DATA_ROOT = {C.DATA_ROOT}")
    print(f"SPLIT_DIR     = {C.SPLIT_DIR}   seeds = {seeds}\n")

    for case, domains in C.CASES.items():
        # global label space of the case = union of the classes of its domains (from the folders,
        # without creating manifests)
        per_dom = {}
        for d in domains:
            items = C.list_domain_files(d)
            cnt = {}
            for _, c in items:
                cnt[c] = cnt.get(c, 0) + 1
            per_dom[d] = cnt
        classes = sorted(set().union(*[set(v) for v in per_dom.values()]))
        K = len(classes)
        print(f"===== {case.upper()}  ({K} kelas: {', '.join(classes)}) =====")

        for d in domains:
            cnt = per_dom[d]
            total = sum(cnt.values())
            missing_cls = [c for c in classes if c not in cnt]
            man0 = read_manifest(d, seeds[0])
            tr0 = man0["counts"]["train"] if man0 else {}
            ntr0 = sum(tr0.values()) if tr0 else 0
            print(f"\n {C.DOMAINS[d]['name']}  [{d}]  total {total} citra"
                  + (f"   (kelas tidak ada: {missing_cls})" if missing_cls else ""))
            print(f"   {'kelas':<14}{'total':>7}{'%':>8}   train/val/test (seed {seeds[0]})   prop. latih  minoritas")
            for c in classes:
                n = cnt.get(c, 0)
                share_tr = (tr0.get(c, 0) / ntr0) if ntr0 else float("nan")
                # minority class: training share below the uniform share 1/K
                minority = (share_tr < 1.0 / K) if ntr0 else None
                if man0:
                    tvt = f"{man0['counts']['train'].get(c, 0):>5}/{man0['counts']['val'].get(c, 0):>4}/" \
                          f"{man0['counts']['test'].get(c, 0):>4}"
                else:
                    tvt = "   (manifest tidak ada)"
                print(f"   {c:<14}{n:>7}{100.0 * n / max(total, 1):>7.1f}%   {tvt:<24}"
                      f"{100.0 * share_tr:>9.1f}%   {'ya' if minority else ('-' if minority is None else 'tidak')}")
                rows_cls.append({"case": case, "domain": d, "domain_name": C.DOMAINS[d]["name"], "class": c,
                                 "n_total": n, "pct_total": round(100.0 * n / max(total, 1), 2),
                                 "train_share_seed%d" % seeds[0]: round(100.0 * share_tr, 2) if ntr0 else "",
                                 "minority_seed%d" % seeds[0]: ("" if minority is None else int(minority))})
            for s in seeds:
                man = read_manifest(d, s)
                if man is None:
                    print(f"   [INFO] manifest {d}_s{s}.json tidak ada (tidak dibuat oleh skrip ini)")
                    continue
                # warn if the dataset folder changed after the manifest was made
                if man.get("file_fingerprint") != C._sha1(C.list_domain_files(d)):
                    print(f"   [WARN] isi folder {d} berbeda dari saat manifest seed {s} dibuat")
                for c in classes:
                    rows_split.append({"case": case, "domain": d, "seed": s, "class": c,
                                       "train": man["counts"]["train"].get(c, 0),
                                       "val": man["counts"]["val"].get(c, 0),
                                       "test": man["counts"]["test"].get(c, 0),
                                       "split_hash": man.get("split_hash", "")[:10]})

        # LaTeX table per case: one row per domain
        cols = "|l|" + "r|" * (K + 1)
        head = " & ".join([r"\textbf{Domain}"] + [r"\textbf{\textit{%s}}" % tex_escape(c) for c in classes]
                          + [r"\textbf{Total}"])
        tex.append(f"% ---- {case} ----")
        tex.append(r"\begin{tabular}{" + cols + "}")
        tex.append(r"\hline")
        tex.append(head + r" \\ \hline")
        for d in domains:
            cnt = per_dom[d]
            vals = [f"{cnt.get(c, 0):,}".replace(",", ".") for c in classes]
            tot = f"{sum(cnt.values()):,}".replace(",", ".")
            tex.append(" & ".join([tex_escape(C.DOMAINS[d]["name"])] + vals + [tot]) + r" \\ \hline")
        tex.append(r"\end{tabular}")
        tex.append("")
        print()

    def write_csv(path, rows):
        if not rows:
            return
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(os.path.join(OUT_DIR, "counts_per_class.csv"), rows_cls)
    write_csv(os.path.join(OUT_DIR, "split_per_seed.csv"), rows_split)
    with open(os.path.join(OUT_DIR, "tables.tex"), "w") as fh:
        fh.write("\n".join(tex))
    print(f"Tersimpan: {OUT_DIR}/counts_per_class.csv, {OUT_DIR}/split_per_seed.csv, {OUT_DIR}/tables.tex")


if __name__ == "__main__":
    main()
