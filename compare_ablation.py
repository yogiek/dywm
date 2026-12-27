"""
Tabel perbandingan ablation ViM-STR-EWC.

Membaca file agregat yang dibuat oleh result*.py:
    results/aggregate_vim_<case>.json          (vim      : tanpa EWC)
    results/aggregate_vim_conv_<case>.json     (vim_conv : EWC Conv1D)
    results/aggregate_vim_ssm_<case>.json      (vim_ssm  : EWC SSM)
    results/aggregate_vimstrewc_<case>.json    (PROPOSED : EWC Conv1D + SSM)
    results/aggregate_vim_all_<case>.json      (vim_all  : EWC semua parameter)

Cara pakai:
    python compare_ablation.py                 # breast, skin, blood
    python compare_ablation.py CASE=breast

Hasil: tabel di layar + results/ablation_summary.csv
Varian yang belum ada file agregatnya ditampilkan sebagai "belum ada".
"""

import os
import sys
import csv
import json

RESULTS_DIR = "results"

VARIANTS = [
    ("vim",       "ViM (tanpa EWC)",   "-",                 "0.00"),
    ("vim_conv",  "ViM-Conv-EWC",      "Conv1D",            "0.38"),
    ("vim_ssm",   "ViM-SSM-EWC",       "SSM",               "11.04"),
    ("vimstrewc", "ViM-STR-EWC (usulan)", "Conv1D + SSM",   "11.42"),
    ("vim_all",   "ViM-All-EWC",       "Semua parameter",   "100.00"),
]

COLUMNS = [
    ("average",    "accuracy",          "Avg Acc"),
    ("average",    "balanced_accuracy", "Bal-Acc"),
    ("average",    "f1_macro",          "Macro-F1"),
    ("forgetting", "accuracy_pct",      "Forg-Acc"),
    ("forgetting", "f1_macro",          "Forg-F1"),
    ("bwt",        "accuracy_pct",      "BWT-Acc"),
]


def parse_cli():
    out = {}
    for tok in sys.argv[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out


def cell(block, key):
    if not block or key not in block or block[key].get("mean") is None:
        return "N/A", None, None
    m, s = block[key]["mean"], block[key].get("sem")
    txt = f"{m:.2f}" + (f" ± {s:.2f}" if s is not None else "")
    return txt, m, s


def main():
    cli = parse_cli()
    cases = [cli["CASE"]] if "CASE" in cli else ["breast", "skin", "blood"]
    csv_rows = []

    for case in cases:
        print("\n" + "=" * 118)
        print(f" ABLATION ViM-STR-EWC -- CASE={case}   (Mean ± SEM antar urutan domain, dalam %)")
        print("=" * 118)
        header = f" {'Konfigurasi':<22}{'EWC pada':<17}{'%param':>7}" + "".join(f"{c[2]:>15}" for c in COLUMNS)
        print(header)
        print("-" * 118)
        for prefix, label, scope, pct in VARIANTS:
            path = os.path.join(RESULTS_DIR, f"aggregate_{prefix}_{case}.json")
            if not os.path.exists(path):
                print(f" {label:<22}{scope:<17}{pct:>7}   (belum ada: {path})")
                continue
            with open(path) as f:
                agg = json.load(f)
            line = f" {label:<22}{scope:<17}{pct:>7}"
            row = {"case": case, "config": prefix, "label": label, "ewc_on": scope, "pct_params": pct}
            for block, key, name in COLUMNS:
                txt, m, s = cell(agg.get(block), key)
                line += f"{txt:>15}"
                row[f"{name}_mean"] = m
                row[f"{name}_sem"] = s
            n = agg.get("average", {}).get("f1_macro", {}).get("n")
            row["n_runs"] = n
            print(line)
            csv_rows.append(row)
        print("-" * 118)
        print(" Forg = forgetting (lebih kecil lebih baik), BWT negatif = ada yang terlupakan.")

    if csv_rows:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out = os.path.join(RESULTS_DIR, "ablation_summary.csv")
        keys = list(csv_rows[0].keys())
        for r in csv_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)
        print(f"\n Tersimpan: {out}")


if __name__ == "__main__":
    main()
