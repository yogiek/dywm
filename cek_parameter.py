"""
Pengecekan parameter Vision Mamba untuk ablation ViM-STR-EWC.

Script ini TIDAK melatih apa pun. Script ini hanya:
  1. Membangun model Vim yang sama dengan trainvimstrewc.py.
  2. Mengelompokkan SETIAP parameter ke dalam satu grup:
       Conv1D, SSM-A, SSM-x_proj (B,C), SSM-dt_proj, SSM-D, in_proj, out_proj,
       norm, patch_embed, pos_embed, cls_token, head, atau LAINNYA.
  3. Menampilkan parameter mana saja yang dilindungi EWC pada setiap
     konfigurasi ablation:
       vim        : tanpa EWC
       vim_ewc    : EWC hanya pada Conv1D
       vim_str    : EWC hanya pada parameter SSM (A_log, x_proj, dt_proj)
       vimstrewc  : EWC pada Conv1D + SSM  (PROPOSED, sama persis dengan
                    get_ewc_parameter_names() di trainvimstrewc.py)
       vim_all    : EWC pada seluruh parameter
  4. Melakukan pemeriksaan otomatis, misalnya:
       - Conv1D dan SSM tidak tumpang tindih
       - Conv1D + SSM == parameter yang dilindungi oleh PROPOSED
       - tidak ada parameter yang "nyasar" ke grup LAINNYA

Opsional: EWC_FILE=<file EWC yang sudah tersimpan> untuk mengecek isi file
EWC hasil training PROPOSED (tensor apa saja yang ada di dalamnya dan
berapa porsi Fisher di setiap grup).

Cara pakai (jalankan di folder yang sama dengan trainvimstrewc.py):
    python cek_parameter.py
    python cek_parameter.py DETAIL=1                      # tampilkan semua nama parameter
    python cek_parameter.py EWC_FILE=saved_models/vim_busi_str_ewc.pth
    python cek_parameter.py NUM_CLASSES=2

Hasil juga disimpan ke:
    results/cek_parameter.csv   (satu baris per tensor parameter)
    results/cek_parameter.txt   (ringkasan yang sama dengan di layar)
"""

import os
import sys
import csv
from collections import OrderedDict

# ==========================================================
# 0. CLI
# ==========================================================

def parse_cli():
    out = {}
    for tok in sys.argv[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out

_cli = parse_cli()
DETAIL      = int(_cli.get("DETAIL", 0))
EWC_FILE    = _cli.get("EWC_FILE", "")
NUM_CLASSES = int(_cli.get("NUM_CLASSES", 3))   # hanya memengaruhi ukuran head
RESULTS_DIR = "results"

# ==========================================================
# 1. PENGELOMPOKAN PARAMETER
# ==========================================================
# Urutan penting: aturan pertama yang cocok yang dipakai.
# Nama parameter di Vim (bimamba v2), contoh:
#   layers.0.mixer.in_proj.weight
#   layers.0.mixer.conv1d.weight      layers.0.mixer.conv1d_b.weight
#   layers.0.mixer.x_proj.weight      layers.0.mixer.x_proj_b.weight
#   layers.0.mixer.dt_proj.weight     layers.0.mixer.dt_proj_b.weight
#   layers.0.mixer.A_log              layers.0.mixer.A_b_log
#   layers.0.mixer.D                  layers.0.mixer.D_b
#   layers.0.mixer.out_proj.weight    layers.0.norm.weight
#   patch_embed.proj.weight  pos_embed  cls_token  norm_f.weight  head.weight

GROUPS = OrderedDict([
    # grup                deskripsi
    ("Conv1D",      "Konvolusi 1D (forward conv1d + backward conv1d_b)"),
    ("SSM-A",       "Matriks transisi A (A_log, A_b_log)"),
    ("SSM-x_proj",  "Proyeksi -> [dt, B, C] (x_proj, x_proj_b) = proxy B dan C"),
    ("SSM-dt_proj", "Proyeksi step size delta (dt_proj, dt_proj_b)"),
    ("SSM-D",       "Skip connection D (D, D_b) -- TIDAK termasuk EWC proposed"),
    ("in_proj",     "Proyeksi masuk blok Mamba"),
    ("out_proj",    "Proyeksi keluar blok Mamba"),
    ("norm",        "LayerNorm/RMSNorm (per blok + norm_f)"),
    ("patch_embed", "Patch embedding (konvolusi 16x16)"),
    ("pos_embed",   "Position embedding"),
    ("cls_token",   "Class token"),
    ("head",        "Classifier head"),
    ("LAINNYA",     "Tidak cocok dengan aturan mana pun -> perlu dicek manual"),
])


def classify(name):
    """Kembalikan (grup, arah) untuk sebuah nama parameter.
    arah: 'fwd', 'bwd', atau '-' (bukan bagian dari jalur dua arah)."""
    n = name.lower()
    leaf = name.split(".")[-1]

    if ".mixer." in n or n.startswith("mixer."):
        if ".conv1d_b." in n:
            return "Conv1D", "bwd"
        if ".conv1d." in n:
            return "Conv1D", "fwd"
        if leaf == "A_b_log":
            return "SSM-A", "bwd"
        if leaf == "A_log":
            return "SSM-A", "fwd"
        if ".x_proj_b." in n:
            return "SSM-x_proj", "bwd"
        if ".x_proj." in n:
            return "SSM-x_proj", "fwd"
        if ".dt_proj_b." in n:
            return "SSM-dt_proj", "bwd"
        if ".dt_proj." in n:
            return "SSM-dt_proj", "fwd"
        if leaf == "D_b":
            return "SSM-D", "bwd"
        if leaf == "D":
            return "SSM-D", "fwd"
        if ".in_proj." in n:
            return "in_proj", "-"
        if ".out_proj." in n:
            return "out_proj", "-"
        return "LAINNYA", "-"

    if "norm" in n:
        return "norm", "-"
    if n.startswith("patch_embed"):
        return "patch_embed", "-"
    if "pos_embed" in n:
        return "pos_embed", "-"
    if "cls_token" in n or "dist_token" in n:
        return "cls_token", "-"
    if n.startswith("head"):
        return "head", "-"
    return "LAINNYA", "-"

# ==========================================================
# 2. DEFINISI KONFIGURASI ABLATION
#    PROPOSED memakai substring yang SAMA PERSIS dengan
#    get_ewc_parameter_names() di trainvimstrewc.py (versi asli),
#    supaya yang dicek adalah perilaku kode training yang sebenarnya.
# ==========================================================

PROPOSED_SUBSTRINGS = (           # disalin dari trainvimstrewc.py
    "mixer.conv",
    "mixer.a_b_log",
    "mixer.a_log",
    "mixer.x_proj_b",
    "mixer.x_proj",
    "mixer.dt_proj_b",
    "mixer.dt_proj",
)
CONV_SUBSTRINGS = ("mixer.conv1d",)                                   # conv1d + conv1d_b
SSM_SUBSTRINGS  = ("mixer.a_log", "mixer.a_b_log", "mixer.x_proj", "mixer.dt_proj")

ABLATIONS = OrderedDict([
    ("vim",       "Tanpa EWC (sequential fine-tuning)"),
    ("vim_ewc",   "EWC hanya Conv1D"),
    ("vim_str",   "EWC hanya SSM (A_log, x_proj, dt_proj)"),
    ("vimstrewc", "EWC Conv1D + SSM (PROPOSED)"),
    ("vim_all",   "EWC seluruh parameter"),
])


def protected_names(model, scope):
    """Nama parameter yang dilindungi EWC untuk setiap konfigurasi ablation."""
    names = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nl = name.lower()
        if scope == "vim":
            hit = False
        elif scope == "vim_ewc":
            hit = any(s in nl for s in CONV_SUBSTRINGS)
        elif scope == "vim_str":
            hit = any(s in nl for s in SSM_SUBSTRINGS)
        elif scope == "vimstrewc":
            hit = any(s in nl for s in PROPOSED_SUBSTRINGS)
        elif scope == "vim_all":
            hit = True
        else:
            raise ValueError(scope)
        if hit:
            names.append(name)
    return names

# ==========================================================
# 3. MODEL
# ==========================================================

def build_model():
    import torch
    from vim.models_mamba import (
        vim_base_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_middle_cls_token_div2
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return vim_base_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_middle_cls_token_div2(
        num_classes=NUM_CLASSES
    ).to(device)

# ==========================================================
# 4. LAPORAN
# ==========================================================

class Tee:
    """Cetak ke layar sekaligus simpan ke file ringkasan."""
    def __init__(self, path):
        self.f = open(path, "w")
    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.f.write(line + "\n")
    def close(self):
        self.f.close()


def fmt_n(x):
    return f"{x:,}"


def report(model, out):
    params = [(n, p) for n, p in model.named_parameters()]
    total  = sum(p.numel() for _, p in params)
    trainable = sum(p.numel() for _, p in params if p.requires_grad)

    rows = []
    for n, p in params:
        g, d = classify(n)
        rows.append({"name": n, "group": g, "direction": d, "shape": tuple(p.shape),
                     "numel": p.numel(), "requires_grad": p.requires_grad})

    n_layers = len({n.split(".")[1] for n, _ in params if n.startswith("layers.")})
    out("=" * 92)
    out(" PENGECEKAN PARAMETER VISION MAMBA (vim_base, bimamba v2)")
    out("=" * 92)
    out(f" Jumlah blok Mamba      : {n_layers}")
    out(f" Jumlah tensor parameter: {len(params)}")
    out(f" Total parameter        : {fmt_n(total)}")
    out(f" Parameter trainable    : {fmt_n(trainable)}")
    out("")

    # ---------- per grup ----------
    out("-" * 92)
    out(f" {'Grup':<13}{'#tensor':>9}{'#parameter':>16}{'% total':>10}   Keterangan")
    out("-" * 92)
    group_numel = {}
    for g, desc in GROUPS.items():
        sel = [r for r in rows if r["group"] == g]
        num = sum(r["numel"] for r in sel)
        group_numel[g] = num
        if not sel and g == "LAINNYA":
            continue
        out(f" {g:<13}{len(sel):>9}{fmt_n(num):>16}{100 * num / total:>9.3f}%   {desc}")
    out("-" * 92)

    # ---------- contoh bentuk tensor dari satu blok ----------
    out("\n Contoh isi satu blok (layers.0) -- nama, grup, arah, bentuk tensor:")
    for r in rows:
        if r["name"].startswith("layers.0."):
            out(f"   {r['name']:<42} {r['group']:<12} {r['direction']:<4} {str(r['shape'])}")

    # ---------- per konfigurasi ablation ----------
    out("\n" + "-" * 92)
    out(" PARAMETER YANG DILINDUNGI EWC PER KONFIGURASI ABLATION")
    out("-" * 92)
    group_names = list(GROUPS.keys())
    scope_sets = {}
    for scope, desc in ABLATIONS.items():
        names = set(protected_names(model, scope))
        scope_sets[scope] = names
        num = sum(r["numel"] for r in rows if r["name"] in names)
        out(f" {scope:<10} {desc:<40} {len(names):>5} tensor  {fmt_n(num):>14} param "
            f"({100 * num / max(trainable, 1):6.3f}% trainable)")
        per_group = OrderedDict()
        for r in rows:
            if r["name"] in names:
                per_group[r["group"]] = per_group.get(r["group"], 0) + r["numel"]
        if per_group:
            parts = [f"{g}={fmt_n(v)}" for g, v in per_group.items()]
            out(f"{'':12}grup: " + ", ".join(parts))

    # ---------- matriks grup x konfigurasi ----------
    out("\n Matriks: grup parameter (baris) x konfigurasi (kolom).  "
        "Y = seluruh grup dilindungi, - = tidak, ~ = sebagian")
    header = f" {'Grup':<13}" + "".join(f"{s:>11}" for s in ABLATIONS)
    out(header)
    for g in group_names:
        g_names = {r["name"] for r in rows if r["group"] == g and r["requires_grad"]}
        if not g_names:
            continue
        cells = []
        for s in ABLATIONS:
            inter = g_names & scope_sets[s]
            cells.append("Y" if inter == g_names else ("-" if not inter else "~"))
        out(f" {g:<13}" + "".join(f"{c:>11}" for c in cells))

    # ---------- pemeriksaan otomatis ----------
    out("\n" + "-" * 92)
    out(" PEMERIKSAAN OTOMATIS")
    out("-" * 92)
    ok_all = True

    def check(cond, msg_ok, msg_fail):
        nonlocal ok_all
        if cond:
            out(f"  [OK]    {msg_ok}")
        else:
            ok_all = False
            out(f"  [GAGAL] {msg_fail}")

    conv, ssm, prop = scope_sets["vim_ewc"], scope_sets["vim_str"], scope_sets["vimstrewc"]
    conv_group = {r["name"] for r in rows if r["group"] == "Conv1D"}
    ssm_group  = {r["name"] for r in rows if r["group"] in ("SSM-A", "SSM-x_proj", "SSM-dt_proj")}

    check(conv == conv_group,
          f"vim_ewc melindungi tepat semua Conv1D ({len(conv)} tensor, fwd+bwd)",
          f"vim_ewc tidak sama dengan grup Conv1D: lebih={sorted(conv - conv_group)[:5]}, "
          f"kurang={sorted(conv_group - conv)[:5]}")
    check(ssm == ssm_group,
          f"vim_str melindungi tepat semua A_log + x_proj + dt_proj ({len(ssm)} tensor, fwd+bwd)",
          f"vim_str tidak sama dengan grup SSM: lebih={sorted(ssm - ssm_group)[:5]}, "
          f"kurang={sorted(ssm_group - ssm)[:5]}")
    check(not (conv & ssm),
          "Conv1D dan SSM tidak tumpang tindih",
          f"Conv1D dan SSM tumpang tindih: {sorted(conv & ssm)[:5]}")
    check(prop == (conv | ssm),
          "PROPOSED (substring asli trainvimstrewc.py) == Conv1D + SSM",
          f"PROPOSED != Conv1D + SSM: hanya-di-proposed={sorted(prop - (conv | ssm))[:5]}, "
          f"tidak-ada-di-proposed={sorted((conv | ssm) - prop)[:5]}")
    d_names = {r["name"] for r in rows if r["group"] == "SSM-D"}
    check(not (prop & d_names),
          "D / D_b TIDAK ikut dilindungi (sesuai rancangan proposed)",
          f"D / D_b ikut dilindungi: {sorted(prop & d_names)[:5]}")
    for g in ("Conv1D", "SSM-A", "SSM-x_proj", "SSM-dt_proj"):
        fw = sum(1 for r in rows if r["group"] == g and r["direction"] == "fwd")
        bw = sum(1 for r in rows if r["group"] == g and r["direction"] == "bwd")
        check(fw == bw and fw > 0,
              f"{g}: jumlah tensor forward = backward ({fw})",
              f"{g}: forward ({fw}) != backward ({bw}) -- cek apakah model benar bimamba v2")
    others = [r["name"] for r in rows if r["group"] == "LAINNYA"]
    check(not others,
          "Tidak ada parameter yang masuk grup LAINNYA",
          f"{len(others)} parameter masuk LAINNYA (akan ikut di vim_all saja): {others[:8]}")
    frozen = [r["name"] for r in rows if not r["requires_grad"]]
    check(not frozen,
          "Semua parameter trainable (requires_grad=True)",
          f"{len(frozen)} parameter frozen: {frozen[:5]}")
    out("")
    out(" KESIMPULAN: " + ("semua pemeriksaan lolos." if ok_all
                           else "ADA pemeriksaan yang gagal -- lihat baris [GAGAL] di atas."))

    if DETAIL:
        out("\n" + "-" * 92)
        out(" DAFTAR LENGKAP PARAMETER")
        out("-" * 92)
        for r in rows:
            flags = "".join("x" if r["name"] in scope_sets[s] else "." for s in ABLATIONS)
            out(f"  {r['name']:<45} {r['group']:<12} {r['direction']:<4} "
                f"{fmt_n(r['numel']):>12}  [{flags}]  {str(r['shape'])}")
        out("  (kolom [.....] = " + ", ".join(ABLATIONS) + ")")

    return rows, scope_sets


def report_ewc_file(path, rows, out):
    """Cek isi file EWC hasil training (Fisher + theta*)."""
    import torch
    out("\n" + "-" * 92)
    out(f" ISI FILE EWC: {path}")
    out("-" * 92)
    if not os.path.exists(path):
        out(f"  [GAGAL] File tidak ditemukan: {path}")
        return
    state = torch.load(path, map_location="cpu")
    fisher = state.get("fisher") or {}
    out(f"  ewc_scope tercatat : {state.get('ewc_scope', '(tidak ada)')}")
    out(f"  task_id / case     : {state.get('task_id')} / {state.get('case')}")
    out(f"  jumlah tensor      : {len(fisher)}")
    group_of = {r["name"]: r["group"] for r in rows}
    unknown = [n for n in fisher if n not in group_of]
    if unknown:
        out(f"  [PERINGATAN] {len(unknown)} nama tensor tidak ada di model: {unknown[:5]}")

    total_mass = sum(float(v.sum()) for v in fisher.values()) or 1e-12
    mass, count, numel = OrderedDict(), OrderedDict(), OrderedDict()
    for n, v in fisher.items():
        g = group_of.get(n, "LAINNYA")
        mass[g]  = mass.get(g, 0.0) + float(v.sum())
        count[g] = count.get(g, 0) + 1
        numel[g] = numel.get(g, 0) + v.numel()
    out(f"\n  {'Grup':<13}{'#tensor':>9}{'#parameter':>14}{'porsi Fisher':>15}{'Fisher rata2':>16}")
    for g in GROUPS:
        if g in mass:
            out(f"  {g:<13}{count[g]:>9}{fmt_n(numel[g]):>14}{100 * mass[g] / total_mass:>14.2f}%"
                f"{mass[g] / max(numel[g], 1):>16.3e}")
    out("\n  'porsi Fisher' = seberapa besar bagian penalti EWC yang berasal dari grup itu.")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = Tee(os.path.join(RESULTS_DIR, "cek_parameter.txt"))
    try:
        model = build_model()
        rows, scope_sets = report(model, out)
        if EWC_FILE:
            report_ewc_file(EWC_FILE, rows, out)

        csv_path = os.path.join(RESULTS_DIR, "cek_parameter.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "group", "direction", "shape", "numel", "requires_grad"]
                       + [f"ewc_{s}" for s in ABLATIONS])
            for r in rows:
                w.writerow([r["name"], r["group"], r["direction"], "x".join(map(str, r["shape"])),
                            r["numel"], r["requires_grad"]]
                           + [int(r["name"] in scope_sets[s]) for s in ABLATIONS])
        out(f"\n Tersimpan: {csv_path}")
        out(f" Tersimpan: {os.path.join(RESULTS_DIR, 'cek_parameter.txt')}")
    finally:
        out.close()


if __name__ == "__main__":
    main()
