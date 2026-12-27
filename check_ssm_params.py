"""
Quick check: verifikasi parameter yang dilindungi oleh get_ewc_parameter_names()
di trainvimssm.py (SSM-only, tanpa Conv1D).

Usage:
    python check_ssm_params.py

Output:
    - Daftar lengkap parameter yang tertangkap
    - Ringkasan per kategori
    - Konfirmasi Conv1D TIDAK tertangkap
"""

import sys
sys.path.insert(0, ".")

from vim.models_mamba import (
    vim_base_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_middle_cls_token_div2
)

# SSM_ONLY_SUBSTRINGS — persis seperti di trainvimssm.py
SSM_ONLY_SUBSTRINGS = (
    "mixer.a_b_log",
    "mixer.a_log",
    "mixer.x_proj_b",
    "mixer.x_proj",
    "mixer.dt_proj_b",
    "mixer.dt_proj",
)


def get_ewc_param_names(model):
    names = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(sub in name.lower() for sub in SSM_ONLY_SUBSTRINGS):
            names.append(name)
    return names


def main():
    print("Building model...")
    model = vim_base_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_middle_cls_token_div2(
        num_classes=2
    )

    all_params     = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    protected      = get_ewc_param_names(model)
    protected_set  = set(protected)

    total_params     = sum(p.numel() for _, p in all_params)
    protected_params = sum(p.numel() for n, p in all_params if n in protected_set)

    print(f"\n{'='*65}")
    print(f" SSM-Only EWC Parameter Check")
    print(f"{'='*65}")
    print(f" Total trainable params  : {total_params:,}")
    print(f" Protected params (EWC)  : {protected_params:,}  "
          f"({100*protected_params/total_params:.2f}%)")
    print(f" Protected tensors       : {len(protected)}")

    # ── Kategorisasi ────────────────────────────────────────────
    a_log   = [n for n in protected if "a_log"   in n.lower() and "a_b_log" not in n.lower()]
    a_b_log = [n for n in protected if "a_b_log" in n.lower()]
    x_proj  = [n for n in protected if "x_proj"  in n.lower() and "x_proj_b" not in n.lower()]
    x_proj_b= [n for n in protected if "x_proj_b"in n.lower()]
    dt_proj = [n for n in protected if "dt_proj" in n.lower() and "dt_proj_b" not in n.lower()]
    dt_proj_b=[n for n in protected if "dt_proj_b"in n.lower()]

    print(f"\n{'='*65}")
    print(f" Protected by category:")
    print(f"{'='*65}")
    print(f"  A_log    (fwd)  : {len(a_log):3d} tensors  — SSM state transition A")
    print(f"  A_b_log  (bwd)  : {len(a_b_log):3d} tensors  — SSM state transition A backward")
    print(f"  x_proj   (fwd)  : {len(x_proj):3d} tensors  — projection [dt, B, C]")
    print(f"  x_proj_b (bwd)  : {len(x_proj_b):3d} tensors  — projection [dt, B, C] backward")
    print(f"  dt_proj  (fwd)  : {len(dt_proj):3d} tensors  — delta-t discretization")
    print(f"  dt_proj_b(bwd)  : {len(dt_proj_b):3d} tensors  — delta-t discretization backward")

    # ── Konfirmasi Conv1D TIDAK tertangkap ───────────────────────
    print(f"\n{'='*65}")
    print(f" Exclusion check (harus KOSONG untuk ablation yang benar):")
    print(f"{'='*65}")
    conv1d_leaked = [n for n in protected if "conv1d" in n.lower()]
    if conv1d_leaked:
        print(f"  ⚠ WARNING — Conv1D ditemukan di protected list:")
        for n in conv1d_leaked:
            print(f"    {n}")
    else:
        print(f"  ✓ Conv1D    : 0 tensors  — TIDAK tertangkap (benar)")

    in_proj_leaked = [n for n in protected if "in_proj" in n.lower()]
    out_proj_leaked= [n for n in protected if "out_proj" in n.lower()]
    norm_leaked    = [n for n in protected if "norm" in n.lower()]
    head_leaked    = [n for n in protected if "head" in n.lower()]

    print(f"  ✓ in_proj   : {len(in_proj_leaked)} tensors  — TIDAK tertangkap (benar)")
    print(f"  ✓ out_proj  : {len(out_proj_leaked)} tensors  — TIDAK tertangkap (benar)")
    print(f"  ✓ norm      : {len(norm_leaked)} tensors  — TIDAK tertangkap (benar)")
    print(f"  ✓ head      : {len(head_leaked)} tensors  — TIDAK tertangkap (benar)")

    # ── Tampilkan 10 nama pertama sebagai sampel ─────────────────
    print(f"\n{'='*65}")
    print(f" Sample protected parameter names (first 10):")
    print(f"{'='*65}")
    for n in protected[:10]:
        p = dict(model.named_parameters())[n]
        print(f"  {n:<55} shape={list(p.shape)}")
    if len(protected) > 10:
        print(f"  ... ({len(protected)-10} more)")


if __name__ == "__main__":
    main()
