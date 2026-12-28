"""
vim_backbone.py -- Vision Mamba backbone for common.py (BACKBONE=vim_tiny | vim_small | vim_base).

Uses vim_variants.py (build_vim, default_pretrained, check_variant) from the same folder and the
hustvl/Vim code in vim/ (on PYTHONPATH). ImageNet weights are loaded for every key with a matching shape;
the classification head is new (num_classes outputs) and trained from scratch.
GFLOPs are counted analytically (thop cannot see Mamba's fused CUDA kernels).
"""
import os
import torch
import torch.nn as nn

from vim_variants import build_vim, default_pretrained, check_variant


def build(size, num_classes, pretrained=True, path=None):
    size = check_variant(size)
    model = build_vim(size, num_classes)
    if not pretrained:
        print(f" Vim-{size}: random initialisation (PRETRAINED=0)")
        return model
    path = path or os.environ.get("VIM_PRETRAINED") or default_pretrained(size)
    if not os.path.exists(path):
        raise SystemExit(f"Vim-{size} ImageNet checkpoint not found: {path}\n"
                         f"Set VIM_PRETRAINED=/path/to/ckpt.pth or fix vim_variants.default_pretrained().")
    state = torch.load(path, map_location="cpu")
    state = state.get("model", state)
    own = model.state_dict()
    # load every ImageNet tensor whose name and shape match; the new head keeps its random init
    keep = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
    skipped = [k for k in state if k not in keep]
    model.load_state_dict(keep, strict=False)
    missing = [k for k in own if k not in keep]
    print(f" Vim-{size} ImageNet weights: {path}")
    print(f"   loaded {len(keep)} tensors, skipped {len(skipped)} (e.g. {skipped[:3]}), "
          f"newly initialised {len(missing)} (e.g. {missing[:3]})")
    return model


# Token sequence length seen by the Mamba layers (patches + class token), measured with a hook.
def _seq_len(model, img_size):
    seq = {}
    layers = getattr(model, "layers", None)
    if layers is not None and len(layers) > 0:
        h = layers[0].register_forward_hook(
            lambda _m, inp, _o: seq.__setitem__("L", inp[0].shape[1]) if inp and torch.is_tensor(inp[0]) else None)
        try:
            dev = next(model.parameters()).device
            was = model.training
            model.eval()
            with torch.no_grad():
                model(torch.randn(1, 3, img_size, img_size, device=dev))
            model.train(was)
        finally:
            h.remove()
    if "L" in seq:
        return int(seq["L"])
    n = getattr(getattr(model, "patch_embed", None), "num_patches", (img_size // 16) ** 2)
    return int(n) + (1 if getattr(model, "cls_token", None) is not None else 0)


def count_gmacs(model, img_size=224):
    """Forward GMACs (batch 1), MAC convention as thop for ResNet50. Selective scan ~ 9*L*D*N per direction."""
    try:
        L = _seq_len(model, img_size)
    except Exception as e:                     # e.g. CPU without Mamba kernels
        print(f"[WARN] Vim GFLOPs: forward failed ({e}); using patch count")
        L = (img_size // 16) ** 2 + 1
    total = 0
    pe = getattr(getattr(model, "patch_embed", None), "proj", None)
    if isinstance(pe, nn.Conv2d):
        n = getattr(model.patch_embed, "num_patches", (img_size // pe.kernel_size[0]) ** 2)
        total += pe.out_channels * pe.in_channels * pe.kernel_size[0] * pe.kernel_size[1] * n
    for m in model.modules():
        if not (hasattr(m, "in_proj") and hasattr(m, "x_proj") and hasattr(m, "A_log")):
            continue
        d_inner, d_model = m.out_proj.in_features, m.out_proj.out_features
        d_state, dt_rank, d_conv = m.A_log.shape[-1], m.dt_proj.in_features, m.conv1d.kernel_size[0]
        n_dir = 2 if hasattr(m, "x_proj_b") else 1
        # per Mamba block: in_proj + out_proj (shared) + per direction conv1d, x_proj, dt_proj and the scan
        total += L * m.in_proj.in_features * m.in_proj.out_features + L * d_inner * d_model
        total += n_dir * L * (d_inner * d_conv + d_inner * m.x_proj.out_features + dt_rank * d_inner
                              + 9 * d_inner * d_state)
    head = getattr(model, "head", None)
    if isinstance(head, nn.Linear):
        total += head.in_features * head.out_features
    return total / 1e9
