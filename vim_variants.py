"""
vim_variants.py -- Vision Mamba variant registry used by vim_backbone.py.

    vim_tiny   ->  Vim-Ti  (embed 192, depth 24, ~7M params)
    vim_small  ->  Vim-S   (embed 384, depth 24, ~26M params)
    vim_base   ->  Vim-B   (embed 768, depth 24, ~98M params)   [used in this study]

ImageNet checkpoints (HuggingFace, hustvl/Vim-<size>-midclstok) -- put them in
pretrained/:
    tiny : vim_t_midclstok_76p1acc.pth   (or the "+" version vim_t_midclstok_ft_78p3acc.pth)
    small: vim_s_midclstok_80p5acc.pth   (or vim_s_midclstok_ft_81p6acc.pth)
    base : vim_b_midclstok_81p9acc.pth
Override with the environment variable VIM_PRETRAINED=<path> if you use another file.

Note: in the official repo the tiny/small factory functions are named
"..._with_midclstok_div2" while base is "..._with_middle_cls_token_div2";
both spellings are tried, so either repo version works.
"""

# hustvl/Vim model definitions (the vim/ folder of the official repository must be on PYTHONPATH)
import vim.models_mamba as _mm

_PREFIX = {
    "tiny":  "vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_",
    "small": "vim_small_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_",
    "base":  "vim_base_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_",
}
# the two spellings of the factory name in different versions of the official repo
_SUFFIXES = ("middle_cls_token_div2", "midclstok_div2")

DEFAULT_PRETRAINED = {
    "tiny":  "pretrained/vim_t_midclstok_76p1acc.pth",
    "small": "pretrained/vim_s_midclstok_80p5acc.pth",
    "base":  "pretrained/vim_b_midclstok_81p9acc.pth",
}

VARIANTS = tuple(_PREFIX.keys())


def check_variant(variant):
    variant = variant.lower()
    if variant not in _PREFIX:
        raise ValueError(f"MODEL must be one of {VARIANTS}, got '{variant}'")
    return variant


def build_vim(variant, num_classes):
    """Instantiate the requested Vim variant with a fresh `num_classes` head."""
    variant = check_variant(variant)
    tried = []
    for suf in _SUFFIXES:
        name = _PREFIX[variant] + suf
        tried.append(name)
        fn = getattr(_mm, name, None)
        if fn is not None:
            return fn(num_classes=num_classes)
    available = sorted(n for n in dir(_mm) if n.startswith("vim_"))
    raise AttributeError(
        f"No factory function for MODEL={variant} in vim/models_mamba.py.\n"
        f"Tried: {tried}\nAvailable: {available}"
    )


def default_pretrained(variant):
    return DEFAULT_PRETRAINED[check_variant(variant)]
