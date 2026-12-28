"""
dywm_core.py -- shared building blocks of DyWM (Dynamics-Weighted Mamba regularisation) and its
analysis tools (memory length tau, DyWM weights, class-balanced true Fisher, group normalisation).

Vision Mamba (hustvl/Vim, bimamba v2) mixer, per layer l, inner channel j, state n, direction d:
  in_proj  [2*d_inner, d_model]   rows j (x-branch) and d_inner+j (z-branch)      shared by both directions
  conv1d   [d_inner, 1, k] + bias[d_inner]                                        per direction (conv1d / conv1d_b)
  x_proj   [dt_rank + 2N, d_inner]  columns j; rows: dt_rank | B (N) | C (N)     per direction
  dt_proj  [d_inner, dt_rank] + bias[d_inner]                                     per direction
  A_log    [d_inner, N]                                                           per direction (A_log / A_b_log)
  D        [d_inner]                                                              per direction (D / D_b)
  out_proj [d_model, d_inner]       columns j                                     shared

Memory length (tokens) of channel j, state n:  tau_jn = 1 / (mean_Delta_j * exp(A_log_jn))
mean_Delta_j = average of softplus(dt_proj(x_proj(conv(x)))) over tokens and samples of the task's
training images, recomputed in plain PyTorch from the mixer input (the fused CUDA path never calls the
sub-modules, so module hooks on x_proj/dt_proj would not fire).

DyWM weight:  w_hat = clip((tau / GM(tau))^gamma, 1/c, c),  w = w_hat / mean(w_hat)  per layer & direction
  A_log[j,n]                      w_jn
  conv1d[j], dt_proj[j], D[j]     w_j = mean_n w_jn                      (own direction)
  x_proj B/C rows (state n)       w_n = mean_j w_jn ; dt rows of x_proj: 1
  in_proj rows j, j+d_inner       mean over directions of w_j            (shared by both directions)
  out_proj columns j              mean over directions of w_j            (shared by both directions)
  everything else (embed, norms)  1
gamma = 0  ->  all weights 1 (DyWM w/o tau).
"""
import numpy as np
import torch
import torch.nn.functional as F

import common as C

# Parameter groups of a Vision Mamba model, in reporting order.
GROUP_ORDER = ["embed", "in_proj", "conv1d", "x_proj", "dt_proj", "A_log", "D", "out_proj", "norm", "head", "other"]

# Which groups the quadratic penalty covers, per variant.
SCOPES = {
    "full": [g for g in GROUP_ORDER if g != "head"],       # DyWM / DyWM w/o tau
    "ssm":  ["conv1d", "x_proj", "dt_proj", "A_log"],       # ablation ViM-SSM-EWC (SSM parameters only)
    "proj": ["in_proj", "out_proj"],                        # ablation ViM-Proj-EWC (projections only)
    "all":  GROUP_ORDER,                                    # every parameter incl. head
}


# Map a parameter name of the Vim model to its group (used for scopes, normalisation and reports).
def group_of(name):
    n = name.lower()
    if "head" in n.split(".")[0] or n.startswith("head"):
        return "head"
    if any(s in n for s in ("patch_embed", "cls_token", "pos_embed")):
        return "embed"
    for key, g in (("in_proj", "in_proj"), ("out_proj", "out_proj"), ("conv1d", "conv1d"), ("x_proj", "x_proj"),
                   ("dt_proj", "dt_proj"), ("a_log", "A_log"), ("a_b_log", "A_log")):
        if key in n:
            return g
    if n.endswith("mixer.d") or n.endswith("mixer.d_b"):
        return "D"
    if "norm" in n:
        return "norm"
    return "other"


def mixers(model):
    """[(layer_index, mixer_module_name, mixer)] for every Mamba mixer (has A_log)."""
    out = []
    for name, m in model.named_modules():
        if hasattr(m, "A_log") and hasattr(m, "in_proj") and hasattr(m, "x_proj"):
            out.append((len(out), name, m))
    return out


# The forward direction and, for bidirectional Vim (bimamba v2), the backward direction of a mixer.
def _dirs(m):
    d = [("f", m.conv1d, m.x_proj, m.dt_proj, "A_log", "D")]
    if hasattr(m, "A_b_log"):
        d.append(("b", m.conv1d_b, m.x_proj_b, m.dt_proj_b, "A_b_log", "D_b"))
    return d


@torch.no_grad()
def mean_delta(model, loader, max_images=2000):
    """mean softplus Delta per (layer, direction, channel), recomputed from the mixer input."""
    mix = mixers(model)
    sums = {(l, d): None for l, _, m in mix for d, *_ in _dirs(m)}
    count = {"n": 0}

    def make(l, m):
        # Forward pre-hook: recompute Delta from the mixer input exactly as the selective scan would.
        def pre(mod, args, kwargs=None):
            h = args[0] if args else kwargs.get("hidden_states")
            B, L, _ = h.shape
            di = m.A_log.shape[0]
            w = m.in_proj.weight
            # in_proj -> x branch (first d_inner rows); the z (gate) branch is not needed for Delta.
            xz = h @ w.t() + (m.in_proj.bias if m.in_proj.bias is not None else 0)
            x = xz[..., :di].transpose(1, 2)                                     # B, di, L
            for d, conv, xp, dtp, _, _ in _dirs(m):
                # The backward direction scans the flipped token sequence.
                xx = x if d == "f" else x.flip(-1)
                k = conv.weight.shape[-1]
                # causal depthwise conv1d + SiLU, as in the Mamba block
                u = F.silu(F.conv1d(xx, conv.weight, conv.bias, padding=k - 1, groups=di)[..., :L])
                xdbl = u.transpose(1, 2) @ xp.weight.t()                         # B, L, R+2N
                r = dtp.weight.shape[1]
                # Delta = softplus(dt_proj(dt part of x_proj(u)))
                delta = F.softplus(xdbl[..., :r] @ dtp.weight.t() + dtp.bias)    # B, L, di
                s = delta.float().sum((0, 1))
                sums[(l, d)] = s if sums[(l, d)] is None else sums[(l, d)] + s
            if l == 0:
                # number of tokens seen (counted once, in layer 0)
                count["n"] += B * L
        return pre

    hooks = [m.register_forward_pre_hook(make(l, m)) for l, _, m in mix]
    model.eval()
    seen = 0
    try:
        for xb, _ in loader:
            model(xb.to(C.DEVICE))
            seen += xb.size(0)
            if seen >= max_images:
                break
    finally:
        for h in hooks:
            h.remove()
    return {k: v / max(count["n"], 1) for k, v in sums.items()}


@torch.no_grad()
def tau_of(model, dmean):
    """tau[(l,d)] : [d_inner, N] memory length in tokens."""
    out = {}
    for l, _, m in mixers(model):
        for d, _, _, _, aname, _ in _dirs(m):
            # A = -exp(A_log); only its magnitude enters the memory length
            A = torch.exp(getattr(m, aname).float())                             # |A|
            # tau_jn = 1 / (mean Delta_j * |A_jn|): tokens until the state decays by a factor e
            out[(l, d)] = 1.0 / (dmean[(l, d)].view(-1, 1) * A).clamp_min(1e-12)
    return out


@torch.no_grad()
def dywm_weights(model, tau, gamma, c=10.0):
    """per-parameter weight tensors (same shape as the parameter) for every Mamba parameter;
    parameters not listed get weight 1. gamma = 0 -> None (no weighting)."""
    if gamma == 0:
        return None
    W = {}
    names = {id(p): n for n, p in model.named_parameters()}
    for l, mname, m in mixers(model):
        wj_dirs = []
        for d, conv, xp, dtp, aname, dname in _dirs(m):
            t = tau[(l, d)]
            # geometric mean of tau over the layer/direction: weights are relative within each layer and direction
            gm = torch.exp(torch.log(t).mean())
            # gamma > 0 protects long-memory channels more, gamma < 0 short-memory channels; clipped to [1/c, c]
            w = torch.clamp((t / gm) ** gamma, 1.0 / c, c)
            # renormalise to mean 1, so gamma changes the distribution, not the overall strength (lambda)
            w = w / w.mean()                                                     # [di, N]
            # channel weight (mean over states) and state weight (mean over channels)
            wj, wn = w.mean(1), w.mean(0)
            wj_dirs.append(wj)
            W[names[id(getattr(m, aname))]] = w
            W[names[id(conv.weight)]] = wj.view(-1, 1, 1).expand_as(conv.weight).clone()
            if conv.bias is not None:
                W[names[id(conv.bias)]] = wj.clone()
            W[names[id(dtp.weight)]] = wj.view(-1, 1).expand_as(dtp.weight).clone()
            if dtp.bias is not None:
                W[names[id(dtp.bias)]] = wj.clone()
            if hasattr(m, dname):
                W[names[id(getattr(m, dname))]] = wj.clone()
            r = dtp.weight.shape[1]
            N = w.shape[1]
            # x_proj rows: dt part keeps weight 1, B and C rows get the state weight w_n
            rows = torch.ones(xp.weight.shape[0], device=w.device)
            rows[r:r + N], rows[r + N:r + 2 * N] = wn, wn
            W[names[id(xp.weight)]] = rows.view(-1, 1).expand_as(xp.weight).clone()
        # in_proj / out_proj are shared by both directions -> average of the two channel weights
        wj_shared = torch.stack(wj_dirs).mean(0)                                 # in/out proj shared
        W[names[id(m.in_proj.weight)]] = torch.cat([wj_shared, wj_shared]).view(-1, 1).expand_as(
            m.in_proj.weight).clone()
        if m.in_proj.bias is not None:
            W[names[id(m.in_proj.bias)]] = torch.cat([wj_shared, wj_shared])
        W[names[id(m.out_proj.weight)]] = wj_shared.view(1, -1).expand_as(m.out_proj.weight).clone()
    return W


def fisher(model, dataset, names, num_classes, mode="true", class_balanced=True, max_samples=0, seed=0,
           log_every=1000):
    """diagonal Fisher of the listed parameters, per-sample, eval mode, non-augmented images.
    mode: true (exact expectation over classes) | sampled (y ~ p(y|x)) | empirical (true label)."""
    model.eval()
    params = {n: p for n, p in model.named_parameters() if n in names}
    fis = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in params.items()}
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(dataset))
    if max_samples > 0:
        idx = idx[:max_samples]
    labels = np.array([dataset.samples[i][1] for i in idx])
    cnt = np.bincount(labels, minlength=num_classes).astype(float)
    # Class-balanced Fisher: every class present in the task contributes the same total weight,
    # so minority classes are protected as much as majority classes.
    if class_balanced:
        kp = int((cnt > 0).sum())
        w_of = {c: 1.0 / (cnt[c] * kp) for c in range(num_classes) if cnt[c] > 0}
    else:
        w_of = {c: 1.0 / len(idx) for c in range(num_classes)}
    gen = torch.Generator().manual_seed(seed)

    def acc(w):
        for n, p in params.items():
            if p.grad is not None:
                fis[n] += w * p.grad.detach().float() ** 2

    def logp(x):
        return torch.log_softmax(model(x).float(), dim=1)[0]

    for step, i in enumerate(idx):
        x, y = dataset[int(i)]
        x = x.unsqueeze(0).to(C.DEVICE)
        w = w_of[int(y)]
        # empirical: gradient of the true label only
        if mode == "empirical":
            model.zero_grad(set_to_none=True)
            logp(x)[int(y)].backward()
            acc(w)
        # sampled: one label drawn from the model's own prediction
        elif mode == "sampled":
            lp = logp(x)
            yh = int(torch.multinomial(lp.exp().detach().cpu(), 1, generator=gen).item())
            model.zero_grad(set_to_none=True)
            lp[yh].backward()
            acc(w)
        else:
            lp = logp(x)
            pr = lp.exp().detach()
            # true Fisher: exact expectation over classes, sum_c p(c|x) * grad(log p(c|x))^2
            # (classes with p < 1e-4 are skipped: negligible contribution)
            cls = [c for c in range(pr.numel()) if pr[c].item() >= 1e-4]
            for j, c in enumerate(cls):
                model.zero_grad(set_to_none=True)
                try:
                    lp[c].backward(retain_graph=(j < len(cls) - 1))
                except RuntimeError:                                # fused op without retain_graph
                    model.zero_grad(set_to_none=True)
                    logp(x)[c].backward()
                acc(w * pr[c].item())
        if log_every and (step + 1) % log_every == 0:
            print(f"     ... Fisher {step + 1}/{len(idx)}", flush=True)
    model.zero_grad(set_to_none=True)
    return {n: f.detach() for n, f in fis.items()}


# Normalise the Fisher per parameter group to mean 1, so that groups with very different gradient
# scales (e.g. A_log vs in_proj) are regularised on a comparable scale.
def group_normalise(fis):
    groups = {}
    for n in fis:
        groups.setdefault(group_of(n), []).append(n)
    out = {}
    for g, ns in groups.items():
        mean = sum(fis[n].sum().item() for n in ns) / max(sum(fis[n].numel() for n in ns), 1)
        for n in ns:
            out[n] = fis[n] / mean if mean > 0 else fis[n]
    return out


def channel_index(model):
    """for analysis: list of (layer, direction, param name, slicer) where slicer(tensor) -> [d_inner, ...]
    gives the values belonging to each inner channel j."""
    names = {id(p): n for n, p in model.named_parameters()}
    out = []
    for l, _, m in mixers(model):
        di = m.A_log.shape[0]
        out.append((l, "s", names[id(m.in_proj.weight)], lambda t, di=di: torch.cat([t[:di], t[di:2 * di]], 1)))
        out.append((l, "s", names[id(m.out_proj.weight)], lambda t: t.t()))
        for d, conv, xp, dtp, aname, dname in _dirs(m):
            out.append((l, d, names[id(conv.weight)], lambda t: t.reshape(t.shape[0], -1)))
            out.append((l, d, names[id(xp.weight)], lambda t: t.t()))
            out.append((l, d, names[id(dtp.weight)], lambda t: t))
            out.append((l, d, names[id(getattr(m, aname))], lambda t: t))
    return out
