"""
train_mambacl.py -- Mamba-CL (Cheng, Lu, He, Zhang, Yang, Wang, Zhang & Gao, "Mamba-CL: Optimizing Selective State Space Model in
Null Space for Continual Learning", IJCV / arXiv 2411.15469; official code github.com/zugexiaodui/mamba-cl,
train_eval.py + utils/mod_adam.py + utils/mamba_block.py), re-implemented on the shared pipeline for Vim-B
(the paper reports Mamba-CL on Vim too, Table 4), so splits, orders, seeds, metrics and resume are identical
to all other methods.

What is trained (official --training_string head x_proj out_proj.weight A_log):
  x_proj (delta / B / C rows) and A_log of every SSM, in BOTH scan directions of bidirectional Vim
  (x_proj, x_proj_b, A_log, A_b_log), out_proj.weight, and the classifier. Everything else is frozen.
  The model runs in eval mode while training (official set_model_mode: only the listed modules train,
  so drop-path etc. are off).

Null-space projection of the UPDATE (official ModAdam: the Adam step, weight decay included, is multiplied by
a projector before it is added to the weight), for task t > 1, per layer and per direction:
  delta rows of x_proj   update @ P_X      X  = SSM input u (after conv1d + SiLU), [tokens, d_inner]
  C rows of x_proj       update @ P_X
  B rows of x_proj       update @ P_dX     dX = delta @ u^T per image, [d_inner, d_inner]  (official
                                           interm_reader_B input)
  A_log                  P_A @ update      covariance of delta over tokens, [d_inner, d_inner]
                                           (official interm_reader_A: rows = tokens, columns = channels)
  out_proj.weight        update @ P_out    input of out_proj (= (y_fwd + flip(y_bwd)) / 2), shared
Covariances (official get_interm_tensor_dict): per batch Z^T Z / rows, summed over batches of the task's
training images (eval transform), summed over tasks (null_interm_accum = sum).
Projector (official get_update_projection_dict): SVD; the "approximately zero" singular values are found by
the official adaptive threshold (max 2nd difference of the Gaussian-smoothed spectrum, sigma 10, for >= 128
values); P = V0^T V0 / ||V0^T V0||_F ; relaxed P' = eta P + (1 - eta) I, eta = 0.95 (all benchmarks except
10-split ImageNet-R).

Classifier (official separate heads): a new linear head per domain, trained with lr x 50; heads of earlier
domains are kept frozen; inference without domain id concatenates all heads -> prediction = argmax over
(domain, class) mod C (= max over domain heads per class).

Recipe (paper / official): Adam (L2 weight decay 5e-5), lr 2e-4 (head 1e-2), 50 passes over the data
(official 10 epochs x expand_times 5) with the learning rate x0.1 after 25 and 40 passes, plain CE.
Pipeline conventions shared by all baselines: 224 px input of the Vim weights, the common augmentation
(AUG=1) instead of AutoAugment, batch 64 instead of 200 (GPU memory of full back-propagation through Vim-B;
BATCH=128 possible on 80 GB), and the epoch with the best validation macro-F1 of the current domain is kept.

  python train_mambacl.py CASE=breast ORDER=1 SEED=0
  python train_mambacl.py CASE=breast ORDER=1 SEED=0 EPOCHS=2 TAG=smoke
  ETA=1.0 -> strict null space ; NULL=0 -> no projection (= "Mamba-Seq" baseline of the paper)
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C
import dywm_core as D

_PROJ = {}        # id(method) -> projectors (rebuilt from the covariances after a resume; not pickled)


# ---------------------------------------------------------------- optimizer with projected updates
class ProjAdam(torch.optim.Optimizer):
    """torch.optim.Adam (L2 weight decay, no amsgrad) whose final update of selected parameters is projected:
    update <- proj_fn(update) (official ModAdam)."""

    def __init__(self, params, lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8, proj_fns=None):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=betas, eps=eps))
        self.proj_fns = proj_fns or {}

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if g["weight_decay"]:
                    grad = grad.add(p, alpha=g["weight_decay"])
                st = self.state[p]
                if not st:
                    st["step"] = torch.zeros((), dtype=torch.float32)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                k = float(st["step"])
                st["exp_avg"].lerp_(grad, 1 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
                denom = (st["exp_avg_sq"] / (1 - b2 ** k)).sqrt_().add_(g["eps"])
                # the complete Adam update (bias-corrected), computed exactly as torch.optim.Adam
                upd = st["exp_avg"] / denom * (-g["lr"] / (1 - b1 ** k))
                # project the update into the null space of the old tasks' features (if a projector exists)
                fn = self.proj_fns.get(id(p))
                if fn is not None:
                    upd = fn(upd)
                p.add_(upd)
        return None

    def n_steps(self):
        for st in self.state.values():
            if "step" in st:
                return int(st["step"])
        return 0


# ---------------------------------------------------------------- SSM features
# Fused CUDA kernel if available, otherwise a slow reference loop (CPU tests).
def _scan(u, delta, A, Bm, Cm, Dv, z):
    """selective scan y = SSM(u) (+ D u) * silu(z); u, delta, z [B, d, L]; Bm, Cm [B, N, L]; A [d, N]."""
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        if u.is_cuda:
            return selective_scan_fn(u.contiguous(), delta.contiguous(), A.contiguous(), Bm.contiguous(),
                                     Cm.contiguous(), Dv, z.contiguous(), None, False)
    except ImportError:
        pass
    x = torch.zeros(u.shape[0], u.shape[1], A.shape[1], device=u.device, dtype=u.dtype)
    ys = []
    for i in range(u.shape[2]):
        x = torch.exp(delta[:, :, i, None] * A) * x + delta[:, :, i, None] * Bm[:, None, :, i] * u[:, :, i, None]
        ys.append((x * Cm[:, None, :, i]).sum(-1))
    y = torch.stack(ys, -1)
    if Dv is not None:
        y = y + u * Dv[None, :, None]
    return y * F.silu(z)


@torch.no_grad()
def ssm_covariances(model, loader):
    """{(l, d, 'X'|'dX'|'A'): [di, di], (l, 'out'): [di, di]} summed over batches (official recipe)."""
    mix = D.mixers(model)
    cov = {}

    def add(key, Z):
        Z = Z.float()
        c = (Z.T @ Z) / Z.shape[0]
        cov[key] = c if key not in cov else cov[key] + c

    def make(l, m):
        def pre(mod, args, kwargs=None):
            h = args[0] if args else kwargs.get("hidden_states")
            Bsz, L, _ = h.shape
            di = m.A_log.shape[0]
            xz = h @ m.in_proj.weight.t() + (m.in_proj.bias if m.in_proj.bias is not None else 0)
            x, z = xz[..., :di].transpose(1, 2), xz[..., di:2 * di].transpose(1, 2)      # B, di, L
            ys = []
            for d, conv, xp, dtp, aname, dname in D._dirs(m):
                xx, zz = (x, z) if d == "f" else (x.flip(-1), z.flip(-1))
                k = conv.weight.shape[-1]
                u = F.silu(F.conv1d(xx, conv.weight, conv.bias, padding=k - 1, groups=di)[..., :L])   # B, di, L
                xdbl = u.transpose(1, 2) @ xp.weight.t()                                  # B, L, r+2N
                r, N = dtp.weight.shape[1], getattr(m, aname).shape[1]
                delta = F.softplus(xdbl[..., :r] @ dtp.weight.t() + dtp.bias)            # B, L, di
                # feature covariances: X (SSM input), A (Delta over tokens), dX (Delta @ u per image)
                add((l, d, "X"), u.transpose(1, 2).reshape(-1, di))
                add((l, d, "A"), delta.reshape(-1, di))
                add((l, d, "dX"), (delta.transpose(1, 2) @ u.transpose(1, 2)).reshape(-1, di))
                A = -torch.exp(getattr(m, aname).float())
                Bm = xdbl[..., r:r + N].transpose(1, 2)
                Cm = xdbl[..., r + N:r + 2 * N].transpose(1, 2)
                Dv = getattr(m, dname).float() if hasattr(m, dname) else None
                y = _scan(u.float(), delta.transpose(1, 2).float(), A, Bm.float(), Cm.float(), Dv, zz.float())
                ys.append(y if d == "f" else y.flip(-1))
            # input of out_proj: mean of the forward and the (re-flipped) backward scan output
            yo = sum(ys) / len(ys)                                                       # B, di, L
            add((l, "out"), yo.transpose(1, 2).reshape(-1, di))
        return pre

    hooks = [m.register_forward_pre_hook(make(l, m), with_kwargs=True) for l, _, m in mix]
    model.eval()
    try:
        for xb, _ in loader:
            model(xb.to(C.DEVICE))
    finally:
        for h in hooks:
            h.remove()
    return cov


def adaptive_threshold(svals):
    """official get_update_projection_dict.adaptive_threshold (offset 0): True = null-space direction"""
    import scipy.ndimage
    points = svals.cpu().numpy()
    if len(points) >= 128:
        fil = scipy.ndimage.gaussian_filter1d(points, sigma=10)
        d1 = fil[:-1] - fil[1:]
        d2 = d1[:-1] - d1[1:]
        drop = int(len(points) * 0.03 / 2)
        valid = d2[drop:-drop]
        thres = points[np.argmax(valid) + int((len(points) - len(valid)) / 2)]
    else:
        d1 = points[:-1] - points[1:]
        d2 = d1[:-1] - d1[1:]
        thres = points[np.argmax(d2) + int((len(points) - len(d2)) / 2)]
    i_thres = np.arange(len(points))[points >= thres].max()
    zero = np.zeros(len(points), dtype=bool)
    zero[i_thres:] = True
    return torch.from_numpy(zero)


# Null-space projector from the SVD of an accumulated covariance, relaxed towards the identity by eta.
def projector(cov, eta):
    _, S, Vt = torch.linalg.svd(cov.double().to(C.DEVICE), full_matrices=True)
    zero = adaptive_threshold(S).to(S.device)
    basis = Vt[zero]
    P = basis.T @ basis
    P = P / torch.norm(P)
    P = eta * P + (1 - eta) * torch.eye(P.shape[0], device=P.device, dtype=P.dtype)
    return P.float(), int(zero.sum())


# ---------------------------------------------------------------- method
class MambaCL(C.CLMethod):
    name = "mambacl"
    TRAIN_KEYS = ("x_proj", "A_log", "A_b_log", "out_proj.weight", "head")

    def __init__(self, cfg):
        self.cfg = cfg
        self.Q = None              # accumulated covariances (CPU, float32)
        self.heads = []            # (weight, bias) of every finished domain
        self.null_dims = {}
        self.t, self.opt, self.nb = 0, None, 1

    def hparams(self):
        c = self.cfg
        return {"backbone": "Vim-B (ImageNet-1k)", "trained": "x_proj, A_log (both directions), out_proj.weight, "
                "per-domain heads", "optimizer": "Adam (L2) with null-space projected updates",
                "lr": c["LR"], "lr_head": c["LR"] * c["HEAD_LR_SCALE"], "wd": c["WD"], "epochs": c["EPOCHS"],
                "lr_decay_at_epochs": self._milestones(), "batch": c["BATCH"], "null_space": bool(c["NULL"]),
                "eta": c["ETA"], "threshold": "official adaptive (max 2nd difference, gaussian sigma 10)",
                "projector_normalisation": "P / ||P||_F (official)"}

    def _milestones(self):
        return [int(round(f * self.cfg["EPOCHS"])) for f in (0.5, 0.8)]        # official 5, 8 of 10

    def setup(self, domains, loaders, classes, res_dir):
        self.domains, self.loaders = domains, loaders

    def _proj(self):
        return _PROJ.setdefault(id(self), {})

    def _build_projectors(self):
        P = self._proj()
        P.clear()
        if not self.cfg["NULL"] or self.Q is None:
            return
        t0 = time.time()
        for k, q in self.Q.items():
            P[k], self.null_dims[str(k)] = projector(q, self.cfg["ETA"])
        dims = list(self.null_dims.values())
        print(f" [Mamba-CL] {len(P)} projectors (eta {self.cfg['ETA']}), null-space dims min/median/max "
              f"{min(dims)}/{int(np.median(dims))}/{max(dims)} of {next(iter(self.Q.values())).shape[0]} "
              f"({time.time() - t0:.0f} s)")

    def begin_task(self, model, t, domain, loaders):
        self.t, self.nb = t, max(len(loaders["train"]), 1)
        if t > 0 and self.cfg["NULL"] and not self._proj():
            self._build_projectors()                        # after a resume: projectors are not pickled
        for n, p in model.named_parameters():
            p.requires_grad_(any(k in n for k in self.TRAIN_KEYS))
        model.head.reset_parameters()                       # official: a fresh classifier for every task
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f" [Mamba-CL] domain {t + 1}: training {n_tr:,} parameters "
              f"({'null-space projected' if t > 0 and self.cfg['NULL'] else 'unconstrained'})")

    def make_optimizer(self, model, lr):
        c = self.cfg
        head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head")]
        back = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
        fns = {}
        P = self._proj()
        if self.t > 0 and P:
            for l, _, m in D.mixers(model):
                for d, conv, xp, dtp, aname, dname in D._dirs(m):
                    r, N = dtp.weight.shape[1], getattr(m, aname).shape[1]
                    PX, PdX, PA = P[(l, d, "X")], P[(l, d, "dX")], P[(l, d, "A")]

                    # x_proj rows: delta and C rows use P_X, B rows use P_dX
                    def fx(u, PX=PX, PdX=PdX, r=r, N=N):
                        return torch.cat([u[:r] @ PX, u[r:r + N] @ PdX, u[r + N:] @ PX], 0)
                    fns[id(xp.weight)] = fx
                    fns[id(getattr(m, aname))] = (lambda u, PA=PA: PA @ u)
                fns[id(m.out_proj.weight)] = (lambda u, Po=P[(l, "out")]: u @ Po)
        self.opt = ProjAdam([{"params": back, "lr": lr}, {"params": head, "lr": lr * c["HEAD_LR_SCALE"]}],
                            lr=lr, weight_decay=c["WD"], proj_fns=fns)
        for g in self.opt.param_groups:
            g["base_lr"] = g["lr"]
        return self.opt

    def train_mode(self, model):
        model.eval()                                        # official: frozen modules (and drop-path) in eval
        if self.opt is not None:                            # multistep decay, robust to a mid-task resume
            # epoch from the optimizer step count, so the LR decay is also right after a mid-task resume
            epoch = self.opt.n_steps() // self.nb + 1
            f = 0.1 ** sum(1 for m in self._milestones() if epoch - 1 >= m)
            if abs(self.opt.param_groups[0]["lr"] - self.opt.param_groups[0]["base_lr"] * f) > 1e-15:
                print(f" [Mamba-CL] epoch {epoch}: learning rate x{f:g} -> backbone "
                      f"{self.opt.param_groups[0]['base_lr'] * f:.2e}, head {self.opt.param_groups[1]['base_lr'] * f:.2e}")
            for g in self.opt.param_groups:
                g["lr"] = g["base_lr"] * f

    def end_task(self, model, t, domain, loaders, is_last):
        # keep this domain's head (frozen) for domain-agnostic inference
        self.heads.append((model.head.weight.detach().clone(),
                           None if model.head.bias is None else model.head.bias.detach().clone()))
        for p in model.parameters():
            p.requires_grad_(False)
        if is_last or not self.cfg["NULL"]:
            return
        t0 = time.time()
        cov = ssm_covariances(model, loaders["train_noaug"])
        cov = {k: v.cpu() for k, v in cov.items()}
        # accumulate the covariances over tasks, then rebuild all projectors
        self.Q = cov if self.Q is None else {k: self.Q[k] + cov[k] for k in cov}
        print(f" [Mamba-CL] domain {t + 1}: {len(cov)} feature covariances accumulated ({time.time() - t0:.0f} s)")
        self._build_projectors()

    def forward_eval(self, model, x):
        if len(self.heads) <= self.t:                       # current domain still training: its own head
            return model(x)
        feat = {}
        h = model.head.register_forward_pre_hook(lambda mod, a: feat.__setitem__("f", a[0]))
        try:
            model(x)
        finally:
            h.remove()
        f = feat["f"]
        # all domain heads on the shared features; per class the maximum over domains
        logits = torch.stack([F.linear(f, w, b) for w, b in self.heads], 1)      # B, n_domains, C
        return logits.max(1)[0]


if __name__ == "__main__":
    defaults = dict(C.COMMON_DEFAULTS)
    defaults.update({"BACKBONE": "vim_base", "RECIPE": "paper", "AUG": True, "OPT": "projadam", "CW": False,
                     "LR": 2e-4, "HEAD_LR_SCALE": 50.0, "WD": 5e-5, "BATCH": 64, "EPOCHS": 50, "PATIENCE": 1000,
                     "NULL": True, "ETA": 0.95, "SAVE_TASK_CKPT": False})
    cfg = C.parse_cli(defaults)
    if not str(cfg["BACKBONE"]).startswith("vim"):
        raise SystemExit("Mamba-CL needs a Vision Mamba backbone (BACKBONE=vim_base)")
    m = MambaCL(cfg)
    if not cfg["NULL"]:
        m.name = "mambacl_seq"
    C.run_sequence(m, cfg)
