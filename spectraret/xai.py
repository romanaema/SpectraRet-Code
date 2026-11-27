"""Sec. 5.7, 6.5, Tables 17-18 - post-hoc comparators of SAM-X, localisation and sanity checks.

Attribution targets (the two protocols of the paper)
    "final"  log p_d(c_hat | x) of the class predicted for the unperturbed image, signed maps
    "dev"    s_d = sum of the sigmoids of the head's logits (development runs)

Input-space methods (gradient through the mask application and LSD; the Stage 1 mask itself
is computed without gradient, as in the model):
    gradient x input (Shrikumar et al., 2017), Integrated Gradients (Sundararajan et al., 2017;
    32 steps, black-image baseline = -1 in the [-1, 1] input), occlusion (Zeiler & Fergus,
    2014; 24 x 24 patches replaced by black).
Development band ranking of spatial methods:  sum_{u,v} h(u, v) sum_c |f_b(u, v, c)|.
Localisation: IoU and pointing game (J. Zhang et al., 2018) against lesion or disc masks,
with an oracle-area threshold (keep 1.5 x the mask's area) or a fraction chosen on a
validation part of the mask set (final-model repeat: 30%).
Reference maps: central disc, random, the Stage 1 mask used as a heat map.
Sanity checks (Adebayo et al., 2018): model randomisation (re-initialised Stage 2 weights)
and label randomisation (a model trained with --shuffle-labels), compared by Spearman rho;
seed-to-seed map stability (Spearman rho) and band-ranking stability (Kendall tau).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .segmentation import apply_stage1_mask


# ---------------------------------------------------------------------------------------
# differentiable forward from the input image
# ---------------------------------------------------------------------------------------
def forward_input(model, x, seg_logits=None):
    """Logits with gradient w.r.t. x (Stage 1 mask fixed, computed without gradient)."""
    if model.seg is not None:
        if seg_logits is None:
            with torch.no_grad():
                seg_logits = model.seg(x)
        x = apply_stage1_mask(x, seg_logits, model.cfg.mask_mode, model.cfg.mask_threshold)
    return model.forward_from_bands(model.bands(x))[0]


def target_score(logits_d, target: str, c_hat=None):
    if target == "final":
        return F.log_softmax(logits_d, 1).gather(1, c_hat[:, None]).squeeze(1)
    if target == "dev":
        return torch.sigmoid(logits_d).sum(1)
    raise ValueError("target must be final or dev")


@torch.no_grad()
def predicted_class(model, x, d):
    return model(x).logits[d].argmax(1)


def _seg(model, x):
    if model.seg is None:
        return None
    with torch.no_grad():
        return model.seg(x)


def grad_x_input(model, x, d, target: str = "final"):
    """Spatial map (b, H, W): sum over colour channels of x * d score / d x."""
    model.eval()
    c_hat = predicted_class(model, x, d)
    seg = _seg(model, x)
    xi = x.detach().clone().requires_grad_(True)
    s = target_score(forward_input(model, xi, seg)[d], target, c_hat).sum()
    g, = torch.autograd.grad(s, xi)
    return (xi * g).sum(1).detach()


def integrated_gradients(model, x, d, steps: int = 32, target: str = "final", baseline=None):
    """Input-space IG from the black image (-1 in [-1, 1]) by default; (b, H, W)."""
    model.eval()
    c_hat = predicted_class(model, x, d)
    seg = _seg(model, x)
    base = torch.full_like(x, -1.0) if baseline is None else baseline
    total = torch.zeros_like(x)
    for k in range(1, steps + 1):
        xk = (base + k / steps * (x - base)).detach().requires_grad_(True)
        s = target_score(forward_input(model, xk, seg)[d], target, c_hat).sum()
        total += torch.autograd.grad(s, xk)[0]
    return ((x - base) * total / steps).sum(1).detach()


@torch.no_grad()
def occlusion(model, x, d, patch: int = 24, stride: int | None = None, target: str = "final", fill: float = -1.0):
    """Score drop when a patch is replaced by black; (b, H, W) averaged over the patches
    covering each pixel."""
    model.eval()
    stride = stride or patch
    c_hat = predicted_class(model, x, d)
    seg = _seg(model, x)
    base = target_score(forward_input(model, x, seg)[d], target, c_hat)
    b, _, h, w = x.shape
    heat, count = torch.zeros(b, h, w), torch.zeros(1, h, w)
    for top in range(0, h, stride):
        for left in range(0, w, stride):
            xo = x.clone()
            xo[:, :, top:top + patch, left:left + patch] = fill
            drop = (base - target_score(forward_input(model, xo, seg)[d], target, c_hat)).cpu()
            heat[:, top:top + patch, left:left + patch] += drop[:, None, None]
            count[:, top:top + patch, left:left + patch] += 1
    return heat / count.clamp_min(1)


def samx_spatial(model, x, d, form: str = "final"):
    from .samx import samx
    return samx(model, x, form)["spatial"][:, d]


@torch.no_grad()
def band_ranking_from_spatial(heat, bands):
    """Development rule for spatial methods: score_b = sum_{u,v} h(u, v) sum_c |f_b(u, v, c)|.
    heat (b, H, W), bands (b, B, C, H, W) -> scores (b, B) (favours high-energy bands)."""
    return (heat[:, None] * bands.abs().sum(2)).sum(dim=(-1, -2))


# ---------------------------------------------------------------------------------------
# reference maps
# ---------------------------------------------------------------------------------------
def central_disc_map(h: int, w: int, radius: float = 0.25):
    """Disc of the given radius (fraction of the side) at the image centre, soft edge."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    r = (xx ** 2 + yy ** 2).sqrt() / 2
    return torch.sigmoid((radius - r) * 40)


def random_map(b: int, h: int, w: int, seed: int = 0, smooth: int = 9):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(b, 1, h, w, generator=g)
    return F.avg_pool2d(m, smooth, 1, smooth // 2, count_include_pad=False)[:, 0]


@torch.no_grad()
def stage1_mask_map(model, x, channels=None):
    """Stage 1 probabilities (max over the given channels) used as a heat map."""
    p = torch.sigmoid(model.seg(x))
    if channels is not None:
        p = p[:, list(channels)]
    return p.amax(1)


# ---------------------------------------------------------------------------------------
# localisation metrics
# ---------------------------------------------------------------------------------------
def _resize_map(heat, size):
    if tuple(heat.shape[-2:]) == tuple(size):
        return heat
    return F.interpolate(heat[:, None].float(), size=size, mode="bilinear", align_corners=False)[:, 0]


def topk_mask(heat, k: int):
    flat = heat.flatten()
    k = int(min(max(k, 1), flat.numel()))
    thr = flat.topk(k).values[-1]
    return heat >= thr


def iou(pred, gt):
    inter = (pred & gt).sum().item()
    union = (pred | gt).sum().item()
    return inter / union if union else float("nan")


def oracle_area_iou(heat, gt, factor: float = 1.5):
    """Keep the factor x area(gt) highest pixels of the map (development protocol)."""
    return iou(topk_mask(heat, int(round(factor * gt.sum().item()))), gt)


def fraction_iou(heat, gt, frac: float):
    return iou(topk_mask(heat, int(round(frac * heat.numel()))), gt)


def pointing_game(heat, gt, tolerance: int = 0):
    """Hit when the map's maximum lies on (or within `tolerance` pixels of) the mask."""
    if gt.sum() == 0:
        return float("nan")
    i = int(heat.flatten().argmax())
    y, x = divmod(i, heat.shape[-1])
    if tolerance <= 0:
        return float(gt[y, x])
    y0, y1 = max(0, y - tolerance), y + tolerance + 1
    x0, x1 = max(0, x - tolerance), x + tolerance + 1
    return float(gt[y0:y1, x0:x1].any())


def choose_fraction(maps, masks, grid=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)):
    """Pixel fraction maximising the mean IoU on the validation part of a mask set."""
    best, best_v = grid[0], -1.0
    for f in grid:
        v = np.nanmean([fraction_iou(h, g, f) for h, g in zip(maps, masks)])
        if v > best_v:
            best, best_v = f, v
    return best, best_v


def localisation_scores(heats, masks, mode: str = "oracle", frac: float | None = None, tolerance: int = 0,
                        sign: str = "pos"):
    """Per-image IoU and pointing-game hits. heats (n, h, w) any resolution; masks (n, H, W) bool.
    sign: pos (evidence for the predicted class) | abs."""
    ious, hits = [], []
    for h, g in zip(heats, masks):
        h = _resize_map(h[None], g.shape)[0]
        h = h.clamp_min(0) if sign == "pos" else h.abs()
        ious.append(oracle_area_iou(h, g) if mode == "oracle" else fraction_iou(h, g, frac))
        hits.append(pointing_game(h, g, tolerance))
    return np.array(ious, float), np.array(hits, float)


# ---------------------------------------------------------------------------------------
# sanity and stability checks
# ---------------------------------------------------------------------------------------
def spearman_maps(a, b):
    """Mean Spearman rank correlation between paired maps (absolute values, Adebayo et al.)."""
    from scipy.stats import spearmanr
    out = []
    for x, y in zip(a, b):
        r = spearmanr(np.abs(np.asarray(x).ravel()), np.abs(np.asarray(y).ravel())).correlation
        out.append(r)
    return np.array(out, float)


def kendall_rankings(a, b):
    """Kendall tau between paired band rankings / profiles."""
    from scipy.stats import kendalltau
    return np.array([kendalltau(np.asarray(x), np.asarray(y)).correlation for x, y in zip(a, b)], float)


def randomised_copy(model, seed: int = 0):
    """Model randomisation: Stage 2 trainable modules re-initialised (frozen ImageNet CNN and
    the fixed Stage 1 kept), i.e. the learned part of the classifier destroyed."""
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    seg_ids = {id(s) for s in m.seg.modules()} if m.seg is not None else set()
    for mod in m.modules():
        own = [p for p in mod.parameters(recurse=False) if p.requires_grad]
        if id(mod) in seg_ids or not own:
            continue
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
        else:                                           # bare parameters (band embedding, ...)
            with torch.no_grad():
                for p in own:
                    p.normal_(0, 0.02)
    return m.eval()


def time_method(fn, *args, repeats: int = 1):
    """CPU milliseconds per image of an attribution call on a batch."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = fn(*args)
    n = args[1].shape[0]
    return out, 1000 * (time.perf_counter() - t0) / (repeats * n)
