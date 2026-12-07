"""Per-AOV losses for multi-channel 3D Gaussian fitting.

All inputs are tensors of shape [B, H, W, C] (B = 1 by default). Predictions
flow from `rasterization()` AFTER per-Gaussian activation has already been
applied (see `gs_model.activate_aov_features`):
  rgb_pred       : [B, H, W, 3]   (post-SH evaluation, already in [0,1] range)
  alpha_pred     : [B, H, W, 1]   (rasterization render_alphas)
  depth_pred     : [B, H, W, 1]   (last channel of render_colors when render_mode='RGB+ED')
  aov_pred       : [B, H, W, 9]   (alpha-blend of per-Gaussian-activated AOVs)

`aov_pred` is therefore in the activated domain — sigmoid-AOVs are already in
[0, alpha_pred] (since they're the alpha-weighted sum of per-Gaussian [0,1]
values), and the normal channel is the alpha-weighted sum of per-Gaussian unit
normals (length ≤ alpha_pred). This matches what the C++ GSR path tracer
produces at each pixel.

Each loss is masked to the GT foreground (alpha_gt) — pixels outside the
foreground are ignored except for the alpha loss itself, which compares the
full alpha maps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def _to_bchw(x: torch.Tensor) -> torch.Tensor:
    """[B,H,W,C] -> [B,C,H,W]."""
    return x.permute(0, 3, 1, 2).contiguous()


def _safe_sum_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean over pixels where mask>0; returns 0 if no pixels."""
    m = mask.clamp_min(0.0)
    denom = m.sum().clamp_min(eps)
    return (x * m).sum() / denom


def _try_fused_ssim(pred_bchw: torch.Tensor, gt_bchw: torch.Tensor) -> Optional[torch.Tensor]:
    """Use fused_ssim if available; return None if not."""
    try:
        from fused_ssim import fused_ssim
    except ImportError:
        return None
    return fused_ssim(pred_bchw, gt_bchw, padding="valid")


def _ssim_fallback(pred_bchw: torch.Tensor, gt_bchw: torch.Tensor) -> torch.Tensor:
    """Plain Gaussian-window SSIM, used when fused_ssim is not available.

    Cheap but a bit slower than fused_ssim; sufficient for our dataset size.
    """
    K = 11
    sigma = 1.5
    coords = torch.arange(K, dtype=pred_bchw.dtype, device=pred_bchw.device) - (K - 1) / 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, -1)
    win_x = g.view(1, 1, 1, K)
    win_y = g.view(1, 1, K, 1)

    def blur(t: torch.Tensor) -> torch.Tensor:
        C = t.shape[1]
        wx = win_x.expand(C, 1, 1, K)
        wy = win_y.expand(C, 1, K, 1)
        t = F.conv2d(t, wx, padding=(0, K // 2), groups=C)
        return F.conv2d(t, wy, padding=(K // 2, 0), groups=C)

    mu1 = blur(pred_bchw)
    mu2 = blur(gt_bchw)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12 = mu1 * mu2
    var1 = blur(pred_bchw ** 2) - mu1_sq
    var2 = blur(gt_bchw ** 2) - mu2_sq
    cov = blur(pred_bchw * gt_bchw) - mu12
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu12 + C1) * (2 * cov + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (var1 + var2 + C2))
    return ssim_map.mean()


def ssim(pred_bhwc: torch.Tensor, gt_bhwc: torch.Tensor) -> torch.Tensor:
    """Mean SSIM over the batch, returns a scalar in [0, 1]."""
    pred_bchw = _to_bchw(pred_bhwc)
    gt_bchw = _to_bchw(gt_bhwc)
    s = _try_fused_ssim(pred_bchw, gt_bchw)
    if s is None:
        s = _ssim_fallback(pred_bchw, gt_bchw)
    return s


def l1_ssim_loss(pred: torch.Tensor, gt: torch.Tensor, ssim_lambda: float = 0.2) -> torch.Tensor:
    """0.8 * L1 + 0.2 * (1 - SSIM) — same convention as gsplat's simple_trainer."""
    l1 = F.l1_loss(pred, gt)
    s = 1.0 - ssim(pred, gt)
    return torch.lerp(l1, s, ssim_lambda)


def masked_l1(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _safe_sum_mean((pred - gt).abs(), mask)


def masked_depth_l1(
    depth_pred: torch.Tensor, depth_gt: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    """Plain masked L1 on depth.

    Direct L1 (instead of inverse-depth L1) because our object-centric scenes
    have a narrow GT depth range (e.g. [3, 5] for a model normalized to a unit
    cube viewed at radius 4). Inverse depth blows up when `render_mode="ED"`
    produces near-zero depth at foreground pixels with weak alpha-pred — a
    handful of such outliers can swamp the rest of the loss.
    """
    return _safe_sum_mean((depth_pred - depth_gt).abs(), mask)


def normal_variance_loss(
    n_pred: torch.Tensor,
    n_gt: torch.Tensor,
    alpha_pred: torch.Tensor,
    mask: torch.Tensor,
    cosine_weight: float = 0.0,
    alpha_floor: float = 1e-3,
) -> torch.Tensor:
    """Per-Gaussian L2-to-GT, expressed via the rasterized blend outputs.

    Derivation: with per-Gaussian unit normals (enforced by
    `gs_model.activate_aov_features`) and unit GT, the per-pixel
    alpha-weighted average of `‖n_i − n_gt‖²` is
        ⟨‖n_i − n_gt‖²⟩_w  =  (1/α) Σ_i w_i (2 − 2 n_i·n_gt)
                          =  2 − 2 (pred · n̂_gt) / α_pred,
    where `pred = Σ w_i n_i` is the blended normal output and
    `α_pred = Σ w_i` is the blended alpha. So the second-moment loss costs
    nothing extra beyond the existing rasterization outputs.

    Why this is stronger than the prior alignment loss:

      Alignment `1 − pred · n̂_gt` is a *first-moment* check — it asks only
      whether the alpha-weighted MEAN per-Gaussian direction matches GT.
      Two Gaussians at ±60° from GT have mean = GT and pass alignment, but
      they're 60° wrong individually. The variance form sees them as 1.0
      penalty. For path tracing this matters: each ray samples a single
      Gaussian's normal, so per-pixel variance directly = render noise.

    Properties:
      * Range [0, 4] per pixel (vs alignment's [0, 1]) — recommend halving
        the `w_normal` default to compensate.
      * Gradient w.r.t. pred is `-2 n̂_gt / α_pred`, which diverges as
        α_pred → 0; this naturally amplifies gradients at silhouette /
        high-frequency boundaries, which subsumes the densification driver
        the old `cosine_weight` term provided.
      * Insensitive to alpha mismatch: when n_i are all aligned with GT,
        the loss is 0 regardless of α_pred. Coverage is supervised by the
        separate alpha L1 loss.

    Optional `cosine_weight` adds a `1 − cos(p̂red, n̂_gt)` term as
    additional ablation flexibility (default 0 = disabled, since the
    variance term already provides boundary amplification).

    `alpha_floor` clamps the divisor to avoid 0/0 at fully-background
    pixels (filtered out by `mask` anyway, but keeps autograd well-defined).
    """
    n_gt_unit = F.normalize(n_gt, dim=-1, eps=1e-6)
    a = alpha_pred.clamp_min(alpha_floor)
    align_mean = (n_pred * n_gt_unit).sum(dim=-1, keepdim=True) / a
    err = 2.0 - 2.0 * align_mean       # ⟨‖n_i − n_gt‖²⟩_w, in [0, 4]

    if cosine_weight > 0.0:
        n_pred_unit = F.normalize(n_pred, dim=-1, eps=1e-6)
        cos_dir = (n_pred_unit * n_gt_unit).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        err = err + cosine_weight * (1.0 - cos_dir)

    return _safe_sum_mean(err, mask)


@dataclass
class LossWeights:
    rgb: float = 1.0
    alpha: float = 1.0
    depth: float = 0.5
    albedo: float = 1.0
    roughness: float = 0.5
    metallic: float = 0.5
    ior_level: float = 0.25
    # Variance-around-GT normal loss has range [0, 4] (vs old alignment's
    # [0, 1]). Default halved from 1.0 to keep effective gradient magnitude
    # in the same ballpark; user-tunable.
    normal: float = 0.5
    # Optional ablation knob: adds a 1 − cos(p̂red, n̂_gt) term on top of
    # the variance loss. Subsumed by the variance form's intrinsic 1/α
    # boundary amplification — leave at 0 unless you're testing.
    normal_cosine: float = 0.0


@dataclass
class MultiAOVLossOut:
    total: torch.Tensor
    components: Dict[str, torch.Tensor]


def compute_multi_aov_loss(
    *,
    rgb_pred: Optional[torch.Tensor],   # [B,H,W,3] or None when use_rgb=False
    alpha_pred: torch.Tensor,           # [B,H,W,1]
    depth_pred: torch.Tensor,           # [B,H,W,1]
    aov_pred: torch.Tensor,             # [B,H,W,9] already-activated (per-Gaussian sigmoid / normalize, then blended)
    rgb_gt: Optional[torch.Tensor],
    alpha_gt: torch.Tensor,
    depth_gt: torch.Tensor,
    albedo_gt: torch.Tensor,
    roughness_gt: torch.Tensor,
    metallic_gt: torch.Tensor,
    ior_level_gt: torch.Tensor,
    normal_gt: torch.Tensor,
    weights: LossWeights,
    aov_indices: Dict[str, slice],
    ssim_lambda: float = 0.2,
) -> MultiAOVLossOut:
    """Compute the weighted total loss + per-component breakdown."""
    # Foreground mask: union of GT and pred alpha. Use GT alpha as primary;
    # multiplying by pred-alpha pulls predicted alpha toward 1 inside the GT
    # mask (helps silhouette refinement) without leaking material loss into
    # background pixels.
    mask = alpha_gt  # [B,H,W,1]

    comps: Dict[str, torch.Tensor] = {}

    # --- Alpha (always supervised) ---
    comps["alpha"] = weights.alpha * F.l1_loss(alpha_pred, alpha_gt)

    # --- Depth ---
    comps["depth"] = weights.depth * masked_depth_l1(depth_pred, depth_gt, mask)

    # --- AOV channels ---
    # `aov_pred` is already activated (sigmoid for [0,1] AOVs / per-prim
    # unit-normalized for the normal) before being blended by gsplat — see
    # `gs_model.activate_aov_features`. Slice directly here.
    albedo_pred = aov_pred[..., aov_indices["albedo"]]
    roughness_pred = aov_pred[..., aov_indices["roughness"]]
    metallic_pred = aov_pred[..., aov_indices["metallic"]]
    ior_pred = aov_pred[..., aov_indices["ior_level"]]
    normal_pred = aov_pred[..., aov_indices["normal_world"]]

    comps["albedo"] = weights.albedo * l1_ssim_loss(
        albedo_pred * mask, albedo_gt * mask, ssim_lambda)
    comps["roughness"] = weights.roughness * masked_l1(roughness_pred, roughness_gt, mask)
    comps["metallic"] = weights.metallic * masked_l1(metallic_pred, metallic_gt, mask)
    comps["ior_level"] = weights.ior_level * masked_l1(ior_pred, ior_level_gt, mask)
    comps["normal"] = weights.normal * normal_variance_loss(
        normal_pred, normal_gt, alpha_pred, mask, cosine_weight=weights.normal_cosine)

    # --- RGB (optional) ---
    if rgb_pred is not None and rgb_gt is not None:
        comps["rgb"] = weights.rgb * l1_ssim_loss(
            rgb_pred * mask, rgb_gt * mask, ssim_lambda)

    total = sum(comps.values())
    return MultiAOVLossOut(total=total, components=comps)
