"""Visualization helpers for checkpoint dumps.

Renders a few views and writes one PNG per view containing a 2-row strip:
top row = predictions, bottom row = ground truth, columns = channels.
Used by `gs_train.py` after each `--save_every` boundary.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from gsplat.rendering import rasterization

from gs_dataset import MultiAOVDataset, View
from gs_model import AOV_FEATURE_DIM, AOV_INDICES, activate_aov_features, assemble_sh_colors


# ---------------------------------------------------------------------------
# Rendering (no-grad)
# ---------------------------------------------------------------------------

@torch.no_grad()
def render_view(
    splats: torch.nn.ParameterDict,
    view: View,
    use_rgb: bool,
    sh_degree: Optional[int],
) -> Dict[str, torch.Tensor]:
    """Forward pass without gradients. Returns CPU tensors of shape [H, W, C].

    Activations are applied PER-GAUSSIAN before rasterization (see
    `gs_model.activate_aov_features`), so the rasterized AOVs are already
    in their valid domain — no post-blend sigmoid / normalize needed.
    """
    means = splats["means"]
    scales = torch.exp(splats["scales"])
    quats = F.normalize(splats["quats"], dim=-1, eps=1e-8)
    opacities = torch.sigmoid(splats["opacities"])

    viewmat = torch.linalg.inv(view.c2w).unsqueeze(0)
    K = view.K.unsqueeze(0)
    H, W = view.H, view.W

    rgb_pred: Optional[torch.Tensor] = None
    if use_rgb:
        sh = assemble_sh_colors(splats)
        rgb_render, _, _ = rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=sh, viewmats=viewmat, Ks=K,
            width=W, height=H, sh_degree=sh_degree,
            render_mode="RGB+ED", packed=False,
        )
        rgb_pred = rgb_render[0, ..., :3].clamp(0.0, 1.0)

    aov_features_activated = activate_aov_features(splats)             # [N, 9]
    aov_render, alpha_aov, _ = rasterization(
        means=means, quats=quats, scales=scales, opacities=opacities,
        colors=aov_features_activated,
        viewmats=viewmat, Ks=K,
        width=W, height=H, sh_degree=None,
        render_mode="RGB+ED", packed=False,
    )
    aov_pred = aov_render[0, ..., :AOV_FEATURE_DIM]                    # [H,W,9]
    depth_pred = aov_render[0, ..., AOV_FEATURE_DIM:AOV_FEATURE_DIM + 1]
    alpha_pred = alpha_aov[0]                                          # [H,W,1]

    # AOVs are already in activated space (alpha-premultiplied). Normal here
    # is the alpha-weighted sum of per-Gaussian unit normals — length ≤ alpha.
    # Keeping it as-is matches what the C++ path tracer's preview produces.
    out: Dict[str, torch.Tensor] = {
        "alpha":     alpha_pred.detach().cpu(),
        "depth":     depth_pred.detach().cpu(),
        "albedo":    aov_pred[..., AOV_INDICES["albedo"]].detach().cpu(),
        "roughness": aov_pred[..., AOV_INDICES["roughness"]].detach().cpu(),
        "metallic":  aov_pred[..., AOV_INDICES["metallic"]].detach().cpu(),
        "ior_level": aov_pred[..., AOV_INDICES["ior_level"]].detach().cpu(),
        "normal":    aov_pred[..., AOV_INDICES["normal_world"]].detach().cpu(),
    }
    if rgb_pred is not None:
        out["rgb"] = rgb_pred.detach().cpu()
    return out


# ---------------------------------------------------------------------------
# Image conversion helpers
# ---------------------------------------------------------------------------

def _to_visual_rgb(arr: np.ndarray, vmin: float = 0.0, vmax: float = 1.0) -> np.ndarray:
    """[H,W,C] float -> [H,W,3] float in [0,1]. C=1 broadcast to grayscale."""
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    a = (arr - vmin) / max(vmax - vmin, 1e-9)
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def _depth_to_visual(depth: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    """Normalize depth by foreground percentiles -> [H,W,3] float in [0,1]."""
    fg = depth[fg_mask[..., 0] > 0.5]
    if fg.size == 0:
        return _to_visual_rgb(depth, 0.0, 1.0)
    vmin = float(np.percentile(fg, 1))
    vmax = float(np.percentile(fg, 99))
    if vmax <= vmin:
        vmin, vmax = float(fg.min()), float(fg.max() + 1e-3)
    return _to_visual_rgb(depth, vmin=vmin, vmax=vmax)


def _normal_to_visual(normal: np.ndarray) -> np.ndarray:
    """Map signed normal [-1,1]^3 to [H,W,3] in [0,1]."""
    return _to_visual_rgb(0.5 * (normal + 1.0), vmin=0.0, vmax=1.0)


def _composite(visual: np.ndarray, alpha: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Alpha-composite a [H,W,3] visual against a single bg color.

    `visual`: [H,W,3] float in [0,1]
    `alpha` : [H,W,1] float in [0,1]
    `bg`    : [3]      float in [0,1]
    """
    a = np.clip(alpha, 0.0, 1.0)
    return visual * a + bg.reshape(1, 1, 3) * (1.0 - a)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def _resize_uint8(img: np.ndarray, size: int) -> np.ndarray:
    """Resize [H,W,3] uint8 to size x size via cheap nearest-neighbor.

    Avoids a Pillow / cv2 dep; quality is fine for thumbnails.
    """
    if size <= 0:
        return img
    H, W = img.shape[:2]
    if H == size and W == size:
        return img
    yi = (np.arange(size) * H / size).astype(np.int64)
    xi = (np.arange(size) * W / size).astype(np.int64)
    return img[np.ix_(yi, xi)].copy()


# ---------------------------------------------------------------------------
# Per-view grid + multi-view dump
# ---------------------------------------------------------------------------

def _build_view_grid(
    view: View,
    preds: Dict[str, torch.Tensor],
    resize_to: int,
    bg_color: np.ndarray,
) -> np.ndarray:
    """Return a [2*H, num_cols*W, 3] uint8 image: row 0 = pred, row 1 = GT.

    Both pred and GT are alpha-composited against `bg_color` using each
    branch's own alpha (`alpha_pred` for pred, `alpha_gt` for GT). Background
    pixels in either row therefore appear as exactly `bg_color`; silhouette
    mismatches show up as differing edges between rows.
    """
    pred_cols: List[np.ndarray] = []
    gt_cols: List[np.ndarray] = []

    alpha_p = preds["alpha"].numpy()                # [H,W,1]
    alpha_g = view.alpha.cpu().numpy()              # [H,W,1]

    def add(pred_visual: np.ndarray, gt_visual: np.ndarray, *,
            composite: bool = True):
        if composite:
            p_comp = _composite(pred_visual, alpha_p, bg_color)
            g_comp = _composite(gt_visual, alpha_g, bg_color)
        else:
            p_comp, g_comp = pred_visual, gt_visual
        pred_cols.append(_resize_uint8(_to_uint8(p_comp), resize_to))
        gt_cols.append(_resize_uint8(_to_uint8(g_comp), resize_to))

    # RGB (alpha-premultiplied by rasterization & by Cycles film_transparent).
    # Currently sigmoid-activated AOVs (albedo / rough / metal / ior) are NOT
    # premultiplied because sigmoid(0) = 0.5; we composite explicitly below.
    if "rgb" in preds:
        rgb_p = preds["rgb"].numpy().clip(0.0, 1.0)
        rgb_g = view.rgb.cpu().numpy().clip(0.0, 1.0)
        # Both rgb_p and rgb_g are alpha-premultiplied so direct add(bg) works.
        add(rgb_p + bg_color.reshape(1, 1, 3) * (1.0 - alpha_p),
            rgb_g + bg_color.reshape(1, 1, 3) * (1.0 - alpha_g),
            composite=False)

    # alpha is itself an alpha map, no compositing — display as grayscale.
    add(_to_visual_rgb(alpha_p), _to_visual_rgb(alpha_g), composite=False)

    # depth: normalize each map separately (so a poorly-fit pred still shows),
    # then composite so the background matches.
    add(_depth_to_visual(preds["depth"].numpy(), alpha_g),
        _depth_to_visual(view.depth.cpu().numpy(), alpha_g))

    # AOVs: pred is sigmoid-activated (background = 0.5); GT is alpha-pre-
    # multiplied (background = 0). Compositing both with their own alpha
    # against the chosen bg_color brings them into the same color space.
    add(_to_visual_rgb(preds["albedo"].numpy()),
        _to_visual_rgb(view.albedo.cpu().numpy().clip(0.0, 1.0)))
    add(_to_visual_rgb(preds["roughness"].numpy()),
        _to_visual_rgb(view.roughness.cpu().numpy().clip(0.0, 1.0)))
    add(_to_visual_rgb(preds["metallic"].numpy()),
        _to_visual_rgb(view.metallic.cpu().numpy().clip(0.0, 1.0)))
    add(_to_visual_rgb(preds["ior_level"].numpy()),
        _to_visual_rgb(view.ior_level.cpu().numpy().clip(0.0, 1.0)))

    # Normal: GT may have non-unit length on partial-coverage pixels; renormalize.
    n_gt = view.normal.cpu().numpy()
    n_gt = n_gt / np.maximum(np.linalg.norm(n_gt, axis=-1, keepdims=True), 1e-6)
    add(_normal_to_visual(preds["normal"].numpy()),
        _normal_to_visual(n_gt))

    top = np.concatenate(pred_cols, axis=1)
    bot = np.concatenate(gt_cols, axis=1)
    return np.concatenate([top, bot], axis=0)


def dump_split_views(
    splats: torch.nn.ParameterDict,
    dataset: MultiAOVDataset,
    indices: List[int],
    out_dir: str,
    use_rgb: bool,
    sh_degree: Optional[int],
    resize_to: int = 256,
    device: str = "cuda",
    bg_color: tuple = (0.0, 0.0, 0.0),
) -> None:
    """Render and save grids for the listed view indices.

    Both pred and GT are alpha-composited against `bg_color` (RGB in [0,1])
    using each branch's own alpha, so background pixels match exactly.
    """
    try:
        import imageio.v2 as imageio
    except ImportError:
        try:
            import imageio
        except ImportError:
            print("[viz] WARNING: imageio not installed; skipping checkpoint renders.")
            return

    bg_arr = np.asarray(bg_color, dtype=np.float32)
    if bg_arr.shape != (3,):
        raise ValueError(f"bg_color must be a 3-tuple of floats, got {bg_color!r}")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for idx in indices:
        if idx < 0 or idx >= len(dataset):
            continue
        view = dataset[idx].to(torch.device(device))
        preds = render_view(splats, view, use_rgb=use_rgb, sh_degree=sh_degree)
        grid = _build_view_grid(view, preds, resize_to, bg_arr)
        out_path = os.path.join(out_dir, f"r_{idx:03d}.png")
        imageio.imwrite(out_path, grid)


def evenly_spaced_indices(n_total: int, n_pick: int) -> List[int]:
    if n_total <= 0 or n_pick <= 0:
        return []
    if n_pick >= n_total:
        return list(range(n_total))
    if n_pick == 1:
        return [0]
    return [int(round(i * (n_total - 1) / (n_pick - 1))) for i in range(n_pick)]
