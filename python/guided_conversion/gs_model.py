"""3D Gaussian model for multi-AOV reconstruction.

Holds the parameter ParameterDict + per-parameter Adam optimizers required by
`gsplat.strategy.DefaultStrategy`. The view-independent AOV feature vector is
rasterized as gsplat "colors" with `sh_degree=None`; the optional view-dependent
SH RGB (`--use_rgb`) is a separate `rasterization()` call on the same Gaussians.

AOV feature layout (D_aov = 9):
  [0:3]  albedo
  [3]    roughness
  [4]    metallic
  [5]    ior_level
  [6:9]  normal_world

Parameter tensors are stored RAW (unbounded logits + un-normalized 3-vectors)
so optimization stays smooth, but the rasterizer always sees PER-GAUSSIAN
ACTIVATED values — sigmoid for [0,1] AOVs and L2-normalize for the normal —
applied via `activate_aov_features()`. This matches the C++ GSR path tracer's
sample-based shading, where each Gaussian's BSDF closure is evaluated
independently and therefore must already live in its valid domain.

  albedo / roughness / metallic / ior_level: sigmoid (per Gaussian)
  normal:                                    L2-normalize (per Gaussian)
  scales:                                    exp
  opacities:                                 sigmoid
  quats:                                     L2-normalize per Gaussian
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gs_dataset import MultiAOVDataset, View, back_project_with_features


# Indices of each AOV inside the 9-D feature vector.
AOV_INDICES = {
    "albedo":       slice(0, 3),
    "roughness":    slice(3, 4),
    "metallic":     slice(4, 5),
    "ior_level":    slice(5, 6),
    "normal_world": slice(6, 9),
}
AOV_FEATURE_DIM = 9
SH_C0 = 0.28209479177387814  # SH band-0 constant


def rgb_to_sh0(rgb: torch.Tensor) -> torch.Tensor:
    """RGB in [0,1] -> SH band-0 coefficient (matches gsplat examples)."""
    return (rgb - 0.5) / SH_C0


def _knn_distances(x: np.ndarray, k: int = 4) -> np.ndarray:
    """Distances from each point to its k nearest neighbors. [N, k]."""
    from sklearn.neighbors import NearestNeighbors
    n = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(x)
    d, _ = n.kneighbors(x)
    return d


def _initial_scales(points: np.ndarray, init_scale: float = 1.0) -> np.ndarray:
    """log of the average distance to the 3 nearest neighbors. [N, 3]."""
    if len(points) < 4:
        # Fallback for tiny point clouds.
        return np.full((len(points), 3), math.log(0.01), dtype=np.float32)
    d = _knn_distances(points, k=4)[:, 1:]  # drop self
    avg = np.sqrt((d ** 2).mean(axis=-1))   # [N]
    log = np.log(np.clip(avg * init_scale, 1e-7, None))
    return np.repeat(log[:, None], 3, axis=1).astype(np.float32)


@dataclass
class GSConfig:
    sh_degree: int = 3
    use_rgb: bool = True
    init_opacity: float = 0.1
    init_scale: float = 1.0

    means_lr: float = 1.6e-4
    scales_lr: float = 5e-3
    quats_lr: float = 1e-3
    opacities_lr: float = 5e-2
    sh0_lr: float = 2.5e-3
    shN_lr_div: float = 20.0  # shN_lr = sh0_lr / shN_lr_div
    aov_lr: float = 2.5e-3

    batch_size: int = 1


def _make_optimizer_dict(
    params: Dict[str, nn.Parameter],
    lrs: Dict[str, float],
    batch_size: int,
) -> Dict[str, torch.optim.Optimizer]:
    """One Adam optimizer per param (required by DefaultStrategy.check_sanity).

    LR / eps / betas are scaled by sqrt(batch_size) per the gsplat convention
    (`simple_trainer.py:333-352`).
    """
    BS = max(1, batch_size)
    eps = 1e-15 / math.sqrt(BS)
    betas = (1.0 - BS * (1.0 - 0.9), 1.0 - BS * (1.0 - 0.999))
    out: Dict[str, torch.optim.Optimizer] = {}
    for name, p in params.items():
        lr_eff = lrs[name] * math.sqrt(BS)
        out[name] = torch.optim.Adam(
            [{"params": [p], "lr": lr_eff, "name": name}],
            eps=eps, betas=betas, fused=True,
        )
    return out


def _aggregate_init_from_views(
    dataset: MultiAOVDataset,
    target_count: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate (points_world, rgbs, aov_features) from all train views."""
    n_views = len(dataset)
    per_view = max(1, target_count // n_views + 1)
    pts_list, rgb_list, feat_list = [], [], []
    for i in range(n_views):
        view = dataset[i]
        out = back_project_with_features(view, per_view, rng)
        if out[0] is None:
            continue
        pts_list.append(out[0])
        rgb_list.append(out[1])
        feat_list.append(out[2])
    if not pts_list:
        raise RuntimeError(
            "depth-init: no foreground pixels found in any train view")
    points = np.concatenate(pts_list, axis=0)
    rgbs = np.concatenate(rgb_list, axis=0)
    feats = np.concatenate(feat_list, axis=0)
    if len(points) > target_count:
        sel = rng.choice(len(points), size=target_count, replace=False)
        points, rgbs, feats = points[sel], rgbs[sel], feats[sel]
    return points, rgbs, feats


def _sigmoid_inverse(x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """logit(clip(x, eps, 1-eps)). Maps [0,1] AOV samples to raw param space."""
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x)).astype(np.float32)


def _load_init_ply(path: str) -> np.ndarray:
    """Load XYZ from a PLY (only positions used; everything else discarded)."""
    try:
        from plyfile import PlyData
    except ImportError as e:
        raise ImportError("`plyfile` is required for --init=ply. "
                          "Install with `pip install plyfile`.") from e
    p = PlyData.read(path)
    v = p["vertex"]
    return np.stack([np.asarray(v["x"]), np.asarray(v["y"]),
                     np.asarray(v["z"])], axis=-1).astype(np.float32)


def build_initial_points(
    init_mode: str,
    dataset: MultiAOVDataset,
    num_init: int,
    rng: np.random.Generator,
    init_extent: float = 1.0,
    init_ply_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (points [N,3], rgbs [N,3], aov_logits [N, AOV_FEATURE_DIM]).

    `rgbs` are in [0, 1] (sigmoid-space). `aov_logits` are in raw parameter
    space — we inverse-sigmoid the channels that should land in [0,1] and
    leave the normal channels (last 3) raw.
    """
    if init_mode == "depth":
        points, rgbs, aov_samples = _aggregate_init_from_views(
            dataset, num_init, rng)
        # Convert per-channel AOV samples to raw param space.
        # albedo/roughness/metallic/ior_level: sigmoid-inverse;  normal: pass-through.
        feats = aov_samples.copy()
        feats[:, AOV_INDICES["albedo"]]    = _sigmoid_inverse(feats[:, AOV_INDICES["albedo"]])
        feats[:, AOV_INDICES["roughness"]] = _sigmoid_inverse(feats[:, AOV_INDICES["roughness"]])
        feats[:, AOV_INDICES["metallic"]]  = _sigmoid_inverse(feats[:, AOV_INDICES["metallic"]])
        feats[:, AOV_INDICES["ior_level"]] = _sigmoid_inverse(feats[:, AOV_INDICES["ior_level"]])
        # normal: keep raw values; will be L2-normalized at loss time.
        return points.astype(np.float32), rgbs.astype(np.float32), feats.astype(np.float32)

    if init_mode == "random":
        points = (rng.random((num_init, 3)).astype(np.float32) * 2.0 - 1.0) * init_extent
        rgbs = rng.random((num_init, 3)).astype(np.float32)
        feats = np.zeros((num_init, AOV_FEATURE_DIM), dtype=np.float32)
        # logit(0.5) = 0 — keep zeros for the [0,1] channels (= 0.5 mid-gray).
        # Random unit normals in last 3 channels.
        n = rng.standard_normal((num_init, 3)).astype(np.float32)
        n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-8)
        feats[:, AOV_INDICES["normal_world"]] = n
        return points, rgbs, feats

    if init_mode == "ply":
        if not init_ply_path:
            raise ValueError("--init=ply requires --init_ply <path>")
        points = _load_init_ply(init_ply_path)
        if len(points) > num_init:
            sel = rng.choice(len(points), size=num_init, replace=False)
            points = points[sel]
        n_pts = len(points)
        rgbs = np.full((n_pts, 3), 0.5, dtype=np.float32)
        feats = np.zeros((n_pts, AOV_FEATURE_DIM), dtype=np.float32)
        n = rng.standard_normal((n_pts, 3)).astype(np.float32)
        n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-8)
        feats[:, AOV_INDICES["normal_world"]] = n
        return points, rgbs, feats

    raise ValueError(f"unknown init_mode: {init_mode}")


def create_splats(
    cfg: GSConfig,
    dataset: MultiAOVDataset,
    init_mode: str,
    num_init: int,
    rng: np.random.Generator,
    init_extent: float = 1.0,
    init_ply_path: Optional[str] = None,
    device: str = "cuda",
) -> Tuple[nn.ParameterDict, Dict[str, torch.optim.Optimizer], Dict[str, float]]:
    """Build the parameter dict + optimizer dict for one Gaussian set."""
    points_np, rgbs_np, feats_np = build_initial_points(
        init_mode=init_mode, dataset=dataset, num_init=num_init,
        rng=rng, init_extent=init_extent, init_ply_path=init_ply_path)

    N = points_np.shape[0]
    points = torch.from_numpy(points_np).float()
    scales = torch.from_numpy(_initial_scales(points_np, cfg.init_scale)).float()
    quats = torch.zeros((N, 4), dtype=torch.float32)
    quats[:, 0] = 1.0  # identity quaternion (w=1)
    opacities = torch.full((N,), float(np.log(cfg.init_opacity / (1.0 - cfg.init_opacity))),
                           dtype=torch.float32)

    params: Dict[str, nn.Parameter] = {
        "means":     nn.Parameter(points),
        "scales":    nn.Parameter(scales),
        "quats":     nn.Parameter(quats),
        "opacities": nn.Parameter(opacities),
    }
    lrs: Dict[str, float] = {
        "means":     cfg.means_lr,
        "scales":    cfg.scales_lr,
        "quats":     cfg.quats_lr,
        "opacities": cfg.opacities_lr,
    }

    if cfg.use_rgb:
        K = (cfg.sh_degree + 1) ** 2
        sh = torch.zeros((N, K, 3), dtype=torch.float32)
        sh[:, 0, :] = rgb_to_sh0(torch.from_numpy(rgbs_np).float())
        params["sh0"] = nn.Parameter(sh[:, :1, :].clone().contiguous())
        params["shN"] = nn.Parameter(sh[:, 1:, :].clone().contiguous())
        lrs["sh0"] = cfg.sh0_lr
        lrs["shN"] = cfg.sh0_lr / cfg.shN_lr_div

    params["aov_features"] = nn.Parameter(torch.from_numpy(feats_np).float())
    lrs["aov_features"] = cfg.aov_lr

    splats = nn.ParameterDict(params).to(device)
    optimizers = _make_optimizer_dict(splats, lrs, cfg.batch_size)
    return splats, optimizers, lrs


def assemble_sh_colors(splats: nn.ParameterDict) -> Optional[torch.Tensor]:
    """Concatenate sh0 and shN into a single [N, K, 3] tensor for rasterization.

    Returns None if `--use_rgb` was off (no SH parameters allocated).
    """
    if "sh0" not in splats or "shN" not in splats:
        return None
    return torch.cat([splats["sh0"], splats["shN"]], dim=1)


def activate_aov_features(splats: nn.ParameterDict) -> torch.Tensor:
    """Apply per-Gaussian activations to the raw 9-D AOV parameter tensor.

    Returns a [N, 9] tensor in the activated domain that gsplat blends along
    each ray. Layout matches AOV_INDICES:
      [0:3]  albedo    = sigmoid(logit)
      [3]    roughness = sigmoid(logit)
      [4]    metallic  = sigmoid(logit)
      [5]    ior_level = sigmoid(logit)
      [6:9]  normal    = F.normalize(raw, dim=-1)

    This is the SINGLE source of truth for "what gsplat sees" and what the C++
    path tracer's per-sample BSDF closure expects. Both `gs_train.py` and
    `gs_viz.py` call this immediately before `rasterization`.

    Parameter storage is unchanged — the tensor returned here is computed on
    each forward; gradients flow through the activations back to the raw
    parameters for clean optimization.
    """
    aov = splats["aov_features"]                                  # [N, 9]
    sigmoid_idx = slice(AOV_INDICES["albedo"].start,
                        AOV_INDICES["ior_level"].stop)            # [0:6]
    normal_idx = AOV_INDICES["normal_world"]                      # [6:9]
    activated = torch.empty_like(aov)
    activated[..., sigmoid_idx] = torch.sigmoid(aov[..., sigmoid_idx])
    activated[..., normal_idx] = F.normalize(
        aov[..., normal_idx], dim=-1, eps=1e-6)
    return activated


def save_ply(
    splats: nn.ParameterDict,
    path: str,
):
    """Minimal PLY export: x, y, z, opacity, scale_*, quat_*, sh_*, aov_*.

    Layout is internal to this project — not the standard 3DGS PLY format.
    Useful for resuming training or inspection. For interchange with other
    tools, write a separate exporter.
    """
    try:
        from plyfile import PlyData, PlyElement
    except ImportError as e:
        raise ImportError("`plyfile` is required to save PLY. "
                          "`pip install plyfile`.") from e

    means = splats["means"].detach().cpu().numpy()
    scales = splats["scales"].detach().cpu().numpy()
    quats = splats["quats"].detach().cpu().numpy()
    opacities = splats["opacities"].detach().cpu().numpy()
    aov = splats["aov_features"].detach().cpu().numpy()
    has_rgb = "sh0" in splats
    if has_rgb:
        sh0 = splats["sh0"].detach().cpu().numpy()
        shN = splats["shN"].detach().cpu().numpy()
        sh = np.concatenate([sh0, shN], axis=1)  # [N, K, 3]
        K = sh.shape[1]
    else:
        sh = None
        K = 0

    fields: List[Tuple[str, str]] = [("x", "f4"), ("y", "f4"), ("z", "f4"),
                                     ("opacity", "f4")]
    for i in range(3):
        fields.append((f"scale_{i}", "f4"))
    for i in range(4):
        fields.append((f"rot_{i}", "f4"))
    if has_rgb:
        for i in range(K * 3):
            fields.append((f"sh_{i}", "f4"))
    for i in range(AOV_FEATURE_DIM):
        fields.append((f"aov_{i}", "f4"))

    n = means.shape[0]
    arr = np.empty(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
    arr["opacity"] = opacities
    for i in range(3):
        arr[f"scale_{i}"] = scales[:, i]
    for i in range(4):
        arr[f"rot_{i}"] = quats[:, i]
    if has_rgb:
        flat = sh.reshape(n, -1)
        for i in range(K * 3):
            arr[f"sh_{i}"] = flat[:, i]
    for i in range(AOV_FEATURE_DIM):
        arr[f"aov_{i}"] = aov[:, i]

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(path)


def load_point_cloud_ply(path: str) -> nn.ParameterDict:
    """Inverse of `save_ply` — load raw fields into a ParameterDict.

    Fields written by save_ply (in order):
      x, y, z, opacity, scale_0..2, rot_0..3, [sh_0..sh_{K*3-1}], aov_0..aov_8
    """
    from plyfile import PlyData
    p = PlyData.read(path)
    v = p["vertex"]
    n = len(v)

    means = np.stack([np.asarray(v["x"]), np.asarray(v["y"]),
                      np.asarray(v["z"])], axis=-1).astype(np.float32)
    opacities = np.asarray(v["opacity"]).astype(np.float32)              # [N]
    scales = np.stack([np.asarray(v[f"scale_{i}"]) for i in range(3)],
                      axis=-1).astype(np.float32)
    quats = np.stack([np.asarray(v[f"rot_{i}"]) for i in range(4)],
                     axis=-1).astype(np.float32)
    aov = np.stack([np.asarray(v[f"aov_{i}"]) for i in range(AOV_FEATURE_DIM)],
                   axis=-1).astype(np.float32)

    # SH (optional): flattened K*3 floats per gaussian.
    sh_field_names = [name for name in v.data.dtype.names
                      if name.startswith("sh_")]
    has_sh = len(sh_field_names) > 0

    splats: dict = {}
    splats["means"] = nn.Parameter(torch.from_numpy(means))
    splats["opacities"] = nn.Parameter(torch.from_numpy(opacities))
    splats["scales"] = nn.Parameter(torch.from_numpy(scales))
    splats["quats"] = nn.Parameter(torch.from_numpy(quats))
    splats["aov_features"] = nn.Parameter(torch.from_numpy(aov))

    if has_sh:
        n_sh_floats = len(sh_field_names)
        if n_sh_floats % 3 != 0:
            raise ValueError(
                f"sh field count {n_sh_floats} not divisible by 3 in {path}")
        K = n_sh_floats // 3
        sh_flat = np.stack([np.asarray(v[f"sh_{i}"]) for i in range(n_sh_floats)],
                           axis=-1).astype(np.float32)         # [N, K*3]
        sh = sh_flat.reshape(n, K, 3)
        splats["sh0"] = nn.Parameter(torch.from_numpy(sh[:, :1].copy()))
        splats["shN"] = nn.Parameter(torch.from_numpy(sh[:, 1:].copy()))

    return nn.ParameterDict(splats)
