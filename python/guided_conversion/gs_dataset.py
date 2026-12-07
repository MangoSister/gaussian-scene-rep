"""Dataset loader for the multi-AOV synthetic-Blender output.

Reads `transforms_train.json` / `transforms_test.json` and the per-view
multilayer OpenEXR files produced by `blender_synthetic_dataset.py`, and
returns per-view tensor dicts ready for `gsplat.rendering.rasterization`.

EXR layers expected per view (`r_NNN.exr`):
  image (RGBA), depth (1ch), albedo (RGB+α), roughness (1ch),
  metallic (1ch), ior_level (1ch), normal_world (RGB+α)

Cameras are converted from Blender (X-right, Y-up, -Z-forward) to OpenCV
(X-right, Y-down, +Z-forward) via the standard column flip
`c2w @ diag(1, -1, -1, 1)`. Intrinsics are derived from `camera_angle_x` and
the EXR resolution (square pixels assumed).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

try:
    import OpenEXR  # 3.x: provides the modern File / Part / Channel API
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "OpenEXR (>=3.x) is required to read the multipart EXR datasets. "
        "Install with `pip install OpenEXR`."
    ) from e


# Layer name → expected channel count (sanity check). The synthetic pipeline
# writes 4 channels for RGBA-socket layers (image, albedo, normal_world) and
# 1 channel for FLOAT-socket layers (depth, roughness, metallic, ior_level).
EXPECTED_LAYERS: Dict[str, int] = {
    "image": 4,
    "depth": 1,
    "albedo": 4,
    "roughness": 1,
    "metallic": 1,
    "ior_level": 1,
    "normal_world": 4,
}


def _read_multilayer_exr(path: str) -> Dict[str, np.ndarray]:
    """Load every part (= named AOV layer) of a multipart EXR.

    Blender 5.0's File Output node writes each named output as a separate EXR
    part rather than as named channels inside a single part. We use the modern
    `OpenEXR.File` API which exposes `f.parts` and gives ready numpy arrays
    via `channel.pixels`.

    Returns dict mapping `part_name` -> `np.ndarray[H, W, C]` (always 3-D,
    single-channel parts get an explicit trailing axis).
    """
    fp = OpenEXR.File(path)
    out: Dict[str, np.ndarray] = {}
    for part in fp.parts:
        # `part.name` is a bound method on Part objects, not a string property.
        layer_name = part.name() if callable(part.name) else part.name
        if not part.channels:
            continue
        # Each AOV is a single channel within its part:
        #   - RGB(A) layers (image, albedo, normal_world): one Channel whose
        #     `pixels` is already [H, W, 4].
        #   - Single-value layers (depth, roughness, metallic, ior_level): one
        #     Channel "<layer>.V" with pixels of shape [H, W].
        # If a part ever exposes multiple Channel entries (e.g. legacy R/G/B
        # split), stack them in alphabetical order with R/G/B/A precedence.
        channel_names = list(part.channels.keys())
        if len(channel_names) == 1:
            arr = np.asarray(part.channels[channel_names[0]].pixels)
            if arr.ndim == 2:
                arr = arr[..., None]
            out[layer_name] = arr.astype(np.float32, copy=False)
            continue

        def _sub_key(name: str) -> str:
            return name.rsplit(".", 1)[-1] if "." in name else name

        subs = {_sub_key(cn): cn for cn in channel_names}
        if all(k in subs for k in ("R", "G", "B", "A")):
            order = ["R", "G", "B", "A"]
        elif all(k in subs for k in ("R", "G", "B")):
            order = ["R", "G", "B"]
        elif all(k in subs for k in ("X", "Y", "Z")):
            order = ["X", "Y", "Z"]
        else:
            order = sorted(subs.keys())
        arrs = [np.asarray(part.channels[subs[k]].pixels) for k in order]
        stacked = np.stack(arrs, axis=-1) if arrs[0].ndim == 2 else np.concatenate(arrs, axis=-1)
        out[layer_name] = stacked.astype(np.float32, copy=False)
    return out


def _blender_c2w_to_opencv(c2w: np.ndarray) -> np.ndarray:
    """Blender (X-right, Y-up, -Z-forward) -> OpenCV (X-right, Y-down, +Z-forward).

    Equivalent column flip on the rotation part of the camera-to-world matrix.
    """
    flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(c2w.dtype)
    return c2w @ flip


@dataclass
class View:
    """One training/test view, all on CPU until `.to(device)` is called."""
    file_path: str          # absolute path of the .exr (for logging)
    c2w: torch.Tensor       # [4, 4] camera-to-world (OpenCV convention)
    K: torch.Tensor         # [3, 3] intrinsics
    H: int
    W: int
    rgb: torch.Tensor       # [H, W, 3]
    alpha: torch.Tensor     # [H, W, 1]
    depth: torch.Tensor     # [H, W, 1]
    albedo: torch.Tensor    # [H, W, 3]
    roughness: torch.Tensor # [H, W, 1]
    metallic: torch.Tensor  # [H, W, 1]
    ior_level: torch.Tensor # [H, W, 1]
    normal: torch.Tensor    # [H, W, 3], world-space, signed (already L2-near-unit)

    def to(self, device) -> "View":
        return View(
            file_path=self.file_path, c2w=self.c2w.to(device), K=self.K.to(device),
            H=self.H, W=self.W,
            rgb=self.rgb.to(device), alpha=self.alpha.to(device),
            depth=self.depth.to(device), albedo=self.albedo.to(device),
            roughness=self.roughness.to(device), metallic=self.metallic.to(device),
            ior_level=self.ior_level.to(device), normal=self.normal.to(device),
        )


class MultiAOVDataset:
    """Lazily-cached collection of `View`s for one split (train/test).

    The transforms file path determines the split; `dataset_root` is its parent
    so that relative `file_path` entries resolve correctly.
    """

    def __init__(
        self,
        transforms_path: str,
        cache_in_ram: bool = True,
    ):
        self.transforms_path = str(transforms_path)
        self.dataset_root = str(Path(transforms_path).parent)
        with open(transforms_path, "r") as f:
            data = json.load(f)
        self.camera_angle_x: float = float(data["camera_angle_x"])
        self.frames: List[dict] = list(data["frames"])
        self._cache_in_ram = cache_in_ram
        self._cache: Dict[int, View] = {}

    def __len__(self) -> int:
        return len(self.frames)

    def _resolve(self, file_path: str) -> str:
        # The synthetic pipeline writes paths like "./train/r_000" without an
        # extension; the actual file on disk is .exr.
        p = file_path
        if not os.path.isabs(p):
            p = os.path.normpath(os.path.join(self.dataset_root, p))
        if not p.endswith(".exr"):
            p = p + ".exr"
        return p

    def _load_one(self, idx: int) -> View:
        frame = self.frames[idx]
        exr_path = self._resolve(frame["file_path"])
        layers = _read_multilayer_exr(exr_path)

        # Validate expected layers / channel counts.
        for ln, expected_c in EXPECTED_LAYERS.items():
            if ln not in layers:
                raise RuntimeError(f"{exr_path}: missing layer '{ln}' "
                                   f"(have {sorted(layers.keys())})")
            if layers[ln].shape[-1] != expected_c:
                raise RuntimeError(
                    f"{exr_path}: layer '{ln}' has {layers[ln].shape[-1]} channels, "
                    f"expected {expected_c}")

        H, W = layers["image"].shape[:2]
        # Sanitize: depth=inf where alpha=0 (Blender writes far-clip distance).
        alpha = np.clip(layers["image"][..., 3:4], 0.0, 1.0)
        depth = layers["depth"]
        depth = np.where(np.isfinite(depth) & (depth < 1e6), depth, 0.0)

        # Clamp [0,1]-domain AOVs to [0,1] so that sigmoid(pred) can reach the
        # GT exactly. Blender's pre-multiplied AOVs occasionally exceed 1.0 at
        # partial-coverage boundary pixels or for non-standard materials.
        albedo3 = np.clip(layers["albedo"][..., :3], 0.0, 1.0)
        roughness1 = np.clip(layers["roughness"], 0.0, 1.0)
        metallic1 = np.clip(layers["metallic"], 0.0, 1.0)
        ior_level1 = np.clip(layers["ior_level"], 0.0, 1.0)
        # Normal: keep raw values (signed); the loss L2-normalizes per pixel.
        normal3 = layers["normal_world"][..., :3]

        c2w_blender = np.asarray(frame["transform_matrix"], dtype=np.float32)
        c2w_opencv = _blender_c2w_to_opencv(c2w_blender)

        # Intrinsics from camera_angle_x (horizontal FOV in radians).
        fx = 0.5 * W / math.tan(0.5 * self.camera_angle_x)
        fy = fx  # square pixels by construction
        cx = 0.5 * W
        cy = 0.5 * H
        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float32)

        def t(arr) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(arr)).float()

        view = View(
            file_path=exr_path,
            c2w=torch.from_numpy(c2w_opencv).float(),
            K=torch.from_numpy(K).float(),
            H=H, W=W,
            rgb=t(layers["image"][..., :3]),
            alpha=t(alpha),
            depth=t(depth),
            albedo=t(albedo3),
            roughness=t(roughness1),
            metallic=t(metallic1),
            ior_level=t(ior_level1),
            normal=t(normal3),
        )
        return view

    def __getitem__(self, idx: int) -> View:
        if self._cache_in_ram and idx in self._cache:
            return self._cache[idx]
        view = self._load_one(idx)
        if self._cache_in_ram:
            self._cache[idx] = view
        return view

    def sample(self, rng: np.random.Generator) -> View:
        i = int(rng.integers(0, len(self)))
        return self[i]

    def get_camera_angle_x(self) -> float:
        return self.camera_angle_x


def back_project(
    view: View,
    n_per_view: int,
    rng: np.random.Generator,
    alpha_threshold: float = 0.5,
) -> Optional[np.ndarray]:
    """Sample n_per_view foreground pixels from `view` and back-project to world.

    Returns `(N, 3)` world-space points in OpenCV camera frame, or None if the
    view has no foreground pixels.
    """
    alpha = view.alpha[..., 0].cpu().numpy()
    depth = view.depth[..., 0].cpu().numpy()
    K = view.K.cpu().numpy()
    c2w = view.c2w.cpu().numpy()
    H, W = view.H, view.W

    fg_mask = (alpha > alpha_threshold) & (depth > 1e-6)
    ys, xs = np.where(fg_mask)
    if ys.size == 0:
        return None
    if ys.size > n_per_view:
        sel = rng.choice(ys.size, size=n_per_view, replace=False)
        ys, xs = ys[sel], xs[sel]

    z = depth[ys, xs].astype(np.float32)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    # OpenCV pinhole back-projection in camera frame (X right, Y down, Z fwd).
    x_cam = (xs.astype(np.float32) - cx) * z / fx
    y_cam = (ys.astype(np.float32) - cy) * z / fy
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)  # [N, 3]
    # To world: c2w @ [pt, 1].
    pts_h = np.concatenate([pts_cam, np.ones((pts_cam.shape[0], 1), dtype=np.float32)],
                           axis=-1)  # [N, 4]
    pts_w = (c2w @ pts_h.T).T[:, :3]
    return pts_w.astype(np.float32)


def back_project_with_features(
    view: View,
    n_per_view: int,
    rng: np.random.Generator,
    alpha_threshold: float = 0.5,
):
    """Like `back_project`, but also returns rgb + 9-D AOV feature samples."""
    alpha = view.alpha[..., 0].cpu().numpy()
    depth = view.depth[..., 0].cpu().numpy()
    H, W = view.H, view.W

    fg_mask = (alpha > alpha_threshold) & (depth > 1e-6)
    ys, xs = np.where(fg_mask)
    if ys.size == 0:
        return None, None, None
    if ys.size > n_per_view:
        sel = rng.choice(ys.size, size=n_per_view, replace=False)
        ys, xs = ys[sel], xs[sel]

    K = view.K.cpu().numpy()
    c2w = view.c2w.cpu().numpy()
    z = depth[ys, xs].astype(np.float32)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x_cam = (xs.astype(np.float32) - cx) * z / fx
    y_cam = (ys.astype(np.float32) - cy) * z / fy
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
    pts_h = np.concatenate([pts_cam, np.ones((pts_cam.shape[0], 1), dtype=np.float32)],
                           axis=-1)
    pts_w = (c2w @ pts_h.T).T[:, :3].astype(np.float32)

    rgb = view.rgb.cpu().numpy()[ys, xs]            # [N, 3]
    albedo = view.albedo.cpu().numpy()[ys, xs]      # [N, 3]
    rough = view.roughness.cpu().numpy()[ys, xs]    # [N, 1]
    metal = view.metallic.cpu().numpy()[ys, xs]     # [N, 1]
    ior = view.ior_level.cpu().numpy()[ys, xs]      # [N, 1]
    normal = view.normal.cpu().numpy()[ys, xs]      # [N, 3]
    aov_feat = np.concatenate([albedo, rough, metal, ior, normal], axis=-1)  # [N, 9]
    return pts_w, rgb.astype(np.float32), aov_feat.astype(np.float32)
