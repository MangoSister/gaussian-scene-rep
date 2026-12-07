"""Export trained Gaussians to the C++ `GaussianSceneAsset` PLY format.

Writes a binary little-endian PLY whose first comment is exactly
``gsr_scene`` so that ``GaussianSceneAsset::load_from_ply`` (``src/gaussian.cpp``)
takes the GSR path and reads all values *linearly* (no exp/sigmoid applied at
load).

Schema (29 float32 per Gaussian, in this exact order, the same as
``GaussianSceneAsset::save_to_ply`` writes):

    x, y, z,
    scale_0, scale_1, scale_2,
    rot_0, rot_1, rot_2, rot_3,           # quaternion (w, x, y, z)
    intensity_scale,
    sggx_xx, sggx_xy, sggx_yy,            # delta-NDF normal packed here
    sggx_xz, sggx_yz, sggx_zz,            # zero -> flags Delta NDF on load
    basecolor_r, basecolor_g, basecolor_b,
    ax, ay,                                # ax == ay == roughness^2
    metallic,
    ior,                                   # constant 1.5
    specular_r0_mul,                       # F0 multiplier, 1.0 neutral (= 2 * Blender Specular IOR Level)
    specular_trans,                        # constant 0.0
    emissive_r, emissive_g, emissive_b     # constant 0

Re-export a training checkpoint (``gs_model.save_ply`` output) without retraining::

    python gs_export_gsr.py --checkpoint <iter_dir>/point_cloud.ply --out <gsr_scene.ply> [--albedo_srgb]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gs_model import AOV_INDICES, load_point_cloud_ply


# Canonical PLY field order: the same as GaussianSceneAsset::save_to_ply (src/gaussian.cpp).
FIELDS: Tuple[str, ...] = (
    "x", "y", "z",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
    "intensity_scale",
    "sggx_xx", "sggx_xy", "sggx_yy",
    "sggx_xz", "sggx_yz", "sggx_zz",
    "basecolor_r", "basecolor_g", "basecolor_b",
    "ax", "ay",
    "metallic",
    "ior",
    "specular_r0_mul",
    "specular_trans",
    "emissive_r", "emissive_g", "emissive_b",
)


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Standard sRGB -> linear (piecewise at 0.04045)."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def pack_gsr_attributes(
    splats: nn.ParameterDict,
    *,
    albedo_srgb: bool = False,
    ior: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Apply runtime activations and return the per-field numpy arrays.

    Each returned array has shape ``[N]`` (or ``[N]`` for each component, since
    the schema lists each component as its own scalar field).
    """
    means = splats["means"].detach().cpu().numpy().astype(np.float32)            # [N, 3]
    scales_log = splats["scales"].detach().cpu().numpy().astype(np.float32)      # [N, 3]
    quats_raw = splats["quats"].detach().cpu().numpy().astype(np.float32)        # [N, 4]
    opacities_logit = splats["opacities"].detach().cpu().numpy().astype(np.float32)  # [N]
    aov_raw = splats["aov_features"].detach().cpu().numpy().astype(np.float32)   # [N, 9]

    N = means.shape[0]

    # -- positions / scales / quats / opacity --
    scales_lin = np.exp(scales_log)
    q_norm = quats_raw / np.maximum(
        np.linalg.norm(quats_raw, axis=-1, keepdims=True), 1e-8
    )
    intensity_scale = 1.0 / (1.0 + np.exp(-opacities_logit))                     # sigmoid

    # -- AOV-derived material attributes --
    def _sig(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    albedo = _sig(aov_raw[:, AOV_INDICES["albedo"]])                             # [N, 3] in [0,1]
    if albedo_srgb:
        albedo = _srgb_to_linear(albedo)
    rough = _sig(aov_raw[:, AOV_INDICES["roughness"]]).reshape(N)                # [N]
    metal = _sig(aov_raw[:, AOV_INDICES["metallic"]]).reshape(N)                 # [N]
    iorlv = _sig(aov_raw[:, AOV_INDICES["ior_level"]]).reshape(N)                # [N]
    n_raw = aov_raw[:, AOV_INDICES["normal_world"]]                              # [N, 3]
    n_unit = n_raw / np.maximum(np.linalg.norm(n_raw, axis=-1, keepdims=True), 1e-8)

    # -- ax = ay = roughness^2 (so the C++ recovers `roughness` via sqrt(0.5*(ax+ay))) --
    ax = (rough * rough).astype(np.float32)
    ay = ax.copy()

    # -- delta-NDF packing: (S_xx, S_xy, S_yy) = (n.x, n.y, n.z); rest = 0 --
    zeros = np.zeros(N, dtype=np.float32)
    sggx_xx = n_unit[:, 0].astype(np.float32)
    sggx_xy = n_unit[:, 1].astype(np.float32)
    sggx_yy = n_unit[:, 2].astype(np.float32)

    # -- constants --
    ior_arr = np.full(N, float(ior), dtype=np.float32)
    spec_trans = zeros.copy()
    emiss_zero = zeros.copy()

    return {
        "x": means[:, 0], "y": means[:, 1], "z": means[:, 2],
        "scale_0": scales_lin[:, 0], "scale_1": scales_lin[:, 1], "scale_2": scales_lin[:, 2],
        "rot_0": q_norm[:, 0].astype(np.float32),
        "rot_1": q_norm[:, 1].astype(np.float32),
        "rot_2": q_norm[:, 2].astype(np.float32),
        "rot_3": q_norm[:, 3].astype(np.float32),
        "intensity_scale": intensity_scale.astype(np.float32),
        "sggx_xx": sggx_xx, "sggx_xy": sggx_xy, "sggx_yy": sggx_yy,
        "sggx_xz": zeros, "sggx_yz": zeros, "sggx_zz": zeros,
        "basecolor_r": albedo[:, 0].astype(np.float32),
        "basecolor_g": albedo[:, 1].astype(np.float32),
        "basecolor_b": albedo[:, 2].astype(np.float32),
        "ax": ax, "ay": ay,
        "metallic": metal.astype(np.float32),
        "ior": ior_arr,
        # GSR's specular_r0_mul scales F0 with 1.0 neutral; Blender's Specular IOR Level has 0.5 neutral.
        "specular_r0_mul": (2.0 * iorlv).astype(np.float32),
        "specular_trans": spec_trans,
        "emissive_r": emiss_zero, "emissive_g": emiss_zero.copy(), "emissive_b": emiss_zero.copy(),
    }


def export_gsr_ply(
    splats: nn.ParameterDict,
    out_path: str,
    *,
    albedo_srgb: bool = False,
) -> None:
    """Write a `gsr_scene` PLY at out_path."""
    try:
        from plyfile import PlyData, PlyElement
    except ImportError as e:
        raise ImportError("`plyfile` required: pip install plyfile") from e

    cols = pack_gsr_attributes(splats, albedo_srgb=albedo_srgb)
    N = len(cols["x"])

    dtype = [(name, "f4") for name in FIELDS]
    arr = np.empty(N, dtype=dtype)
    for name in FIELDS:
        arr[name] = cols[name]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    elem = PlyElement.describe(arr, "vertex")
    PlyData([elem], text=False, byte_order="<", comments=["gsr_scene"]).write(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export a training checkpoint to a gsr_scene PLY.")
    ap.add_argument("--checkpoint", required=True, help="point_cloud.ply written by gs_model.save_ply.")
    ap.add_argument("--out", required=True, help="Output gsr_scene PLY path.")
    ap.add_argument("--albedo_srgb", action="store_true",
                    help="Convert albedo from sRGB to linear (use if training used --albedo_srgb).")
    args = ap.parse_args()

    splats = load_point_cloud_ply(args.checkpoint)
    export_gsr_ply(splats, args.out, albedo_srgb=args.albedo_srgb)
    print(f"wrote {len(splats['means'])} Gaussians -> {args.out}")


if __name__ == "__main__":
    main()
