"""Multi-AOV 3D Gaussian Splatting training driver.

Fits a 3D Gaussian scene to the multi-AOV synthetic-Blender dataset produced
by `blender_synthetic_dataset.py`. Each step rasterizes the 9-D AOV feature
vector (albedo, roughness, metallic, ior_level, normal_world) with gsplat, plus
SH RGB in a second call when `--use_rgb` is set. The two calls share the
Gaussians, and densification sees the sum of their screen-space gradients.

Usage:
    python gs_train.py --dataset path/to/dataset --output path/to/output

Writes to --output:
    args.json            command-line arguments, git revision and package versions
    metrics.csv          per-step losses
    iter_NNNNNN/         checkpoints every --save_every steps (point_cloud.ply,
                         gsr_scene.ply, renders/)
    gsr_scene.ply        the final scene for GSR (render with alpha_type = "scale")
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

# Local imports (this file lives next to gs_dataset/gs_model/gs_losses).
sys.path.insert(0, str(Path(__file__).parent))
from gs_dataset import MultiAOVDataset, View
from gs_model import (
    AOV_FEATURE_DIM, AOV_INDICES, GSConfig, activate_aov_features,
    assemble_sh_colors, create_splats, save_ply,
)
from gs_losses import LossWeights, compute_multi_aov_loss
from gs_viz import dump_split_views, evenly_spaced_indices
from gs_export_gsr import export_gsr_ply

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # IO
    p.add_argument("--dataset", required=True,
                   help="Dataset root with transforms_train.json + train/*.exr")
    p.add_argument("--output", required=True, help="Output directory")

    # Supervision
    p.add_argument("--use_rgb", action="store_true",
                   help="Include RGB (image-layer) supervision via SH branch.")
    p.add_argument("--w_rgb", type=float, default=1.0)
    p.add_argument("--w_alpha", type=float, default=1.0)
    p.add_argument("--w_depth", type=float, default=0.5)
    p.add_argument("--w_albedo", type=float, default=1.0)
    p.add_argument("--w_roughness", type=float, default=0.5)
    p.add_argument("--w_metallic", type=float, default=0.5)
    p.add_argument("--w_ior", type=float, default=0.25)
    # Normal loss is `normal_variance_loss` — alpha-weighted mean of
    # ‖n_i − n_gt‖² over the per-Gaussian unit normals at each pixel,
    # computed via the rasterized blend outputs (no extra rasterization).
    # Range [0, 4] per pixel (vs old alignment's [0, 1]); default is halved.
    p.add_argument("--w_normal", type=float, default=0.5)
    p.add_argument("--w_normal_cosine", type=float, default=0.0,
                   help="Optional ablation: adds a 1 - cos(F.normalize(pred), "
                        "n_gt) term on top of the variance loss. Subsumed by "
                        "the variance form's intrinsic 1/alpha boundary "
                        "amplification — leave at 0 unless ablating.")
    p.add_argument("--ssim_lambda", type=float, default=0.2)

    # Init
    p.add_argument("--init", choices=["depth", "random", "ply"], default="depth")
    p.add_argument("--init_ply", type=str, default="",
                   help="Required when --init=ply.")
    p.add_argument("--num_init", type=int, default=100_000)
    p.add_argument("--init_extent", type=float, default=1.0,
                   help="Random init: half-side of the [-e, e]^3 cube.")

    # Model
    p.add_argument("--sh_degree", type=int, default=3)

    # Training
    p.add_argument("--max_steps", type=int, default=30_000)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_cache", action="store_true",
                   help="Don't keep loaded views in RAM (slower; use for huge sets).")

    # Densification (DefaultStrategy)
    p.add_argument("--grow_grad2d", type=float, default=0.0002)
    p.add_argument("--grow_scale3d", type=float, default=0.01)
    p.add_argument("--prune_opa", type=float, default=0.005)
    p.add_argument("--refine_start_iter", type=int, default=500)
    p.add_argument("--refine_stop_iter", type=int, default=15_000)
    p.add_argument("--refine_every", type=int, default=100)
    p.add_argument("--reset_every", type=int, default=3000)
    p.add_argument("--absgrad", action="store_true")

    # SH degree warmup
    p.add_argument("--sh_warmup_every", type=int, default=1000,
                   help="Increase active SH degree by 1 every N steps until "
                        "reaching --sh_degree.")

    # Logging / checkpointing
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--render_n_train", type=int, default=4,
                   help="Render this many train views on each --save_every "
                        "boundary (0 = disable).")
    p.add_argument("--render_n_test", type=int, default=4,
                   help="Render this many test views on each --save_every "
                        "boundary (0 = disable; ignored if no test split).")
    p.add_argument("--render_resize", type=int, default=256,
                   help="Resize each AOV thumbnail to this (px). 0 = no resize.")
    p.add_argument("--render_bg_color", type=float, nargs=3,
                   metavar=("R", "G", "B"), default=(0.0, 0.0, 0.0),
                   help="Background color (RGB in [0,1]) used for compositing "
                        "BOTH pred and GT thumbnails. Defaults to black.")
    p.add_argument("--ema_beta", type=float, default=0.99,
                   help="Decay for the EMA of per-step losses shown in stdout. "
                        "Higher = smoother. Bias-corrected so early steps are "
                        "not biased toward 0.")
    p.add_argument("--albedo_srgb", action="store_true",
                   help="When exporting the GSR PLY, treat the predicted "
                        "albedo as sRGB-encoded and convert to linear before "
                        "writing `basecolor_*`. Default: pass through as "
                        "linear (matches Cycles' linear albedo AOV).")
    return p.parse_args()


def _expdecay_factor(step: int, max_steps: int) -> float:
    """gamma = 0.01^(1/max_steps); returns gamma**step."""
    if max_steps <= 0:
        return 1.0
    gamma = 0.01 ** (1.0 / max_steps)
    return gamma ** step


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr


def _git_revision() -> str | None:
    """`git describe --always --dirty` of the repository holding this script, or None."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=12"],
            cwd=Path(__file__).parent, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _write_run_info(path: Path, args: argparse.Namespace) -> None:
    """Record what produced this run: arguments, code revision and package versions."""
    import gsplat
    info = {
        "args": vars(args),
        "git_revision": _git_revision(),
        "command": sys.argv,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gsplat": getattr(gsplat, "__version__", None),
            "numpy": np.__version__,
        },
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(path, "w") as f:
        json.dump(info, f, indent=2)


def main():
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_run_info(out_dir / "args.json", args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    # --- Dataset ---
    train_json = Path(args.dataset) / "transforms_train.json"
    if not train_json.exists():
        raise FileNotFoundError(f"transforms_train.json not found at {train_json}")
    train_set = MultiAOVDataset(str(train_json), cache_in_ram=not args.no_cache)
    if len(train_set) == 0:
        raise RuntimeError(f"empty train set at {train_json}")
    print(f"loaded train set: {len(train_set)} views, "
          f"camera_angle_x={train_set.camera_angle_x:.4f} rad")

    test_json = Path(args.dataset) / "transforms_test.json"
    test_set = None
    if test_json.exists():
        # Test loader does not need to cache (only used at save boundaries).
        test_set = MultiAOVDataset(str(test_json), cache_in_ram=False)
        print(f"loaded test set: {len(test_set)} views")
    else:
        print(f"no test set at {test_json} (will skip test renders)")

    # --- Model + optimizers ---
    cfg = GSConfig(
        sh_degree=args.sh_degree,
        use_rgb=args.use_rgb,
        batch_size=args.batch_size,
    )
    splats, optimizers, base_lrs = create_splats(
        cfg=cfg, dataset=train_set, init_mode=args.init,
        num_init=args.num_init, rng=rng,
        init_extent=args.init_extent,
        init_ply_path=args.init_ply or None,
        device=str(device),
    )
    n_init = splats["means"].shape[0]
    print(f"initialized {n_init} Gaussians (init={args.init})")

    # Reference scene scale: typical Gaussian distance from origin. We just
    # use 1.0 since the renderer normalizes to a unit cube.
    scene_scale = 1.0
    means_lr0 = base_lrs["means"] * math.sqrt(max(1, args.batch_size))

    # --- Densification strategy ---
    strategy = DefaultStrategy(
        prune_opa=args.prune_opa,
        grow_grad2d=args.grow_grad2d,
        grow_scale3d=args.grow_scale3d,
        refine_start_iter=args.refine_start_iter,
        refine_stop_iter=args.refine_stop_iter,
        refine_every=args.refine_every,
        reset_every=args.reset_every,
        absgrad=args.absgrad,
        verbose=False,
    )
    strategy.check_sanity(splats, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    weights = LossWeights(
        rgb=args.w_rgb, alpha=args.w_alpha, depth=args.w_depth,
        albedo=args.w_albedo, roughness=args.w_roughness,
        metallic=args.w_metallic, ior_level=args.w_ior, normal=args.w_normal,
        normal_cosine=args.w_normal_cosine,
    )

    # --- Metrics CSV (raw per-step components + EMA of total) ---
    component_keys = ("rgb", "alpha", "depth", "albedo",
                      "roughness", "metallic", "ior_level", "normal")
    metrics_path = out_dir / "metrics.csv"
    metrics_fields = (["step", "n_gauss", "lr_means", "loss_total"]
                      + [f"loss_{k}" for k in component_keys]
                      + ["loss_total_ema"]
                      + [f"loss_{k}_ema" for k in component_keys]
                      + ["dt_ms"])
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(metrics_fields)

    # --- EMA tracker (bias-corrected) ---
    ema_beta = float(args.ema_beta)
    ema_state: Dict[str, float] = {}    # name -> running EMA (bias-uncorrected)
    ema_step = 0                         # number of EMA updates so far

    def _ema_update(name: str, value: float) -> float:
        cur = ema_state.get(name, 0.0)
        cur = ema_beta * cur + (1.0 - ema_beta) * value
        ema_state[name] = cur
        return cur

    def _ema_corrected(name: str, n_updates: int) -> float:
        """Bias-corrected EMA at the current step count."""
        if n_updates <= 0:
            return ema_state.get(name, 0.0)
        denom = 1.0 - ema_beta ** n_updates
        if denom <= 0.0:
            return ema_state.get(name, 0.0)
        return ema_state.get(name, 0.0) / denom

    print(f"output: {out_dir}")
    t0 = time.time()
    last_t = t0

    for step in range(args.max_steps):
        # --- Sample one view ---
        view: View = train_set.sample(rng).to(device)
        H, W = view.H, view.W
        viewmat = torch.linalg.inv(view.c2w).unsqueeze(0)  # [1, 4, 4] world-to-camera
        K = view.K.unsqueeze(0)                             # [1, 3, 3]

        # --- Adjust LR (means: exp decay) ---
        lr_means = means_lr0 * _expdecay_factor(step, args.max_steps)
        _set_lr(optimizers["means"], lr_means)

        # SH degree warmup.
        cur_sh_degree = (
            min(args.sh_degree, step // max(1, args.sh_warmup_every))
            if args.use_rgb else None
        )

        # --- Forward: two rasterization calls ---
        # gsplat 1.5.3 has no `extra_signals`, so we issue one call per feature
        # space: SH RGB (view-dependent) + raw N-D AOV (view-independent). Both
        # share the same Gaussian parameters. After backward we sum the
        # `means2d.grad` from both branches into one info dict and pass it to
        # DefaultStrategy so densification sees the combined gradient signal.
        means = splats["means"]
        scales = torch.exp(splats["scales"])
        quats = F.normalize(splats["quats"], dim=-1, eps=1e-8)
        opacities = torch.sigmoid(splats["opacities"])

        info_rgb = None
        rgb_pred = None
        depth_from_rgb = None
        if args.use_rgb:
            sh_colors = assemble_sh_colors(splats)              # [N, K, 3]
            rgb_render, _, info_rgb = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities,
                colors=sh_colors,
                viewmats=viewmat, Ks=K,
                width=W, height=H,
                sh_degree=cur_sh_degree,
                render_mode="RGB+ED",
                packed=False,
                absgrad=args.absgrad,
            )
            rgb_pred = rgb_render[..., :3]                      # [1, H, W, 3]
            depth_from_rgb = rgb_render[..., 3:4]               # [1, H, W, 1]
            strategy.step_pre_backward(splats, optimizers, state, step, info_rgb)

        # Per-Gaussian activation BEFORE rasterization: gsplat blends already-
        # activated values, so the rendered tensor lives in the same domain the
        # C++ path tracer expects (sigmoid'd [0,1] AOVs + per-prim unit normal).
        aov_features_activated = activate_aov_features(splats)   # [N, 9]
        aov_render, alpha_aov, info_aov = rasterization(
            means=means, quats=quats, scales=scales, opacities=opacities,
            colors=aov_features_activated,
            viewmats=viewmat, Ks=K,
            width=W, height=H,
            sh_degree=None,
            render_mode="RGB+ED",
            packed=False,
            absgrad=args.absgrad,
        )
        aov_pred = aov_render[..., :AOV_FEATURE_DIM]            # [1, H, W, 9]
        depth_from_aov = aov_render[..., AOV_FEATURE_DIM:AOV_FEATURE_DIM + 1]
        alpha_pred = alpha_aov                                  # [1, H, W, 1]
        depth_pred = depth_from_rgb if args.use_rgb else depth_from_aov
        strategy.step_pre_backward(splats, optimizers, state, step, info_aov)

        # --- Loss ---
        rgb_gt = view.rgb.unsqueeze(0) if args.use_rgb else None
        loss_out = compute_multi_aov_loss(
            rgb_pred=rgb_pred, alpha_pred=alpha_pred,
            depth_pred=depth_pred, aov_pred=aov_pred,
            rgb_gt=rgb_gt,
            alpha_gt=view.alpha.unsqueeze(0),
            depth_gt=view.depth.unsqueeze(0),
            albedo_gt=view.albedo.unsqueeze(0),
            roughness_gt=view.roughness.unsqueeze(0),
            metallic_gt=view.metallic.unsqueeze(0),
            ior_level_gt=view.ior_level.unsqueeze(0),
            normal_gt=view.normal.unsqueeze(0),
            weights=weights,
            aov_indices=AOV_INDICES,
            ssim_lambda=args.ssim_lambda,
        )
        total = loss_out.total

        # --- Backward + densification ---
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        total.backward()

        # Sum the means2d grads from both branches into the AOV info dict so
        # the strategy's densification accumulator sees the combined signal.
        # We only call step_post_backward ONCE (calling it twice would
        # double-trigger refinement at refine boundaries).
        if info_rgb is not None:
            grad_attr = "absgrad" if args.absgrad else "grad"
            g_rgb = getattr(info_rgb["means2d"], grad_attr, None)
            g_aov = getattr(info_aov["means2d"], grad_attr, None)
            if g_rgb is not None and g_aov is not None:
                if args.absgrad:
                    info_aov["means2d"].absgrad = g_aov + g_rgb
                else:
                    info_aov["means2d"].grad = g_aov + g_rgb
            elif g_rgb is not None:
                if args.absgrad:
                    info_aov["means2d"].absgrad = g_rgb.clone()
                else:
                    info_aov["means2d"].grad = g_rgb.clone()
        strategy.step_post_backward(splats, optimizers, state, step, info_aov,
                                    packed=False)
        for opt in optimizers.values():
            opt.step()

        # --- Update EMA every step (cheap; floats only) ---
        comps_step = {k: v.detach().cpu().item() for k, v in loss_out.components.items()}
        total_step = total.item()
        _ema_update("total", total_step)
        for k in component_keys:
            _ema_update(k, comps_step.get(k, 0.0))
        ema_step += 1

        # --- Log / save (display EMA, not per-step) ---
        if (step % args.log_every == 0) or (step == args.max_steps - 1):
            now = time.time()
            dt_ms = (now - last_t) * 1000.0 / max(1, args.log_every)
            last_t = now
            n_gauss = splats["means"].shape[0]
            total_ema = _ema_corrected("total", ema_step)
            comps_ema = {k: _ema_corrected(k, ema_step) for k in component_keys}
            print(
                f"[{step:6d}] N={n_gauss:7d} loss={total_ema:.4f}"
                + "".join(f" {k}={comps_ema[k]:.4f}" for k in component_keys)
                + f" lr_m={lr_means:.2e} dt={dt_ms:.0f}ms"
            )
            with open(metrics_path, "a", newline="") as f:
                row = ([step, n_gauss, lr_means, total_step]
                       + [comps_step.get(k, 0.0) for k in component_keys]
                       + [total_ema]
                       + [comps_ema[k] for k in component_keys]
                       + [dt_ms])
                csv.writer(f).writerow(row)

        if (step > 0 and step % args.save_every == 0) or (step == args.max_steps - 1):
            ckpt_dir = out_dir / f"iter_{step:06d}"
            ckpt_path = ckpt_dir / "point_cloud.ply"
            save_ply(splats, str(ckpt_path))
            print(f"  saved {ckpt_path}")

            # Also export the C++/runtime-compatible `gsr_scene` PLY.
            gsr_path = ckpt_dir / "gsr_scene.ply"
            export_gsr_ply(splats, str(gsr_path), albedo_srgb=args.albedo_srgb)
            print(f"  saved {gsr_path}")

            # Dump pred-vs-GT grids for a few train and test views.
            if args.render_n_train > 0:
                idxs = evenly_spaced_indices(len(train_set), args.render_n_train)
                dump_split_views(
                    splats, train_set, idxs,
                    out_dir=str(ckpt_dir / "renders" / "train"),
                    use_rgb=args.use_rgb, sh_degree=cur_sh_degree,
                    resize_to=args.render_resize, device=str(device),
                    bg_color=tuple(args.render_bg_color),
                )
            if test_set is not None and args.render_n_test > 0:
                idxs = evenly_spaced_indices(len(test_set), args.render_n_test)
                dump_split_views(
                    splats, test_set, idxs,
                    out_dir=str(ckpt_dir / "renders" / "test"),
                    use_rgb=args.use_rgb, sh_degree=cur_sh_degree,
                    resize_to=args.render_resize, device=str(device),
                    bg_color=tuple(args.render_bg_color),
                )
            print(f"  rendered checkpoint views to {ckpt_dir / 'renders'}")

    final_path = out_dir / "gsr_scene.ply"
    export_gsr_ply(splats, str(final_path), albedo_srgb=args.albedo_srgb)
    print(f"saved {final_path}")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
