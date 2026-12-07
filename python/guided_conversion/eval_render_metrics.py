"""Evaluate GSR batch renders against synthetic-dataset ground truth.

GSR's `render_cpu` batch mode writes one PNG per test view (clamp + linear->sRGB,
black background). This script pairs each render with the synthetic dataset's
ground-truth EXR, composites the GT the same way (premultiplied RGB over black,
clamp, linear->sRGB, 8-bit quantize), and reports PSNR / SSIM / LPIPS / FLIP.

A batch render is lit by a single HDRI (the render TOML's `sky.map`). Pass
`--light` to evaluate re-rendering under a novel lighting condition: with
`--light bridge` the renders are paired with the ground truth
test/r_NNN_bridge.exr; omit it for the primary training-HDRI ground truth
test/r_NNN.exr. To evaluate several
HDRIs, render each one separately (one batch run per `sky.map`) and run this
script once per render dir with the matching `--light`.

Metrics are full-frame (matching GS-IR's eval convention: black background, no
masking) plus a supplementary foreground-masked PSNR (GT alpha > 0.5).

PSNR and SSIM match the implementations used by 3DGS and GS-IR, for parity. SSIM is
Wang et al. (2004) with an 11x11 Gaussian window (sigma 1.5), following pytorch-ssim
(MIT; see THIRD_PARTY_NOTICES.md). LPIPS uses the `lpips`
package (VGG); it is skipped with a warning if `lpips` is not installed. FLIP
uses the `flip-evaluator` package (NVIDIA LDR-FLIP on sRGB inputs); it is
likewise skipped with a warning if the package is not installed.

Usage:
  python eval_render_metrics.py --render_dir <gsr batch output dir> \
      --dataset_dir <synthetic dataset dir> [--light <hdri name>] [--out metrics.json]
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Reuse the canonical multilayer-EXR reader.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from gs_dataset import _read_multilayer_exr  # noqa: E402

try:
    import lpips as _lpips_lib
    _HAVE_LPIPS = True
except ImportError:
    _HAVE_LPIPS = False

try:
    import flip_evaluator as _flip_lib
    _HAVE_FLIP = True
except ImportError:
    _HAVE_FLIP = False


# ----------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------

def _linear_to_srgb(c):
    """Clamp scene-linear to [0, 1] and apply the sRGB OETF (matches GSR's
    ks::linear_to_srgb / composite_and_save_to_png)."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


# ----------------------------------------------------------------------------
# Metrics: PSNR, and SSIM following pytorch-ssim (github.com/Po-Hsun-Su/pytorch-ssim, MIT)
# ----------------------------------------------------------------------------

def psnr(img1, img2):
    mse = ((img1 - img2) ** 2).mean()
    return (20.0 * torch.log10(1.0 / torch.sqrt(mse))).item()


def psnr_masked(img1, img2, mask):
    # img: [3, H, W]; mask: [H, W] bool. MSE over foreground pixels only.
    m = mask.unsqueeze(0).expand_as(img1)
    diff2 = (img1 - img2) ** 2
    mse = diff2[m].mean()
    return (20.0 * torch.log10(1.0 / torch.sqrt(mse))).item()


def _gaussian(window_size, sigma):
    g = torch.tensor([math.exp(-((x - window_size // 2) ** 2) / float(2 * sigma ** 2))
                      for x in range(window_size)])
    return g / g.sum()


def _create_window(window_size, channel):
    _1d = _gaussian(window_size, 1.5).unsqueeze(1)
    _2d = _1d.mm(_1d.t()).float().unsqueeze(0).unsqueeze(0)
    return _2d.expand(channel, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size=11):
    # img: [1, C, H, W].
    channel = img1.size(-3)
    window = _create_window(window_size, channel).type_as(img1)
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=channel)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channel) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()


# ----------------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------------

def _load_render(path):
    """GSR batch PNG -> [H, W, 3] float in [0, 1] (already 8-bit sRGB)."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return arr


def _load_gt(exr_path):
    """Synthetic GT EXR -> ([H, W, 3] float sRGB in [0,1], [H, W] alpha).

    The `image` layer is scene-linear premultiplied RGBA. Compositing over a
    black background leaves the premultiplied RGB unchanged; then clamp +
    linear->sRGB + 8-bit quantize to match GSR's PNG output exactly.
    """
    layers = _read_multilayer_exr(exr_path)
    image = layers["image"]                       # [H, W, 4], linear
    rgb_lin = image[..., :3]                      # premultiplied; over black == itself
    alpha = np.clip(image[..., 3], 0.0, 1.0)
    srgb = _linear_to_srgb(rgb_lin)               # clamped [0, 1]
    quantized = np.clip(np.round(srgb * 255.0), 0.0, 255.0) / 255.0
    return quantized.astype(np.float32), alpha.astype(np.float32)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Evaluate GSR batch renders against synthetic GT.")
    ap.add_argument("--render_dir", required=True,
                    help="Directory with GSR batch renders (r_NNN.png).")
    ap.add_argument("--dataset_dir", required=True,
                    help="Synthetic dataset dir (transforms_test.json + test/*.exr).")
    ap.add_argument("--light", default=None,
                    help="HDRI test-map name (e.g. bridge) the renders were lit "
                         "by. Pairs them with the novel-lighting GT "
                         "test/r_NNN_<light>.exr. Omit for the primary "
                         "training-HDRI GT test/r_NNN.exr.")
    ap.add_argument("--out", default=None,
                    help="Optional path to write per-view + mean metrics as JSON.")
    args = ap.parse_args()

    # A render under a novel lighting condition is compared against
    # test/r_NNN_<light>.exr; the primary (training-HDRI) render against
    # test/r_NNN.exr.
    suffix = f"_{args.light}" if args.light else ""

    # Sanity-check the light name against the dataset's known test HDRIs.
    meta_path = os.path.join(args.dataset_dir, "dataset_meta.json")
    if args.light and os.path.isfile(meta_path):
        with open(meta_path) as f:
            stems = json.load(f).get("lighting", {}).get("extra_test_map_stems", [])
        if stems and args.light not in stems:
            print(f"WARNING: --light '{args.light}' is not in dataset_meta.json "
                  f"extra_test_map_stems {stems}.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    lpips_model = None
    if _HAVE_LPIPS:
        lpips_model = _lpips_lib.LPIPS(net="vgg").to(device).eval()
    else:
        print("WARNING: `lpips` package not installed; LPIPS will be skipped. "
              "Install with `pip install lpips`.")

    if not _HAVE_FLIP:
        print("WARNING: `flip-evaluator` package not installed; FLIP will be "
              "skipped. Install with `pip install flip-evaluator`.")

    transforms_path = os.path.join(args.dataset_dir, "transforms_test.json")
    with open(transforms_path) as f:
        frames = json.load(f)["frames"]

    print(f"evaluating light: {args.light or '(primary)'}  ({len(frames)} views)")

    per_view = []
    with torch.no_grad():
        for frame in frames:
            file_path = frame["file_path"]
            stem = os.path.basename(file_path)
            render_path = os.path.join(args.render_dir, stem + ".png")
            exr_path = os.path.normpath(
                os.path.join(args.dataset_dir, file_path + suffix + ".exr"))
            if not os.path.isfile(render_path):
                sys.exit(f"missing render: {render_path}")
            if not os.path.isfile(exr_path):
                sys.exit(f"missing ground-truth EXR: {exr_path}")

            render = _load_render(render_path)            # [H, W, 3]
            gt, alpha = _load_gt(exr_path)                 # [H, W, 3], [H, W]
            if render.shape != gt.shape:
                sys.exit(f"resolution mismatch for {stem}: render {render.shape} "
                         f"vs GT {gt.shape}. Set render_width/height to the GT size.")

            r = torch.from_numpy(render).permute(2, 0, 1).to(device)   # [3, H, W]
            g = torch.from_numpy(gt).permute(2, 0, 1).to(device)
            mask = torch.from_numpy(alpha > 0.5).to(device)            # [H, W]

            rec = {
                "view": stem,
                "psnr": psnr(r, g),
                "ssim": ssim(r.unsqueeze(0), g.unsqueeze(0)),
                "psnr_fg": psnr_masked(r, g, mask),
            }
            if lpips_model is not None:
                # `normalize=True` => inputs are [0, 1] (lpips otherwise expects [-1, 1]).
                rec["lpips"] = lpips_model(r.unsqueeze(0), g.unsqueeze(0),
                                           normalize=True).item()
            if _HAVE_FLIP:
                # flip_evaluator.evaluate expects HWC float32 sRGB in [0, 1];
                # both `render` and `gt` are already in that form.
                _, mean_flip, _ = _flip_lib.evaluate(gt, render, "LDR")
                rec["flip"] = float(mean_flip)
            per_view.append(rec)
            line = (f"{stem}  psnr={rec['psnr']:.3f}  ssim={rec['ssim']:.4f}  "
                    f"psnr_fg={rec['psnr_fg']:.3f}")
            if "lpips" in rec:
                line += f"  lpips={rec['lpips']:.4f}"
            if "flip" in rec:
                line += f"  flip={rec['flip']:.4f}"
            print(line)

    if not per_view:
        sys.exit("no test frames found")

    keys = ["psnr", "ssim", "psnr_fg"]
    if lpips_model is not None:
        keys.append("lpips")
    if _HAVE_FLIP:
        keys.append("flip")
    means = {k: float(np.mean([v[k] for v in per_view])) for k in keys}
    print("\n=== mean over %d views (light: %s) ===" % (len(per_view), args.light or "primary"))
    for k in keys:
        print(f"  {k:8s} {means[k]:.4f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"light": args.light, "mean": means, "per_view": per_view},
                      f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
