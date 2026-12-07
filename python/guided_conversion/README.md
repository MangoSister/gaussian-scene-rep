# AOV-guided conversion

Converts a glTF model with Principled BSDF materials into a GSR Gaussian scene (`gsr_scene.ply`):

1. **Dataset** (`blender_synthetic_dataset.py`, run inside Blender): renders the model under an HDRI from 200 training views and 30 test views. Each view is one multilayer EXR holding the lit image, depth, and the material AOVs: albedo, roughness, metallic, specular IOR level, and world-space normal.
2. **Training** (`gs_train.py`): fits 3D Gaussians to the AOVs with gsplat. Each Gaussian carries its own material parameters and normal.
3. **Export** (`gs_export_gsr.py`): writes the Gaussians and their materials in the `gsr_scene` PLY format. Training also does this itself, at every checkpoint and at the end.
4. **Evaluation** (`eval_render_metrics.py`): compares GSR renders of the test views with the dataset's ground truth.

## Requirements

- Windows 10/11 and an NVIDIA GPU. The scripts were tested on an RTX 5090.
- **Blender 5.0 or later**, tested with 5.0.1 and 5.2.1. The dataset script uses compositor APIs that are new in 5.0.
- **Python 3.10**, for example in a conda environment.
- **CUDA Toolkit 12.8** and **Visual Studio 2022**, to compile gsplat's CUDA kernels.

## Install

```bat
conda create -n gsr python=3.10
conda activate gsr
pip install -r python\guided_conversion\requirements.txt
```

Then build gsplat from source against that torch. This takes a few minutes and finds Visual Studio and CUDA 12.8 (`CUDA_PATH`) by itself:

```bat
pip install gsplat==1.5.3 --no-binary gsplat --no-build-isolation
```

- `--no-binary gsplat` skips PyPI's pure-Python wheel, which would compile the CUDA kernels on first use instead.
- `--no-build-isolation` lets the build see the installed torch.
- The kernels are compiled for the GPUs in the machine. Set `TORCH_CUDA_ARCH_LIST` to build for others.

Optional extras:

- **LPIPS and FLIP**, for `eval_render_metrics.py`: `pip install lpips==0.1.4 flip-evaluator==1.7`. The script skips any metric whose package is missing.
- **fused-ssim**: `gs_losses.py` uses it when it is installed and falls back to a plain PyTorch SSIM otherwise. The results here were produced without it.

## Usage

The commands below convert Sir Frog, and run from the repository root. Download its source model and HDRIs first:

```bat
python scripts\download_scenes.py sir_frog
```

This puts `sir_frog.glb` and its HDRIs in `data\scene\sir_frog\`. To convert your own model, use your own paths. The HDRI folder needs this layout:

```
hdri/
  train/   exactly one HDRI: lights the training views and the primary test views
  test/    any number of extra HDRIs: the test views are re-rendered under each one (images only), to evaluate
           re-rendering under novel lighting conditions
```

**1. Render the dataset** (about 6 minutes for Sir Frog on an RTX 5090). The defaults are the settings used for the paper:

```bat
blender -b -P python\guided_conversion\blender_synthetic_dataset.py -- --gltf data\scene\sir_frog\sir_frog.glb --hdri_dir data\scene\sir_frog\hdri --output_dir data\scene\sir_frog\dataset
```

This writes:
- `train/r_NNN.exr` and `test/r_NNN.exr`
- `transforms_train.json` and `transforms_test.json`, NeRF-style cameras
- `test/r_NNN_<hdri>.exr` for each extra test HDRI
- `dataset_meta.json`, which records the arguments and the normalization

**2. Train** (30k steps, about 9 minutes for Sir Frog on an RTX 5090):

```bat
python python\guided_conversion\gs_train.py --dataset data\scene\sir_frog\dataset --output runs\sir_frog
```

`runs\sir_frog\gsr_scene.ply` is the converted scene. Next to it:
- `args.json`: the arguments, git revision and package versions
- `metrics.csv`: the losses
- `iter_NNNNNN\`: checkpoints, with pred-vs-ground-truth thumbnails in `renders\`

By default all training views are cached in RAM, about 16 GB for 200 views at 1200x1200. Pass `--no_cache` to read them from disk instead, which is slower.

Training is not bit-for-bit reproducible, because gsplat's backward pass accumulates gradients with atomic adds. Reruns give slightly different scenes and metrics.

**3. Re-export a checkpoint** without retraining:

```bat
python python\guided_conversion\gs_export_gsr.py --checkpoint runs\sir_frog\iter_029999\point_cloud.ply --out runs\sir_frog\sir_frog_gsr.ply
```

**4. Render with GSR.** `configs\sir_frog\render_cpu.toml`, `render_gpu.toml` and `viewer.toml` render the downloaded conversion, `data\scene\sir_frog\sir_frog_gsr.ply`. To render your own, change the model `path` (relative to `data\`, or absolute).

The converted scene needs `alpha_type = "scale"`. To match Blender's lighting, an HDRI used as `sky.map` needs this orientation (the GPU renderers take the HDRI in the equal-area layout; see `configs\sir_frog\render_gpu.toml`):

```toml
sky.transform_y_up = false
sky.to_world.matrix_rm = [
    -1.0, 0.0, 0.0, 0.0,
     0.0, 1.0, 0.0, 0.0,
     0.0, 0.0, 1.0, 0.0,
     0.0, 0.0, 0.0, 1.0,
]
```

**5. Evaluate.** `configs\sir_frog\eval_batch.toml` renders every test camera of `data\scene\sir_frog\dataset` with `render_cpu`, once under each of the six HDRIs:
- 1200x1200, the dataset resolution
- 64 spp, 8 bounces, denoised
- over black, like the ground truth

The renders go to `<run folder>\<hdri>\r_NNN.png`. This takes about 70 minutes on a 16-core CPU.

```bat
gsr.exe -c configs\sir_frog\eval_batch.toml
python python\guided_conversion\eval_render_metrics.py --render_dir <run folder>\sunset --dataset_dir data\scene\sir_frog\dataset --out runs\sir_frog\metrics_sunset.json
python python\guided_conversion\eval_render_metrics.py --render_dir <run folder>\city --dataset_dir data\scene\sir_frog\dataset --light city --out runs\sir_frog\metrics_city.json
```

This reports PSNR, SSIM, and, when their packages are installed, LPIPS and FLIP.
- **Training HDRI** (sunset): the renders are compared with `test/r_NNN.exr`.
- **Novel lighting HDRI** (re-rendering): pass `--light <name>`; the renders are compared with `test/r_NNN_<name>.exr`.

## Example Results

These are for Sir Frog, regenerated with the commands above (Blender 5.2.1, gsplat 1.5.3, RTX 5090). Training ended with 1.05M Gaussians. Since training isn't deterministic, a rerun gives slightly different numbers.

GSR renders: `render_cpu`, 1200x1200, 64 spp, 8 bounces, OptiX-denoised, black background. Each is about 24 s per view on a Ryzen 9 9950X3D.

Each row is the mean over the 30 test views. The model was trained under `sunset` only; the other rows are re-rendering under novel lighting conditions.

| HDRI | PSNR | SSIM | LPIPS | FLIP |
|---|---|---|---|---|
| sunset (training) | 36.96 | 0.9780 | 0.0485 | 0.0242 |
| bridge | 37.32 | 0.9758 | 0.0496 | 0.0233 |
| city | 34.84 | 0.9689 | 0.0519 | 0.0300 |
| fireplace | 36.75 | 0.9783 | 0.0500 | 0.0264 |
| forest | 38.17 | 0.9801 | 0.0461 | 0.0229 |
| night | 39.26 | 0.9820 | 0.0483 | 0.0195 |

## Limitations

- **Materials:** only the Principled BSDF is read and gets valid AOVs.
- **Ignored inputs:**
  - Emission, transmission, alpha, coat, sheen and subsurface are ignored, as are lights in the glTF file.
  - The exported `ior` is fixed at 1.5. The Specular IOR Level input becomes `specular_r0_mul`; 0.5 in Blender maps to 1.0, which is neutral.
- **Coordinates:** the converted scene is in the dataset's normalized space: Blender's Z-up world, centered, with the longest side 2. `dataset_meta.json` → `normalization` holds the transform from the original glTF space, `p_norm = scale * p_gltf + offset`.
- **Rendering:** the scene needs `alpha_type = "scale"`, and an HDRI sky needs the orientation shown above.
- **Memory:** training uses about 16 GB of RAM with the default view cache. Use `--no_cache` on machines with less.
