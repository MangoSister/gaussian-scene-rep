<p align="center">
  <img src="docs/images/cover.png" width="480" alt="Unified Gaussian Primitives: a collage of scenes rendered with Gaussian primitives">
</p>

# <p align="center">[Unified Gaussian Primitives for Scene Representation and Rendering](https://mangosister.github.io/gsr_site/)</p>
### <p align="center">ACM Transactions on Graphics 2026</p>
### <p align="center">Yang Zhou · Songyin Wu · Lingqi Yan</p>

### <p align="center">[Project page](https://mangosister.github.io/gsr_site/) · [paper (ACM DL)](https://doi.org/10.1145/3829352) · [paper (arXiv)](https://arxiv.org/abs/2406.09733)</p>

## Abstract
Searching for a unified scene representation remains a research challenge in computer graphics. Traditional mesh-based representations are unsuitable for dense, fuzzy elements and introduce additional complexity for filtering and differentiable rendering. Conversely, voxel-based representations struggle to model hard surfaces and high-frequency details. We propose a general-purpose rendering primitive based on 3D Gaussian distributions for unified scene representation, featuring versatile appearance ranging from glossy surfaces to fuzzy elements, as well as physically based scattering to enable accurate global illumination. We formulate the rendering theory for the primitive based on non-exponential transport and derive efficient rendering operations to be compatible with Monte Carlo path tracing. The new representation can be converted from different sources, including meshes and 3D Gaussian splatting, and further refined via transmittance optimization thanks to its differentiability. We demonstrate the versatility of our representation in various rendering applications such as global illumination and appearance editing, while naturally supporting arbitrary lighting conditions. With suitable simplification, we further adapt our method to radiance field reconstruction and rendering. We conduct comprehensive comparisons of our representation with existing scene representations, highlighting its efficiency in capturing details and representing aggregate elements.

## Citation

```bibtex
@article{zhou2026unified,
    author = {Zhou, Yang and Wu, Songyin and Yan, Lingqi},
    title = {Unified Gaussian Primitives for Scene Representation and Rendering},
    journal = {ACM Trans. Graph.},
    year = {2026},
    month = sep,
    issue_date = {February 2027},
    volume = {46},
    number = {1},
    doi = {10.1145/3829352},
    articleno = {9},
}
```

## Overview 
This is the code for the paper's renderer. Scenes are made of our volumetric linear transmittance Gaussian primitives that 
each carry a phase function that encodes appearance. The renderer path traces these scenes either on the CPU or on the GPU.
See the paper for technical details.

### What's included

- **`gsr.exe`**, which reads a TOML config and runs the tasks in it:
  - **`render_cpu`:** the reference path tracer. It also has additional features such as batch rendering, glTF
    camera animations, material editing (textures projected onto the scene) and compressed scenes in a custom `.gsrc` format.
  - **`render_gpu`:** a GPU path tracer in Vulkan compute shaders (Slang). It is faster but with fewer features; see
    [CPU and GPU differences](#cpu-and-gpu-differences).
  - **`render_gpu_interactive`:** an **experimental** GPU interactive viewer.
  - Both renderers can denoise with the OptiX denoiser.
  - Utility tasks: `compress_scene` (writes `.gsrc`), `export_scene_asset` (writes a `gsr_scene` PLY),
    `convert_hdri_to_equal_area` (makes sky maps for the GPU) and `tonemap` (EXR to PNG).
- **[`python/guided_conversion/`](python/guided_conversion/README.md):** converts a textured glTF model into a GSR
  scene. Blender renders the model's material channels, and gsplat fits Gaussians to them. **Note:** This is after 
  the original paper, but it turns out to be more convenient (and robust) than the heuristic conversion processes described in the paper (section 7). Therefore, we release this as the more convenient conversion option.
- **Example scenes** (downloaded separately) and commented configs for them in [`configs/`](configs).

### Not included
- Heuristic conversion processes described in the original paper (section 7).
- Radiance field reconstruction described in the original paper (section 8).

## Requirements

- 64-bit Windows and an NVIDIA GPU with a current driver.
- Visual Studio 2022.
- [CMake](https://cmake.org/download/) 3.23 or later, installed separately and on `PATH`.
- [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12.
- [OptiX SDK](https://developer.nvidia.com/designworks/optix/download) 9.1.0, for the denoiser.
- [vcpkg](https://github.com/microsoft/vcpkg). The build installs the C++ dependencies from `vcpkg.json` with it, at the
  versions pinned there.
- Git and an internet connection for the first build, which fetches the submodules, the vcpkg packages and Slang.
- Python 3, to download the example scenes (standard library only).
- Optional: the Vulkan SDK, for Vulkan validation layers (`-v 1`). The build doesn't need it.

This is the configuration the release was built and tested on. Other versions may work, but haven't been tested.

| Component | Tested version |
|---|---|
| Windows | 11 (build 26300) |
| GPU and driver | GeForce RTX 5090, driver 610.88 |
| Visual Studio | 2022 Community 17.14 (MSVC 14.44) |
| CMake | 4.2.1 |
| CUDA Toolkit | 12.8 (12.8.61) |
| OptiX SDK | 9.1.0 |
| vcpkg | 2026-11-30 |
| Python | 3.13 (scene download), 3.10 (conversion pipeline) |

The conversion pipeline has its own requirements (Blender, PyTorch, gsplat); see its
[README](python/guided_conversion/README.md).

## Build

In PowerShell:

```powershell
git clone https://github.com/MangoSister/gaussian-scene-rep.git
cd gaussian-scene-rep
.\build.ps1 -vcpkg_dir <vcpkg folder> -optix_dir "<OptiX SDK 9.1.0 folder>"
```
The first build may take several minutes, mostly for vcpkg. The result is `build\bin\Release\gsr.exe`. The executable finds its shaders and the `data` folder in the source tree it was built from. Rebuild if you move the repository.

## Quick start

Render a scene that needs no downloads (random Gaussians over a ground disk):

```powershell
.\build\bin\Release\gsr.exe -c configs\builtin\render_cpu.toml
.\build\bin\Release\gsr.exe -c configs\builtin\render_gpu.toml
.\build\bin\Release\gsr.exe -c configs\builtin\viewer.toml
```

Each run writes a timestamped folder in the current directory (or the config's `output_dir`), with one subfolder
per task (`task_0`, ...) and a `log.txt`. The renderers save linear EXR images, such as `render_cpu_spp64.exr`, and `_denoised.exr` versions
when denoising is on.

Then download the example scenes and render them:

```powershell
python scripts\download_scenes.py --list
python scripts\download_scenes.py sir_frog          # or: all
.\build\bin\Release\gsr.exe -c configs\sir_frog\render_cpu.toml
```

The scenes go into `data\scene\<name>\` (see [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md) for their licenses):

<p align="center">
  <img src="docs/images/sir_frog.png" width="32%" alt="sir_frog: a frog knight with a sword and a shield">
  <img src="docs/images/color_tree.png" width="32%" alt="color_tree: a pine tree with multicolored needles over a ground disk">
  <img src="docs/images/checkerboards.png" width="32%" alt="checkerboards: intersecting checkerboard panels over a ground disk">
  <br><code>sir_frog</code>, <code>color_tree</code> and <code>checkerboards</code>
</p>
<p align="center">
  <img src="docs/images/teaser_night.png" width="49%" alt="teaser, night version: a console table lit by candles, light sabers and a neon sign">
  <img src="docs/images/teaser_day.png" width="49%" alt="teaser, day version: the same room in daylight">
  <br><code>teaser</code>, night and day versions
</p>

| Scene | Size | Configs |
|---|---|---|
| `sir_frog` | 290 MiB | CPU, GPU, viewer; `eval_batch` reproduces the conversion results; `convert_hdri` |
| `color_tree` | 23 MiB | CPU, GPU, viewer; `render_cpu_gsrc` renders the compressed `.gsrc`, made by `compress` |
| `checkerboards` | 4 MiB | CPU, GPU, viewer |
| `teaser` | 249 MiB | Night and day versions (`*_day.toml`, lit by a sky HDRI) of: CPU still, CPU camera animation, GPU, viewer. 5.5M Gaussians, so the configs use small sizes |

Command-line options: `-c <config>` (required), `-r <folder>` sets the asset root (default: `data`), `-n <threads>`,
`-d <GPU index>`, `-v 1` turns on Vulkan validation.

## Configs

A config declares assets, then a list of tasks that run in order. The files in [`configs/`](configs) are commented
and are the best starting point. In short:

```toml
[gaussian_scene]
[[gaussian_scene.frog.models]]              # one entry per model; the same file can be placed several times
path = "scene/sir_frog/sir_frog_gsr.ply"    # relative paths start at the asset root
alpha_type = "scale"                        # "scale" for 3DGS-style opacity (python/guided_conversion), else "raw"
transform.translation = [0.0, 0.0, 0.0]     # optional: also rotation.euler (degrees), rotation.quat, scale

[[task]]
type = "render_cpu"
scene = "gaussian_scene.frog"
render_width = 1024
render_height = 1024
spp = 256
bounces = 8
camera.type = "perspective"
camera.pos = [2.0, -3.4, 1.4]
camera.target = [0.0, 0.0, -0.1]
camera.up = [0.0, 0.0, 1.0]
camera.vfov = 35.5
camera.aspect = 1.0
sky.map = "scene/sir_frog/hdri/train/sunset.hdr"
```

GSR scenes are Z-up. The common task settings:

| Setting | Meaning |
|---|---|
| `render_width`, `render_height`, `spp`, `bounces` | Required. |
| `spp_prog_interval` | Also save the image every this many samples (default 32). |
| `camera.*` | `type = "perspective"`, with `vfov` or `hfov` (degrees) and `aspect`. Place it with `pos`/`target`/`up` or a `to_world` transform. |
| `[[task.light]]` | `directional` (`L`, `dir` toward the light) or `point` (`pos`, and `I`, or `color` and `power`). |
| `sky.*` | An environment map: `map` (`.hdr`/`.exr`), `strength`, `to_world`. On the CPU, `transform_y_up` (default `true`) treats the map as Y-up, and `sky.ambient = [r, g, b]` gives a constant sky instead. |
| `backdrop` | The color seen by camera rays that miss the scene, instead of the sky. |
| `denoise` | Also save an OptiX-denoised image. |
| `clamp_indirect`, `bounce_offset`, `rng_seed` | Firefly clamp (default 10), ray offset after each bounce (default 0), seed. |
| `crop_start_x`, `crop_start_y`, `crop_width`, `crop_height` | Render a part of the image. |
| `task_dir`, `override` | Name a task's output folder; `override = N` copies the settings of task N (counting from 0) and changes the ones given. |

Settings for `render_cpu` only:

| Setting | Meaning |
|---|---|
| `tone_mapper.type` | Also save PNGs: `aces`, `agx` (with `look`: `none`, `golden`, `punchy`) or `khronos_pbr_neutral`; `exposure`. |
| `pixel_filter.type` | `box` (default), `gaussian` or `blackman_harris`, with `width`. |
| `camera_transforms` | Render every camera in a NeRF-style `transforms_*.json`, one PNG per view (as in `configs/sir_frog/eval_batch.toml`). |
| `camera_animation` | Render the frames of a glTF camera animation, declared under `[camera_animation]` (as in `configs/teaser/render_cpu_animation.toml`). `camera_animation_offset` and `camera_animation_count` pick the frames. |
| `material_editor.*` | Override the materials at render time. `type = "triplanar"` projects a textured `bsdf` and a `normal_map` asset (declared under `[bsdf]`, `[normal_map]` and `[texture]`) onto the scene along the three axes, with `blend_sharpness` and `axis_scale`. |

Models can also be built in, without a file: `builtin = "random"`, `"ellipsoid"` or `"cylinder"`, as in
`configs/builtin/`.

## CPU and GPU differences

The CPU renderer (`render_cpu`) should be treated as the reference. The GPU renderer (`render_gpu`) and the interactive viewer differ as follows:

- **Sky:** the GPU needs the sky map in an equal-area layout. Make one with the `convert_hdri_to_equal_area` task
  (`configs/sir_frog/convert_hdri.toml`). The GPU always treats the map as Z-up, like `transform_y_up = false` on the
  CPU, and has no constant `ambient` sky.
- **Materials:** for Gaussians whose microflake distribution isn't a single normal, the GPU shades with one sampled
  normal instead of the CPU's full estimator. It also uses isotropic roughness.
- **Not on the GPU:** `.gsrc` scenes, `material_editor`, camera animations and batches, `tone_mapper` and
  `pixel_filter`.
- **Defaults:** `denoise` is on by default on the GPU and off on the CPU.

## Interactive viewer

`render_gpu_interactive` opens a window and keeps refining the image while the camera is still. See the viewer GUI for controls.

**Warning:** the viewer is experimental because admittedly the method is not fast enough to run larger scenes at smooth framerate. Start with smaller scenes and resolutions.

## Converting your own models

See [`python/guided_conversion/`](python/guided_conversion/README.md).

## Scene files

- **`gsr_scene` PLY:** binary little-endian, with `gsr_scene` as the first header comment and 29 `float32` properties
  per Gaussian: position `x y z`; `scale_0..2` (standard deviations); `rot_0..3` (WXYZ quaternion);
  `intensity_scale`; the SGGX matrix `sggx_xx xy yy xz yz zz`; `basecolor_r g b` (linear); `ax`, `ay`; `metallic`; `ior`; `specular_r0_mul` (scales F0, 1 is neutral); `specular_trans`; `emissive_r g b`.
  A microflake distribution that is a single normal `n` is stored as `sggx_xx xy yy = n` and `sggx_xz yz zz = 0`.
  Gaussians with emission become lights.
- **3DGS PLY:** standard 3D Gaussian Splatting files also load (with `alpha_type = "scale"`). Our renderer will treat them as rough dielectric Gaussians colored by their DC term.
- **`.gsrc`:** a compressed version of a scene for `render_cpu`. Each Gaussian takes 34 bytes, and materials share a
  codebook of up to 256 entries. Make one with `compress_scene` (`configs/color_tree/compress.toml`).
  `src/gaussian_compress.h` describes the layout.

## Repository layout

```
src/                  GSR: scene loading, kd-tree, CPU renderer, GPU renderer and viewer, .gsrc
src/shaders/          Slang shaders of the GPU renderer
src/ks/               support library: math, sampling, images, cameras, lights, Vulkan and CUDA helpers
src/ks/deps/          third-party submodules
python/               the conversion pipeline, and the generator of src/shaders/sorting_networks.slang
configs/              example configs
scripts/              download_scenes.py
docs/images/          the images in this README
data/                 Fonts shipped with the repo; downloaded scenes go into data/scene/
```

## License

The code is released under the [Apache License 2.0](LICENSE). Third-party code and libraries are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The example scenes have their own licenses, listed in
[DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).
