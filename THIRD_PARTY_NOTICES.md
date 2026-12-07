# Third-party notices

GSR's own code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). It builds on the libraries below, and
some of its files adapt code from other projects. Where a license asks for its copyright notice and text to be
reproduced, they are at the end of this file.

The example scenes are listed in [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).

## Libraries

These are not stored in this repository. They are git submodules under `src/ks/deps/`, installed by vcpkg from
`vcpkg.json`, or downloaded by CMake. Builds of GSR include them.

| Library | License | Obtained as |
|---|---|---|
| [Dear ImGui](https://github.com/ocornut/imgui) | MIT | submodule |
| [stb](https://github.com/nothings/stb) | MIT or public domain (Unlicense) | submodule |
| [tinyexr](https://github.com/syoyo/tinyexr) | BSD-3-Clause | submodule |
| [tinygltf](https://github.com/syoyo/tinygltf) | MIT | submodule |
| [toml++](https://github.com/marzer/tomlplusplus) | MIT | submodule |
| [cxxopts](https://github.com/jarro2783/cxxopts) | MIT | submodule |
| [spdlog](https://github.com/gabime/spdlog) (includes {fmt}) | MIT | submodule |
| [Slang](https://github.com/shader-slang/slang) | Apache-2.0 WITH LLVM-exception | downloaded by CMake |
| [Eigen](https://eigen.tuxfamily.org) | MPL-2.0 | vcpkg |
| [oneTBB](https://github.com/uxlfoundation/oneTBB) | Apache-2.0 | vcpkg |
| [Embree 3](https://github.com/RenderKit/embree) | Apache-2.0 | vcpkg |
| [LZ4](https://github.com/lz4/lz4) (library) | BSD-2-Clause | vcpkg |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | Apache-2.0 or MIT | vcpkg |
| [Vulkan-Loader](https://github.com/KhronosGroup/Vulkan-Loader) | Apache-2.0 | vcpkg |
| [Vulkan-Utility-Libraries](https://github.com/KhronosGroup/Vulkan-Utility-Libraries) | Apache-2.0 | vcpkg |
| [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | MIT | vcpkg |
| [volk](https://github.com/zeux/volk) | MIT | vcpkg |
| [GLFW](https://github.com/glfw/glfw) | Zlib | vcpkg |
| [tinyply](https://github.com/ddiakopoulos/tinyply) | public domain (or BSD-2-Clause) | vcpkg |
| [JSON for Modern C++](https://github.com/nlohmann/json) | MIT | vcpkg |
| CUDA Toolkit, OptiX SDK | NVIDIA's license agreements | installed by you |

The Python conversion scripts use packages installed with pip (`python/guided_conversion/requirements.txt`). They
are not part of this repository and keep their own licenses.

## Font

`data/CascadiaCode.ttf` is [Cascadia Code](https://github.com/microsoft/cascadia-code), Copyright (c) 2019 - Present,
Microsoft Corporation, with Reserved Font Name Cascadia Code. It is licensed under the SIL Open Font License 1.1,
included as `data/CascadiaCode_LICENSE.txt`.

## Code adapted from other projects

| Where | What | Source | License |
|---|---|---|---|
| `src/ks/assertion.h`, `assertion.cpp` | assertion macros | [PPK_ASSERT](https://github.com/gpakosz/PPK_ASSERT), Gregory Pakosz | WTFPL v2 (text in the files) |
| `src/optix_denoiser.h` | OptiX denoiser wrapper | NVIDIA | BSD-3-Clause (text in the file) |
| `src/ks/gpu/ksvk.h`, `ksvk.cpp` | Vulkan debug utilities, acceleration structure and shader binding table builders | [nvpro_core](https://github.com/nvpro-samples/nvpro_core) (nvvk), NVIDIA | Apache-2.0 |
| `src/gaussian.h` | kd-tree | [pbrt-v4](https://github.com/mmp/pbrt-v4) | Apache-2.0 |
| `src/ks/sobol.h`, `sobol.cpp` | sampling sequences | pbrt-v4 | Apache-2.0 |
| `src/ks/sobol.cpp` | Sobol generator matrices | [pbrt](https://github.com/mmp/pbrt-v4)'s, by Leonhard Grünschloss, from the direction numbers of [Joe and Kuo](https://web.maths.unsw.edu.au/~fkuo/sobol/) | MIT; BSD-3-Clause |
| `src/ks/sobol.h`, `sobol.cpp` | stochastic Sobol sampling | [stochastic-generation](https://github.com/Andrew-Helmer/stochastic-generation), Andrew Helmer | MIT |
| `src/ks/barray.h`, `src/ks/texture.h` | blocked arrays, EWA texture filtering | [pbrt-v3](https://github.com/mmp/pbrt-v3) | BSD-2-Clause |
| `src/gaussian.h` | ray hit list | Embree's "Next Hit" tutorial | Apache-2.0 |
| `src/gaussian.h`, `src/shaders/gaussian.slang`, `src/ks/ray.h` | ray/ellipsoid intersection and ray offset, from *Ray Tracing Gems* chapters 6 and 7 | [ray-tracing-gems](https://github.com/Apress/ray-tracing-gems), NVIDIA | MIT |
| `src/ks/tonemap.h`, `src/shaders/forward_renderer.slang` | ACES and AgX tone mapping | [three.js](https://github.com/mrdoob/three.js); [Filament](https://github.com/google/filament); Stephen Hill's ACES fit via [BakingLab](https://github.com/TheRealMJP/BakingLab); [minimal AgX](https://iolite-engine.com/blog_posts/minimal_agx_implementation) by Benjamin Wrensch | MIT; Apache-2.0; MIT; MIT |
| `src/shaders/forward_renderer.slang` | Khronos PBR Neutral tone mapping | [KhronosGroup/ToneMapping](https://github.com/KhronosGroup/ToneMapping) | Apache-2.0 |
| `src/ks/maths.h` | float to half conversion | OpenEXR 2.x `half.cpp`, Industrial Light & Magic | BSD-3-Clause |
| `src/ks/maths.h` | half to float conversion | [FP16](https://github.com/Maratyszcza/FP16), Marat Dukhan | MIT |
| `src/ks/rng.h` | gamma and beta sampling | NumPy's legacy distributions (randomkit, Robert Kern) | MIT |
| `src/ks/rng.h`, `src/ks/gpu/shaders/common.slang` | inverse spherical Fibonacci mapping | Inigo Quilez, [Shadertoy lllXz4](https://www.shadertoy.com/view/lllXz4) | MIT |
| `src/ks/cuda/vecmath.cuh` | 4x4 matrix inverse | [Ion](https://github.com/google/ion), Google | Apache-2.0 |
| `python/guided_conversion/eval_render_metrics.py` | SSIM | [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim), Po-Hsun Su | MIT |

Smaller snippets are credited by link in the source, among them hash functions collected by Jarzynski and Olano
([Shadertoy XlGcRh](https://www.shadertoy.com/view/XlGcRh)), MurmurHash64A (Austin Appleby, public domain), and
answers on Stack Overflow.

## Notices

### Apache License 2.0

The text is in [LICENSE](LICENSE). Copyright notices of the adapted Apache-2.0 code:

- pbrt-v4: Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
- nvpro_core: Copyright (c) 2019-2024, NVIDIA CORPORATION. All rights reserved.
- Filament: Copyright (C) 2021 The Android Open Source Project.
- Ion: Copyright 2017 Google Inc. All Rights Reserved.
- KhronosGroup/ToneMapping: Copyright 2024 The Khronos Group, Inc.
- Embree: Copyright 2009-2021 Intel Corporation.

### MIT License

Applies to the code adapted from:

- three.js: Copyright (c) 2010-2026 three.js authors
- BakingLab: Copyright (c) 2016 MJP (the ACES fit is by Stephen Hill)
- minimal AgX: Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch)
- FP16: Copyright (c) 2017 Facebook Inc.; Copyright (c) 2017 Georgia Institute of Technology; Copyright 2019 Google LLC
- stochastic-generation: Copyright 2021 Andrew Helmer
- pbrt's Sobol matrices: Copyright (c) 2012 Leonhard Gruenschloss (leonhard@gruenschloss.org)
- randomkit (NumPy): Copyright 2005 Robert Kern (robert.kern@gmail.com)
- ray-tracing-gems: Copyright 2019 NVIDIA
- Inverse spherical Fibonacci mapping: Inigo Quilez
- pytorch-ssim: Po-Hsun Su

```
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### pbrt-v3 (BSD-2-Clause)

```
Copyright (c) 1998-2015, Matt Pharr, Greg Humphreys, and Wenzel Jakob.
All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

Redistributions of source code must retain the above copyright notice, this list of conditions and the following
disclaimer.

Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### OpenEXR `half.cpp` (BSD-3-Clause)

```
Copyright (c) 2002, Industrial Light & Magic, a division of Lucas
Digital Ltd. LLC

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:
*       Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
*       Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
*       Neither the name of Industrial Light & Magic nor the names of
its contributors may be used to endorse or promote products derived
from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Sobol direction numbers (BSD-3-Clause)

```
Licence pertaining to sobol.cc and the accompanying sets of direction numbers
Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the copyright holders nor the names of the
      University of New South Wales and the University of Waikato
      and its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
