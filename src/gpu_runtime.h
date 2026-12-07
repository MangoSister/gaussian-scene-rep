#pragma once

namespace ks
{
struct GPUContext;
}

// Process-wide CUDA initialization.
//
// main() initializes Vulkan/Slang only when some task in the config needs it (see main.cpp), and in that case also
// initializes CUDA right away on the same physical device (matched by UUID), so Vulkan-CUDA interop and the OptiX
// denoiser always run on one GPU. CPU-only configs never touch Vulkan; CUDA is initialized lazily the first time a
// task needs it (e.g. render_cpu with denoise = true) on the device selected by the -d command line option.
namespace gsr
{

// Device index used if CUDA ends up being initialized lazily (no Vulkan context).
void set_cuda_device_index(int index);

// Initialize CUDA on the same physical device as the given (initialized) Vulkan context.
void init_cuda_on_vulkan_device(const ks::GPUContext &gpu);

// Initialize CUDA on first call (no-op afterwards). Safe to call from any task that uses CUDA/OptiX.
void require_cuda();

} // namespace gsr
