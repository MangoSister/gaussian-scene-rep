#include "gpu_runtime.h"

#include "ks/cuda/api_error.h"
#include "ks/gpu/ksvk.h"

#include <cstring>
#include <mutex>

namespace gsr
{

namespace
{
std::mutex cuda_init_mutex;
bool cuda_initialized = false;
int cuda_device_index = 0;
} // namespace

void set_cuda_device_index(int index) { cuda_device_index = index; }

void init_cuda_on_vulkan_device(const ks::GPUContext &gpu)
{
    std::scoped_lock lock(cuda_init_mutex);
    if (cuda_initialized) {
        return;
    }
    static_assert(sizeof(cudaUUID_t) == VK_UUID_SIZE);
    cudaUUID_t uuid;
    std::memcpy(&uuid, gpu.vk.physical_device_id_properties.deviceUUID, VK_UUID_SIZE);
    init_cuda(CudaDeviceSelector{std::nullopt, uuid});
    cuda_initialized = true;
}

void require_cuda()
{
    std::scoped_lock lock(cuda_init_mutex);
    if (cuda_initialized) {
        return;
    }
    init_cuda(CudaDeviceSelector{cuda_device_index, std::nullopt});
    cuda_initialized = true;
}

} // namespace gsr
