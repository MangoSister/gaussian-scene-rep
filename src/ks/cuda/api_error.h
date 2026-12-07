#pragma once

#include "../assertion.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <optional>
#include <source_location>

inline void cuda_check(cudaError_t error, const std::source_location location = std::source_location::current())
{
    if (error != cudaSuccess) {
        ASSERT(false, "[File: %s (%u:%u), in `%s`] CUDA Runtime API error: %s\n", location.file_name(), location.line(),
               location.column(), location.function_name(), cudaGetErrorString(error));
        std::abort();
    }
}

inline void cu_check(CUresult result, const std::source_location location = std::source_location::current())
{
    if (result != CUDA_SUCCESS) {
        const char *str;
        CUresult get_error_str_result = cuGetErrorString(result, &str);
        ASSERT(CUDA_SUCCESS == get_error_str_result);
        ASSERT(false, "[File: %s (%u:%u), in `%s`] CUDA Driver API error: %s\n", location.file_name(), location.line(),
               location.column(), location.function_name(), str);
        std::abort();
    }
}

struct CudaDeviceSelector
{
    std::optional<int> index;
    std::optional<cudaUUID_t> uuid;
};

inline void init_cuda(CudaDeviceSelector selector = CudaDeviceSelector{0, {}})
{
    ASSERT((selector.index && !selector.uuid) || (!selector.index && selector.uuid),
           "Either specify a device index or a device UUID (not both)!");
    // Is this necessary??
    cudaFree(nullptr);

    int driver_version;
    cuda_check(cudaDriverGetVersion(&driver_version));
    int runtime_version;
    cuda_check(cudaRuntimeGetVersion(&runtime_version));

    int driver_major = driver_version / 1000;
    int driver_minor = (driver_version - driver_major * 1000) / 10;

    int runtime_major = runtime_version / 1000;
    int runtime_minor = (runtime_version - runtime_major * 1000) / 10;

    printf("GPU CUDA driver %d.%d\n", driver_major, driver_minor);
    printf("CUDA runtime %d.%d\n", runtime_major, runtime_minor);

    int n_devices;
    cuda_check(cudaGetDeviceCount(&n_devices));

    int device = -1;
    for (int i = 0; i < n_devices; ++i) {
        cudaDeviceProp device_prop;
        cuda_check(cudaGetDeviceProperties(&device_prop, i));
        ASSERT(device_prop.canMapHostMemory);
        printf("CUDA device %d (%s) with %f MiB, %d SMs running at %f MHz "
               "with shader model %d.%d\n",
               i, device_prop.name, device_prop.totalGlobalMem / (1024. * 1024.), device_prop.multiProcessorCount,
               device_prop.clockRate / 1000., device_prop.major, device_prop.minor);
        if ((device_prop.computeMode != cudaComputeModeProhibited)) {
            if (selector.uuid) {
                int ret = memcmp((void *)&device_prop.uuid, &(*selector.uuid), sizeof(cudaUUID_t));
                if (ret == 0) {
                    device = i;
                }
            } else if (i == selector.index) {
                device = i;
            }
        }
    }
    if (device < 0) {
        printf("Failed to find specified device.\n");
        std::exit(EXIT_FAILURE);
    }

    printf("Selected GPU device (%d).\n", device);

    cuda_check(cudaSetDevice(device));

    int has_unified_addressing;
    cuda_check(cudaDeviceGetAttribute(&has_unified_addressing, cudaDevAttrUnifiedAddressing, device));
    if (!has_unified_addressing) {
        printf("The selected GPU device (%d) does not support unified addressing.\n", device);
        std::exit(EXIT_FAILURE);
    }

    cuda_check(cudaDeviceSetLimit(cudaLimitStackSize, 8192));
    size_t stack_size;
    cuda_check(cudaDeviceGetLimit(&stack_size, cudaLimitStackSize));
    printf("Reset stack size to %zu\n", stack_size);

    cuda_check(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 32 * 1024 * 1024));

    cuda_check(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));
}
