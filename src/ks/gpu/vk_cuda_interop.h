#pragma once

#include "../cuda/memory_low_level.h"
#include "ksvk.h"
#include <memory>
#include <vulkan/vulkan.h>

namespace ks
{

struct CudaBackedVkBuffer
{
    CudaBackedVkBuffer() = default;
    CudaBackedVkBuffer(const ksc::CudaShareableLowLevelMemory &cuda, VkBufferUsageFlags usage, VkDevice vk_device,
                       VkPhysicalDevice vk_physical_device);
    ~CudaBackedVkBuffer();

    VkDevice vk_device = VK_NULL_HANDLE;
    VkPhysicalDevice vk_physical_device = VK_NULL_HANDLE;
    VkBuffer mmap_buffer = VK_NULL_HANDLE;
    VkDeviceMemory mmap_buffer_mem = VK_NULL_HANDLE;
    const ksc::CudaShareableLowLevelMemory *cuda = nullptr;
};

// https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html
// And https://github.com/NVIDIA/cuda-samples/tree/master/Samples/5_Domain_Specific/simpleVulkan

struct ExportedSemaphore
{
    VkSemaphore semaphore;

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    HANDLE handle = 0;
#elif defined(__linux__)
    int fd = 0;
#endif
};

void import_memory_vk_to_cuda(void **cudaPtr, cudaExternalMemory_t &cudaMem,
                              const vk::ExportedMemoryHandle &vk_export_handle);

cudaMipmappedArray_t map_mipmapped_array_onto_external_memory(cudaExternalMemory_t extMem, unsigned long long offset,
                                                              cudaChannelFormatDesc *formatDesc, cudaExtent *extent,
                                                              unsigned int flags, unsigned int numLevels);

cudaChannelFormatDesc convert_format_vk_to_cuda(VkFormat format);

cudaExtent convert_extent_vk_to_cuda(VkExtent3D vkExt, uint32_t arrayLayers, VkImageViewType vkImageViewType);

unsigned int get_mipmapped_array_flags_vk_to_cuda(VkImageViewType vkImageViewType, VkImageUsageFlags vkImageUsageFlags,
                                                  bool allowSurfaceLoadStore);

ExportedSemaphore create_external_semaphore(VkDevice vk_device, VkExternalSemaphoreHandleTypeFlagBits handleType);

void import_semaphore_vk_to_cuda(cudaExternalSemaphore_t &cudaSem, const ExportedSemaphore &semaphore,
                                 VkDevice vk_device, VkExternalSemaphoreHandleTypeFlagBits handleType);

} // namespace ks
