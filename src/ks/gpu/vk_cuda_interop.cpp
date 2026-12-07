#include "vk_cuda_interop.h"

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
// Don't reorder these headers...
// clang-format off
#include <windows.h>
#include <volk.h>
#include <vulkan/vulkan_win32.h>
// clang-format on
#elif defined(__linux__)

#endif

namespace ks
{

CudaBackedVkBuffer::CudaBackedVkBuffer(const ksc::CudaShareableLowLevelMemory &cuda, VkBufferUsageFlags usage,
                                       VkDevice vk_device, VkPhysicalDevice vk_physical_device)
    : cuda(&cuda), vk_device(vk_device), vk_physical_device(vk_physical_device)
{
    VkBufferUsageFlags cuda_mmap_buffer_usage = usage;

    VkMemoryPropertyFlags cuda_mmap_buffer_mem_properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    VkExternalMemoryBufferCreateInfo cuda_buffer_ext_info{.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
                                                          .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT
#elif defined(__linux__)
                                                          .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
#endif
    };

    VkBufferCreateInfo cuda_buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &cuda_buffer_ext_info,
        .size = cuda.allocated_size,
        .usage = cuda_mmap_buffer_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    vk::vk_check(vkCreateBuffer(vk_device, &cuda_buffer_info, nullptr, &mmap_buffer));

    VkMemoryRequirements memRequirements;
    vkGetBufferMemoryRequirements(vk_device, mmap_buffer, &memRequirements);

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    VkImportMemoryWin32HandleInfoKHR handleInfo = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
        .pNext = nullptr,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        .handle = cuda.shareable_handle,
        .name = nullptr,
    };
#elif defined(__linux__)
    VkImportMemoryFdInfoKHR handleInfo = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = nullptr,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        .fd = (int)(uintptr_t)interop.cuda.shareable_handle,
    };
#endif

    uint32_t memory_type_index = (uint32_t)(~0);
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(vk_physical_device, &memProperties);
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if (memRequirements.memoryTypeBits & (1 << i) &&
            (memProperties.memoryTypes[i].propertyFlags & cuda_mmap_buffer_mem_properties) ==
                cuda_mmap_buffer_mem_properties) {
            memory_type_index = i;
            break;
        }
    }
    if (memory_type_index == (uint32_t)(~0)) {
        fprintf(stderr, "Cannot find suitable memory type.\n");
        std::abort();
    }

    VkMemoryAllocateInfo memAllocation = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = (void *)&handleInfo,
        .allocationSize = memRequirements.size,
        .memoryTypeIndex = memory_type_index,
    };

    vk::vk_check(vkAllocateMemory(vk_device, &memAllocation, nullptr, &mmap_buffer_mem));
    vk::vk_check(vkBindBufferMemory(vk_device, mmap_buffer, mmap_buffer_mem, 0));
}

CudaBackedVkBuffer::~CudaBackedVkBuffer()
{
    vkDestroyBuffer(vk_device, mmap_buffer, nullptr);
    vkFreeMemory(vk_device, mmap_buffer_mem, nullptr);
    // ksc::cuda_free_device_low_level(*cuda);
}

void import_memory_vk_to_cuda(void **cudaPtr, cudaExternalMemory_t &cudaMem,
                              const vk::ExportedMemoryHandle &vk_export_handle)
{
    cudaExternalMemoryHandleDesc externalMemoryHandleDesc = {};

    // Assume only win32 or fd.
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    externalMemoryHandleDesc.handle.win32.handle = vk_export_handle.handle;
#elif defined(__linux__)
    externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeOpaqueFd;
    externalMemoryHandleDesc.handle.fd = vk_export_handle.handle.fd;
#endif

    externalMemoryHandleDesc.size = vk_export_handle.alloc_info.size;

    cuda_check(cudaImportExternalMemory(&cudaMem, &externalMemoryHandleDesc));

    cudaExternalMemoryBufferDesc externalMemBufferDesc = {};
    externalMemBufferDesc.offset = 0;
    externalMemBufferDesc.size = vk_export_handle.alloc_info.size;
    externalMemBufferDesc.flags = 0;

    cuda_check(cudaExternalMemoryGetMappedBuffer(cudaPtr, cudaMem, &externalMemBufferDesc));
}

cudaMipmappedArray_t map_mipmapped_array_onto_external_memory(cudaExternalMemory_t extMem, unsigned long long offset,
                                                              cudaChannelFormatDesc *formatDesc, cudaExtent *extent,
                                                              unsigned int flags, unsigned int numLevels)
{
    cudaMipmappedArray_t mipmap = NULL;
    cudaExternalMemoryMipmappedArrayDesc desc = {};

    memset(&desc, 0, sizeof(desc));

    desc.offset = offset;
    desc.formatDesc = *formatDesc;
    desc.extent = *extent;
    desc.flags = flags;
    desc.numLevels = numLevels;

    // Note: 'mipmap' must eventually be freed using cudaFreeMipmappedArray()
    cuda_check(cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc));

    return mipmap;
}
// end mapMipmappedArrayOntoExternalMemory

// begin getCudaChannelFormatDescForVulkanFormat
cudaChannelFormatDesc convert_format_vk_to_cuda(VkFormat format)
{
    cudaChannelFormatDesc d;

    memset(&d, 0, sizeof(d));

    switch (format) {
    case VK_FORMAT_R8_UINT:
        d.x = 8;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R8_SINT:
        d.x = 8;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R8G8_UINT:
        d.x = 8;
        d.y = 8;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R8G8_SINT:
        d.x = 8;
        d.y = 8;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R8G8B8A8_UINT:
        d.x = 8;
        d.y = 8;
        d.z = 8;
        d.w = 8;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R8G8B8A8_SINT:
        d.x = 8;
        d.y = 8;
        d.z = 8;
        d.w = 8;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R16_UINT:
        d.x = 16;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R16_SINT:
        d.x = 16;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R16G16_UINT:
        d.x = 16;
        d.y = 16;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R16G16_SINT:
        d.x = 16;
        d.y = 16;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R16G16B16A16_UINT:
        d.x = 16;
        d.y = 16;
        d.z = 16;
        d.w = 16;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R16G16B16A16_SINT:
        d.x = 16;
        d.y = 16;
        d.z = 16;
        d.w = 16;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R32_UINT:
        d.x = 32;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R32_SINT:
        d.x = 32;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R32_SFLOAT:
        d.x = 32;
        d.y = 0;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindFloat;
        break;
    case VK_FORMAT_R32G32_UINT:
        d.x = 32;
        d.y = 32;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R32G32_SINT:
        d.x = 32;
        d.y = 32;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R32G32_SFLOAT:
        d.x = 32;
        d.y = 32;
        d.z = 0;
        d.w = 0;
        d.f = cudaChannelFormatKindFloat;
        break;
    case VK_FORMAT_R32G32B32A32_UINT:
        d.x = 32;
        d.y = 32;
        d.z = 32;
        d.w = 32;
        d.f = cudaChannelFormatKindUnsigned;
        break;
    case VK_FORMAT_R32G32B32A32_SINT:
        d.x = 32;
        d.y = 32;
        d.z = 32;
        d.w = 32;
        d.f = cudaChannelFormatKindSigned;
        break;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        d.x = 32;
        d.y = 32;
        d.z = 32;
        d.w = 32;
        d.f = cudaChannelFormatKindFloat;
        break;
    default:
        assert(0);
    }
    return d;
}
// end getCudaChannelFormatDescForVulkanFormat

// begin getCudaExtentForVulkanExtent
cudaExtent convert_extent_vk_to_cuda(VkExtent3D vkExt, uint32_t arrayLayers, VkImageViewType vkImageViewType)
{
    cudaExtent e = {0, 0, 0};

    switch (vkImageViewType) {
    case VK_IMAGE_VIEW_TYPE_1D:
        e.width = vkExt.width;
        e.height = 0;
        e.depth = 0;
        break;
    case VK_IMAGE_VIEW_TYPE_2D:
        e.width = vkExt.width;
        e.height = vkExt.height;
        e.depth = 0;
        break;
    case VK_IMAGE_VIEW_TYPE_3D:
        e.width = vkExt.width;
        e.height = vkExt.height;
        e.depth = vkExt.depth;
        break;
    case VK_IMAGE_VIEW_TYPE_CUBE:
        e.width = vkExt.width;
        e.height = vkExt.height;
        e.depth = arrayLayers;
        break;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
        e.width = vkExt.width;
        e.height = 0;
        e.depth = arrayLayers;
        break;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        e.width = vkExt.width;
        e.height = vkExt.height;
        e.depth = arrayLayers;
        break;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        e.width = vkExt.width;
        e.height = vkExt.height;
        e.depth = arrayLayers;
        break;
    default:
        assert(0);
    }

    return e;
}
// end getCudaExtentForVulkanExtent

// begin getCudaMipmappedArrayFlagsForVulkanImage
unsigned int get_mipmapped_array_flags_vk_to_cuda(VkImageViewType vkImageViewType, VkImageUsageFlags vkImageUsageFlags,
                                                  bool allowSurfaceLoadStore)
{
    unsigned int flags = 0;

    switch (vkImageViewType) {
    case VK_IMAGE_VIEW_TYPE_CUBE:
        flags |= cudaArrayCubemap;
        break;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        flags |= cudaArrayCubemap | cudaArrayLayered;
        break;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
        flags |= cudaArrayLayered;
        break;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        flags |= cudaArrayLayered;
        break;
    default:
        break;
    }
    if (vkImageUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
        flags |= cudaArrayColorAttachment;
    }

    if (allowSurfaceLoadStore) {
        flags |= cudaArraySurfaceLoadStore;
    }

    return flags;
}

#define USE_VK_TIMELINE_SEMAPHORE

ExportedSemaphore create_external_semaphore(VkDevice vk_device, VkExternalSemaphoreHandleTypeFlagBits handleType)
{
    VkSemaphoreCreateInfo semaphoreInfo = {};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkExportSemaphoreCreateInfoKHR exportSemaphoreCreateInfo = {};
    exportSemaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO_KHR;

#ifdef USE_VK_TIMELINE_SEMAPHORE
    VkSemaphoreTypeCreateInfo timelineCreateInfo;
    timelineCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    timelineCreateInfo.pNext = NULL;
    timelineCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timelineCreateInfo.initialValue = 0;
    exportSemaphoreCreateInfo.pNext = &timelineCreateInfo;
#else
    exportSemaphoreCreateInfo.pNext = NULL;
#endif /* USE_VK_TIMELINE_SEMAPHORE */
    exportSemaphoreCreateInfo.handleTypes = handleType;
    semaphoreInfo.pNext = &exportSemaphoreCreateInfo;

    VkSemaphore semaphore;
    vk::vk_check(vkCreateSemaphore(vk_device, &semaphoreInfo, nullptr, &semaphore));

    ExportedSemaphore ret;
    ret.semaphore = semaphore;

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    HANDLE handle;

    VkSemaphoreGetWin32HandleInfoKHR semaphoreGetWin32HandleInfoKHR = {};
    semaphoreGetWin32HandleInfoKHR.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
    semaphoreGetWin32HandleInfoKHR.pNext = NULL;
    semaphoreGetWin32HandleInfoKHR.semaphore = semaphore;
    semaphoreGetWin32HandleInfoKHR.handleType = handleType;

    PFN_vkGetSemaphoreWin32HandleKHR fpGetSemaphoreWin32HandleKHR;
    fpGetSemaphoreWin32HandleKHR =
        (PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(vk_device, "vkGetSemaphoreWin32HandleKHR");
    if (!fpGetSemaphoreWin32HandleKHR) {
        throw std::runtime_error("Failed to retrieve vkGetMemoryWin32HandleKHR!");
    }
    if (fpGetSemaphoreWin32HandleKHR(vk_device, &semaphoreGetWin32HandleInfoKHR, &handle) != VK_SUCCESS) {
        throw std::runtime_error("Failed to retrieve handle for buffer!");
    }
    ret.handle = handle;
#else
    int fd;

    VkSemaphoreGetFdInfoKHR semaphoreGetFdInfoKHR = {};
    semaphoreGetFdInfoKHR.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    semaphoreGetFdInfoKHR.pNext = NULL;
    semaphoreGetFdInfoKHR.semaphore = semaphore;
    semaphoreGetFdInfoKHR.handleType = handleType;

    PFN_vkGetSemaphoreFdKHR fpGetSemaphoreFdKHR;
    fpGetSemaphoreFdKHR = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(vk_device, "vkGetSemaphoreFdKHR");
    if (!fpGetSemaphoreFdKHR) {
        throw std::runtime_error("Failed to retrieve vkGetMemoryWin32HandleKHR!");
    }
    if (fpGetSemaphoreFdKHR(vk_device, &semaphoreGetFdInfoKHR, &fd) != VK_SUCCESS) {
        throw std::runtime_error("Failed to retrieve handle for buffer!");
    }
    ret.fd = fd;
#endif /* _WIN64 */

    return ret;
}

void import_semaphore_vk_to_cuda(cudaExternalSemaphore_t &cudaSem, const ExportedSemaphore &semaphore,
                                 VkDevice vk_device, VkExternalSemaphoreHandleTypeFlagBits handleType)
{
    cudaExternalSemaphoreHandleDesc externalSemaphoreHandleDesc = {};

#ifdef USE_VK_TIMELINE_SEMAPHORE
    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
        externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
        externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    }
#else
    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
        externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeOpaqueWin32;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
        externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeOpaqueWin32Kmt;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
        externalSemaphoreHandleDesc.type = cudaExternalSemaphoreHandleTypeOpaqueFd;
    }
#endif /* USE_VK_TIMELINE_SEMAPHORE */
    else {
        throw std::runtime_error("Unknown handle type requested!");
    }

#ifdef _WIN64
    externalSemaphoreHandleDesc.handle.win32.handle = semaphore.handle;
#else
    externalSemaphoreHandleDesc.handle.fd = semaphore.fd;
#endif

    externalSemaphoreHandleDesc.flags = 0;

    cuda_check(cudaImportExternalSemaphore(&cudaSem, &externalSemaphoreHandleDesc));
}

} // namespace ks