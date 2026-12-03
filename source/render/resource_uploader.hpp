#pragma once

#include <cstdint>
#include <vulkan/vulkan_core.h>
#include <vk_mem_alloc.h>

namespace application {

class ResourceUploader {
public:
    ResourceUploader(VkDevice device, VkQueue queue, std::uint32_t queue_family_index);
    ~ResourceUploader();

    ResourceUploader(const ResourceUploader&) = delete;
    ResourceUploader& operator=(const ResourceUploader&) = delete;

    void copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize bytes);
    void copyBufferToImage(
        VkBuffer source,
        VkImage destination,
        std::uint32_t width,
        std::uint32_t height
    );

    void uploadMeshBuffer(
        VmaAllocator allocator,
        const void* data,
        VkDeviceSize bytes,
        VkBufferUsageFlags usage,
        VkBuffer& buffer,
        VmaAllocation& allocation
    );

private:
    VkDevice device_;
    VkQueue queue_;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
};

} // namespace application
