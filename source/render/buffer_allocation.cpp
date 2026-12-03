#include "buffer_allocation.hpp"
#include <stdexcept>
#include <string>


namespace application {
void createBuffer(
    VmaAllocator allocator,
    VkDeviceSize bytes,
    VkBufferUsageFlags usage,
    VkBuffer& buffer,
    VmaAllocation& allocation,
    bool host_access
) {
    if (bytes == 0) {
        throw std::invalid_argument("Buffer size must be greater than zero");
    }

    const VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    VmaAllocationCreateInfo allocation_info{};

    if (host_access) {
        allocation_info.flags =
            VMA_ALLOCATION_CREATE_MAPPED_BIT |
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
    } else {
        allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }

    const VkResult result = vmaCreateBuffer(
        allocator,
        &buffer_info,
        &allocation_info,
        &buffer,
        &allocation,
        nullptr
    );
    if (result != VK_SUCCESS) {
        throw std::runtime_error(
            "Failed to create buffer (bytes=" + std::to_string(bytes) +
            ", usage=" + std::to_string(usage) +
            ", VkResult=" + std::to_string(result) + ")"
        );
    }
}
} // namespace application
