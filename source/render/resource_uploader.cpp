#include "resource_uploader.hpp"

#include <stdexcept>
#include "buffer_allocation.hpp"

namespace application {

ResourceUploader::ResourceUploader(VkDevice device, VkQueue queue, std::uint32_t queue_family_index)
    : device_(device), queue_(queue) {
    const VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = queue_family_index
    };

    if (vkCreateCommandPool(
        device_,
        &pool_info,
        nullptr,
        &command_pool_
    ) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create upload command pool");
    }
}

ResourceUploader::~ResourceUploader() {
    vkDestroyCommandPool(device_, command_pool_, nullptr);
}

void ResourceUploader::copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize bytes) {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;

    const VkCommandBufferAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = command_pool_,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };

    if (vkAllocateCommandBuffers(device_, &allocate_info, &command_buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate upload command buffer");
    }

    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };

    if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin upload command buffer");
    }

    const VkBufferCopy region = {
        .srcOffset = 0,
        .dstOffset = 0,
        .size = bytes
    };

    vkCmdCopyBuffer(command_buffer, source, destination, 1, &region);

    const VkMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask =
            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
            VK_ACCESS_INDEX_READ_BIT
    };

    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
        0,
        1, &barrier,
        0, nullptr,
        0, nullptr
    );

    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to end upload command buffer");
    }

    const VkSubmitInfo submit_info = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command_buffer
    };

    if (vkQueueSubmit(
        queue_, 1, &submit_info, VK_NULL_HANDLE
    ) != VK_SUCCESS) {
        throw std::runtime_error("Failed to submit upload commands");
    }

    if (vkQueueWaitIdle(queue_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to wait for upload completion");
    }

    vkFreeCommandBuffers(
        device_, command_pool_, 1, &command_buffer
    );
}

void ResourceUploader::copyBufferToImage(
    VkBuffer source,
    VkImage destination,
    std::uint32_t width,
    std::uint32_t height
) {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;

    const VkCommandBufferAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = command_pool_,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };

    if (vkAllocateCommandBuffers(
        device_,
        &allocate_info,
        &command_buffer
    ) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate upload command buffer");
    }

    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };

    if (vkBeginCommandBuffer(
        command_buffer,
        &begin_info
    ) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin upload command buffer");
    }

    const VkImageMemoryBarrier image_barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = destination,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1
        }
    };

    VkBufferImageCopy region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1
        },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { width, height, 1 }
    };

    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &image_barrier
    );

    vkCmdCopyBufferToImage(
        command_buffer,
        source,
        destination,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1, &region
    );

    const VkImageMemoryBarrier transfer_to_sampled = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, // Ждём, когда закончится запись в память изображения
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        // В конце барьера должно быть готово чтение из шейдера
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, // в состояние, оптимальное для чтения/сэпмлирования
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        // из шейдера GPU
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = destination,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        }
    };

    vkCmdPipelineBarrier(
        command_buffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &transfer_to_sampled
    );

    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to end upload command buffer");
    }

    const VkSubmitInfo submit_info = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command_buffer
    };

    if (vkQueueSubmit(
        queue_, 1, &submit_info, VK_NULL_HANDLE
    ) != VK_SUCCESS) {
        throw std::runtime_error("Failed to submit upload commands");
    }

    if (vkQueueWaitIdle(queue_) != VK_SUCCESS) {
        throw std::runtime_error("Failed to wait for upload completion");
    }

    vkFreeCommandBuffers(
        device_, command_pool_, 1, &command_buffer
    );
}

void ResourceUploader::uploadMeshBuffer(
    VmaAllocator allocator,
    const void* data,
    VkDeviceSize bytes,
    VkBufferUsageFlags usage,
    VkBuffer& buffer,
    VmaAllocation& allocation
) {
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_allocation = nullptr;

    createBuffer(
        allocator,
        bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        staging_buffer,
        staging_allocation
    );

    try {
        if (vmaCopyMemoryToAllocation(
            allocator, data, staging_allocation, 0, bytes
        ) != VK_SUCCESS) {
            throw std::runtime_error("Failed to copy mesh data to staging buffer");
        }

        createBuffer(
            allocator,
            bytes,
            usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            buffer,
            allocation,
            false
        );
    } catch (...) {
        vmaDestroyBuffer(allocator, staging_buffer, staging_allocation);
        throw;
    }

    copyBuffer(staging_buffer, buffer, bytes);

    vmaDestroyBuffer(
        allocator,
        staging_buffer,
        staging_allocation
    );
}

} // namespace application
