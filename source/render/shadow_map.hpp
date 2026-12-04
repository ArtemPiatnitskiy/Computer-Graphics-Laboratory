#pragma once

#include <cstdint>
#include <vulkan/vulkan_core.h>
#include <vk_mem_alloc.h>

namespace application {
class ShadowMap {
public:
    ShadowMap(VkDevice device,
              VkPhysicalDevice physical_device,
              VmaAllocator allocator,
              uint32_t size = 2048);

    ~ShadowMap();

    ShadowMap(const ShadowMap&) = delete;
    ShadowMap& operator=(const ShadowMap&) = delete;

    VkImage image() const;
    VkImageView imageView() const;
    VkSampler sampler() const;
    VkFormat format() const;
    uint32_t size() const;

private:
    VkFormat selectDepthFormat(VkPhysicalDevice physical_device);
    void createImage();
    void createImageView();
    void createSampler();
    void destroy() noexcept;

    VkDevice device_;
    VmaAllocator allocator_;
    uint32_t size_;

    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkImage image_ = VK_NULL_HANDLE;
    VmaAllocation allocation_ = nullptr;
    VkImageView image_view_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
};
        
} // namespace application