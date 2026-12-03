#pragma once

#include <cstdint>
#include <vk_mem_alloc.h>

namespace application {

class ResourceUploader;

class TextureGpu {
public:
    TextureGpu(
        VkDevice device,
        VmaAllocator allocator,
        ResourceUploader& uploader,
        const void* pixels,
        std::uint32_t width,
        std::uint32_t height,
        VkFormat format
    );

    ~TextureGpu();

    TextureGpu(const TextureGpu&) = delete;
    TextureGpu& operator=(const TextureGpu&) = delete;

    VkImageView imageView() const;
    VkSampler sampler() const;

    void recreateSampler(VkFilter filter, VkSamplerAddressMode address_mode);

private:
    void createImage(std::uint32_t width, std::uint32_t height, VkFormat format);
    void createImageView(VkFormat format);
    VkSampler createSampler(VkFilter filter, VkSamplerAddressMode address_mode) const;
    void destroy() noexcept;

    VkDevice device_;
    VmaAllocator allocator_;

    VkImage image_ = VK_NULL_HANDLE;
    VmaAllocation allocation_ = nullptr;
    VkImageView image_view_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
};

} // namespace application
