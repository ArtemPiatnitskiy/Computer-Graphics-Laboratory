#include "shadow_map.hpp"
#include <vulkan/vulkan_core.h>

#include <stdexcept>
#include <vector>


namespace application {
    ShadowMap::ShadowMap(VkDevice device,
                       VkPhysicalDevice physical_device,
                       VmaAllocator allocator,
                       uint32_t size)
        : device_(device), allocator_(allocator), size_(size) {
        if (size_ == 0) {
            throw std::invalid_argument("Shadow map size must be positive");
        }
        try {
            format_ = selectDepthFormat(physical_device);
            createImage();
            createImageView();
            createSampler();
        } catch (...) {
            destroy();
            throw;
        }
    }

    ShadowMap::~ShadowMap() {
        destroy();
    }

    VkImage ShadowMap::image() const {
        return image_;
    }

    VkImageView ShadowMap::imageView() const {
        return image_view_;
    }

    VkSampler ShadowMap::sampler() const {
        return sampler_;
    }

    VkFormat ShadowMap::format() const {
        return format_;
    }

    uint32_t ShadowMap::size() const {
        return size_;
    }

    void ShadowMap::destroy() noexcept {
        vkDestroySampler(device_, sampler_, nullptr);
        vkDestroyImageView(device_, image_view_, nullptr);
        if (image_ != VK_NULL_HANDLE) {
            vmaDestroyImage(allocator_, image_, allocation_);
        }
        sampler_ = VK_NULL_HANDLE;
        image_view_ = VK_NULL_HANDLE;
        image_ = VK_NULL_HANDLE;
        allocation_ = nullptr;
    }


    VkFormat ShadowMap::selectDepthFormat(VkPhysicalDevice physical_device) {
        const std::vector<VkFormat> depth_formats = {
            VK_FORMAT_D32_SFLOAT,
            VK_FORMAT_D32_SFLOAT_S8_UINT,
            VK_FORMAT_D24_UNORM_S8_UINT
        };

        const VkFormatFeatureFlags required =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

        for (VkFormat format : depth_formats) {
            VkFormatProperties props{};
            vkGetPhysicalDeviceFormatProperties(physical_device, format, &props);
            if ((props.optimalTilingFeatures & required) == required) {
                return format;
            }
        }

        throw std::runtime_error("Failed to find a suitable depth format");
    }

    void ShadowMap::createImage() {
        VkImageCreateInfo image_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format_,
            .extent = { size_, size_, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
        };

        VmaAllocationCreateInfo allocation_info = {
            .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        };

        if (vmaCreateImage(
                allocator_,
                &image_info,
                &allocation_info,
                &image_,
                &allocation_,
                nullptr
            ) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create shadow map image");
        }
    }

    void ShadowMap::createImageView() {
        VkImageViewCreateInfo view_info = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = image_,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = format_,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        };

        if (vkCreateImageView(
                device_,
                &view_info,
                nullptr,
                &image_view_
            ) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create shadow map image view");
        }
    }


    void ShadowMap::createSampler() {
        VkSamplerCreateInfo sampler_info = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_LINEAR,
            .minFilter = VK_FILTER_LINEAR,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .anisotropyEnable = VK_FALSE,
            .maxAnisotropy = 1.0f,
            .compareEnable = VK_TRUE,
            .compareOp = VK_COMPARE_OP_LESS,
            .minLod = 0.0f,
            .maxLod = 0.0f,
            .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
            .unnormalizedCoordinates = VK_FALSE
        };

        if (vkCreateSampler(
                device_,
                &sampler_info,
                nullptr,
                &sampler_
            ) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create shadow map sampler");
        }
    }
} // namespace application
