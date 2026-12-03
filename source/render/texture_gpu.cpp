#include "texture_gpu.hpp"
#include "buffer_allocation.hpp"
#include "resource_uploader.hpp"
#include <stdexcept>
#include <vulkan/vulkan_core.h>

namespace application {
    TextureGpu::TextureGpu(
        VkDevice device,
        VmaAllocator allocator,
        ResourceUploader& uploader,
        const void* pixels,
        std::uint32_t width,
        std::uint32_t height,
        VkFormat format
	) : device_(device), allocator_(allocator) {
		const VkDeviceSize bytes =
			static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;

		VkBuffer staging_buffer = VK_NULL_HANDLE;
		VmaAllocation staging_allocation = nullptr;

		try {
			createBuffer(
				allocator_,
				bytes,
				VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
				staging_buffer,
				staging_allocation
			);

			if (vmaCopyMemoryToAllocation(
				allocator_,
				pixels,
				staging_allocation,
				0,
				bytes
			) != VK_SUCCESS) {
				throw std::runtime_error("Failed to copy texture data to staging buffer");
			}

			createImage(width, height, format);
			uploader.copyBufferToImage(staging_buffer, image_, width, height);
			createImageView(format);
			sampler_ = createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT);
		} catch (...) {
			if (staging_buffer != VK_NULL_HANDLE) {
				vmaDestroyBuffer(allocator_, staging_buffer, staging_allocation);
			}
			destroy();
			throw;
		}

		vmaDestroyBuffer(
			allocator_,
			staging_buffer,
			staging_allocation
		);

	}

    TextureGpu::~TextureGpu() {
        destroy();
    }

    VkImageView TextureGpu::imageView() const {
        return image_view_;
    }

    VkSampler TextureGpu::sampler() const {
        return sampler_;
    }

    void TextureGpu::destroy() noexcept {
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


    void TextureGpu::createImage(
		uint32_t width,
		uint32_t height,
		VkFormat format
	) {
		const VkImageCreateInfo image_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = format,
			.extent = { width, height, 1 },
			.mipLevels = 1,
			.arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = VK_IMAGE_TILING_OPTIMAL,
			.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED
		};

		VmaAllocationCreateInfo allocation_info = {
			.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
			.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
		};

		const VkResult result = vmaCreateImage(
			allocator_,
			&image_info,
			&allocation_info,
			&image_,
			&allocation_,
			nullptr
		);

		if (result != VK_SUCCESS) {
			throw std::runtime_error("Failed to create image");
		}
	}

	void TextureGpu::createImageView(VkFormat format) {
		VkImageViewCreateInfo view_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = image_,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.format = format,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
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
			throw std::runtime_error("Failed to create texture image view");
		};
	}

    VkSampler TextureGpu::createSampler(
		VkFilter filter,
		VkSamplerAddressMode address_mode
	) const {
		VkSamplerCreateInfo sampler_info = {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = filter,
			.minFilter = filter,
			.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
			.addressModeU = address_mode,
			.addressModeV = address_mode,
			.addressModeW = address_mode,
			.anisotropyEnable = VK_FALSE,
			.maxAnisotropy = 1.0f,
			.compareEnable = VK_FALSE,
			.compareOp = VK_COMPARE_OP_ALWAYS,
			.minLod = 0.0f,
			.maxLod = 0.0f,
			.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
			.unnormalizedCoordinates = VK_FALSE,
		};

		VkSampler new_sampler = VK_NULL_HANDLE;
		if (vkCreateSampler(
			device_,
			&sampler_info,
            nullptr,
            &new_sampler
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create texture sampler");
		}

        return new_sampler;
	}

	void TextureGpu::recreateSampler(
		VkFilter filter,
		VkSamplerAddressMode address_mode
	) {
		if (image_ == VK_NULL_HANDLE) return;

		const VkSampler old_sampler = sampler_;
		const VkSampler new_sampler = createSampler(filter, address_mode);

		vkDestroySampler(
            device_,
			old_sampler,
			nullptr
		);
		sampler_ = new_sampler;
	}
} // namespace application
