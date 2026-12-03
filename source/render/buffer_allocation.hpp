#pragma once

#include <vk_mem_alloc.h>

namespace application {

void createBuffer(
        VmaAllocator allocator,
		VkDeviceSize bytes,
		VkBufferUsageFlags usage,
		VkBuffer& buffer,
		VmaAllocation& allocation,
		bool host_access = true
	);

} // namespace application
