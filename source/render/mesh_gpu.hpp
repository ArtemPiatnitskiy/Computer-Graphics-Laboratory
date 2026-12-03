#pragma once

#include <cstdint>
#include <vk_mem_alloc.h>

namespace application {

struct Mesh;
class ResourceUploader;

class MeshGpu {
public:
    MeshGpu(VmaAllocator allocator, ResourceUploader& uploader, const Mesh& mesh);
    ~MeshGpu();

    MeshGpu(const MeshGpu&) = delete;
    MeshGpu& operator=(const MeshGpu&) = delete;

    VkBuffer vertexBuffer() const;
    VkBuffer indexBuffer() const;
    std::uint32_t indexCount() const;

private:
    VmaAllocator allocator_;

    VkBuffer vertex_buffer_ = VK_NULL_HANDLE;
    VmaAllocation vertex_allocation_ = nullptr;

    VkBuffer index_buffer_ = VK_NULL_HANDLE;
    VmaAllocation index_allocation_ = nullptr;

    std::uint32_t index_count_ = 0;
};

} // namespace application
