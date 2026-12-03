#include "mesh_gpu.hpp"

#include "../scene/mesh_data.hpp"
#include "resource_uploader.hpp"
#include <stdexcept>

namespace application {

MeshGpu::MeshGpu(VmaAllocator allocator, ResourceUploader& uploader, const Mesh& mesh)
    : allocator_(allocator) {
    const VkDeviceSize vertex_bytes = mesh.vertices.size() * sizeof(Vertex);
    const VkDeviceSize index_bytes = mesh.indices.size() * sizeof(std::uint32_t);

    if (vertex_bytes == 0 || index_bytes == 0) {
        throw std::invalid_argument("Mesh must have non-zero vertex and index data");
    }

    uploader.uploadMeshBuffer(
        allocator_,
        mesh.vertices.data(), vertex_bytes,
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        vertex_buffer_, vertex_allocation_
    );

    try {
        uploader.uploadMeshBuffer(
            allocator_,
            mesh.indices.data(), index_bytes,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            index_buffer_, index_allocation_
        );
    } catch (...) {
        vmaDestroyBuffer(allocator_, vertex_buffer_, vertex_allocation_);
        throw;
    }

    index_count_ = static_cast<std::uint32_t>(mesh.indices.size());
}

MeshGpu::~MeshGpu() {
    vmaDestroyBuffer(allocator_, vertex_buffer_, vertex_allocation_);
    vmaDestroyBuffer(allocator_, index_buffer_, index_allocation_);
}

VkBuffer MeshGpu::vertexBuffer() const {
    return vertex_buffer_;
}

VkBuffer MeshGpu::indexBuffer() const {
    return index_buffer_;
}

std::uint32_t MeshGpu::indexCount() const {
    return index_count_;
}

} // namespace application
