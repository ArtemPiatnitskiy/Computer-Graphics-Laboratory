#include "renderer.hpp"

namespace application {

void Renderer::recordShadowPass(
    VkCommandBuffer command_buffer,
    const ShadowMap& map,
    VkDescriptorSet light_set,
    VkImageLayout& map_layout,
    bool draw_geometry
) {
    const VkPipelineStageFlags depth_stages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

    VkImageAspectFlags aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (map.format() == VK_FORMAT_D32_SFLOAT_S8_UINT ||
        map.format() == VK_FORMAT_D24_UNORM_S8_UINT) {
        // Без separateDepthStencilLayouts оба аспекта меняют layout вместе.
        aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    const VkImageSubresourceRange range = {
        .aspectMask = aspects,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };

    const bool first_use = map_layout == VK_IMAGE_LAYOUT_UNDEFINED;
    const VkImageMemoryBarrier to_depth = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = first_use ? 0u : (VK_ACCESS_SHADER_READ_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT),
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = map_layout,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = map.image(),
        .subresourceRange = range,
    };
    const VkPipelineStageFlags previous_stages =
        first_use ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                  : (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | depth_stages);
    vkCmdPipelineBarrier(command_buffer, previous_stages, depth_stages, 0,
                         0, nullptr, 0, nullptr, 1, &to_depth);

    const VkRenderingAttachmentInfo depth_attachment = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = map.imageView(),
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };
    const VkRenderingInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {.extent = {map.size(), map.size()}},
        .layerCount = 1,
        .colorAttachmentCount = 0,
        .pDepthAttachment = &depth_attachment,
    };
    vkCmdBeginRendering(command_buffer, &rendering);

    const VkViewport viewport = {
        .width = static_cast<float>(map.size()),
        .height = static_cast<float>(map.size()),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    const VkRect2D scissor = {.extent = {map.size(), map.size()}};
    vkCmdSetViewport(command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(command_buffer, 0, 1, &scissor);
    vkCmdSetDepthBias(command_buffer, scene_.shadows.depth_bias_constant, 0.0f,
                      scene_.shadows.depth_bias_slope);
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
    vkCmdBindDescriptorSets(
        command_buffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipeline_layout,
        0, 1, &light_set,
        0, nullptr
    );

    if (draw_geometry) {
        const VkDeviceSize offset = 0;
        for (uint32_t i = 0; i < OBJECTS_COUNT; ++i) {
            const auto& state = scene_.object_states[i];
            const MeshGpu& mesh =
                state.mesh_type == MeshType::Plane ? plane_mesh.value() : torus_mesh.value();
            const VkBuffer vertex_buffer = mesh.vertexBuffer();
            vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffer, &offset);
            vkCmdBindIndexBuffer(command_buffer, mesh.indexBuffer(), 0, VK_INDEX_TYPE_UINT32);
            const uint32_t dynamic_offset = static_cast<uint32_t>(i * model_uniform_stride);
            const VkDescriptorSet model_set = materials[state.material_index].descriptor_set;
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                    1, 1, &model_set, 1, &dynamic_offset);
            vkCmdDrawIndexed(command_buffer, mesh.indexCount(), 1, 0, 0, 0);
        }
    }



    vkCmdEndRendering(command_buffer);

    const VkImageMemoryBarrier to_read = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = map.image(),
        .subresourceRange = range,
    };
    vkCmdPipelineBarrier(command_buffer, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &to_read);
    map_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

} // namespace application
