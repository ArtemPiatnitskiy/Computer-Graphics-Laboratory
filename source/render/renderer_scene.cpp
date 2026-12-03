#include "renderer.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <cmath>

namespace application {

glm::mat4 Renderer::makeModelMatrix(const ObjectState& state) {
    const glm::mat4 transformation = glm::translate(glm::mat4(1.0f), state.position);

    const glm::mat4 rotation_x = glm::rotate(
        glm::mat4(1.0f), glm::radians(state.rotation_x_degrees), glm::vec3(1.0f, 0.0f, 0.0f));

    const glm::mat4 rotation_y = glm::rotate(
        glm::mat4(1.0f), glm::radians(state.rotation_y_degrees), glm::vec3(0.0f, 1.0f, 0.0f));

    const glm::mat4 scaling = glm::scale(glm::mat4(1.0f), state.scale);

    return transformation * rotation_x * rotation_y * scaling;
}

glm::mat4 Renderer::makeSpotConeModel(const SpotLight& light) {
    const glm::vec3 D = glm::normalize(glm::vec3(light.direction_inner_cos));

    const glm::vec3 reference_up =
        std::abs(D.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);

    const glm::vec3 R = glm::normalize(glm::cross(reference_up, D));

    const glm::vec3 U = glm::cross(D, R);

    glm::mat4 rotation(1.0f);
    rotation[0] = glm::vec4(R, 0.0f);
    rotation[1] = glm::vec4(U, 0.0f);
    rotation[2] = glm::vec4(D, 0.0f);

    const float height = 1.5f;

    const float outer_angle = glm::acos(glm::clamp(light.outer_cos.x, -1.0f, 1.0f));

    const float radius = height * glm::tan(outer_angle);

    return glm::translate(glm::mat4(1.0f), glm::vec3(light.position)) * rotation *
           glm::scale(glm::mat4(1.0f), glm::vec3(radius, radius, height));
}

void Renderer::updateMarkerUniforms() {
    for (size_t i = 0; i < scene_.point_lights.size(); ++i) {
        const auto& light = scene_.point_lights[i];

        const ModelUniforms data = {.model =
                                        glm::translate(glm::mat4(1.0f), glm::vec3(light.position)) *
                                        glm::scale(glm::mat4(1.0f), glm::vec3(0.08f)),
                                    .color = glm::vec4(glm::vec3(light.color_intensity), 1.0f),
                                    .specular_shininess = glm::vec4(0.0f)};

        const size_t uniform_index = OBJECTS_COUNT + i;

        updateUniformBuffer(&data, sizeof(data), model_resources,
                            uniform_index * model_uniform_stride);
    }

    for (size_t i = 0; i < scene_.spot_lights.size(); ++i) {
        const auto& light = scene_.spot_lights[i];

        const ModelUniforms data = {.model =
                                        glm::translate(glm::mat4(1.0f), glm::vec3(light.position)) *
                                        glm::scale(glm::mat4(1.0f), glm::vec3(0.08f)),
                                    .color = glm::vec4(glm::vec3(light.color_intensity), 1.0f),
                                    .specular_shininess = glm::vec4(0.0f)};

        const size_t uniform_index = OBJECTS_COUNT + scene_.point_lights.size() + i;

        updateUniformBuffer(&data, sizeof(data), model_resources,
                            uniform_index * model_uniform_stride);
    }

    for (size_t i = 0; i < scene_.spot_lights.size(); ++i) {
        const auto& light = scene_.spot_lights[i];

        const glm::vec3 direction = glm::vec3(light.direction_inner_cos);
        if (glm::dot(direction, direction) < 0.000001f)
            continue;

        const ModelUniforms data = {.model = makeSpotConeModel(light),
                                    .color = glm::vec4(1.0f),
                                    .specular_shininess = glm::vec4(0.0f)};

        const size_t uniform_index =
            OBJECTS_COUNT + scene_.point_lights.size() + scene_.spot_lights.size() + i;

        updateUniformBuffer(&data, sizeof(data), model_resources,
                            uniform_index * model_uniform_stride);
    }
}

void Renderer::drawLightMarker(VkCommandBuffer command_buffer, size_t uniform_index) {
    const uint32_t dynamic_offset = static_cast<uint32_t>(uniform_index * model_uniform_stride);

    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline_layout,
                            1, 1, &materials[0].descriptor_set, 1, &dynamic_offset);

    vkCmdDrawIndexed(command_buffer, sphere_mesh.value().indexCount(), 1, 0, 0, 0);
}

void Renderer::drawLightMarkers(VkCommandBuffer command_buffer) {
    if (!scene_.settings.show_light_markers)
        return;
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline);

    const VkDeviceSize offset = 0;
    const VkBuffer vertex_buffers[] = {sphere_mesh.value().vertexBuffer()};

    vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffers[0], &offset);

    const VkBuffer index_buffer = sphere_mesh.value().indexBuffer();

    vkCmdBindIndexBuffer(command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline_layout,
                            0, 1, &scene_resources.descriptor_set, 0, nullptr);

    for (size_t i = 0; i < scene_.point_lights.size(); ++i) {
        drawLightMarker(command_buffer, OBJECTS_COUNT + i);
    }

    for (size_t i = 0; i < scene_.spot_lights.size(); ++i) {
        drawLightMarker(command_buffer, OBJECTS_COUNT + scene_.point_lights.size() + i);
    }
}

void Renderer::drawSpotLightCones(VkCommandBuffer command_buffer) {
    if (!scene_.settings.show_light_markers)
        return;

    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, cone_pipeline);

    const VkDeviceSize offset = 0;
    const VkBuffer vertex_buffers[] = {cone_mesh.value().vertexBuffer()};

    vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffers[0], &offset);

    const VkBuffer index_buffer[] = {cone_mesh.value().indexBuffer()};

    vkCmdBindIndexBuffer(command_buffer, index_buffer[0], 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline_layout,
                            0, 1, &scene_resources.descriptor_set, 0, nullptr);

    for (size_t i = 0; i < scene_.spot_lights.size(); ++i) {
        const auto& light = scene_.spot_lights[i];
        const glm::vec3 direction = glm::vec3(light.direction_inner_cos);

        if (glm::dot(direction, direction) < 0.000001f)
            continue;
        const size_t uniform_index =
            OBJECTS_COUNT + scene_.point_lights.size() + scene_.spot_lights.size() + i;

        const uint32_t dynamic_offset = static_cast<uint32_t>(uniform_index * model_uniform_stride);

        vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                marker_pipeline_layout, 1, 1, &materials[0].descriptor_set, 1,
                                &dynamic_offset);

        vkCmdDrawIndexed(command_buffer, cone_mesh.value().indexCount(), 1, 0, 0, 0);
    }
}

} // namespace application
