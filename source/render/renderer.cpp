#include "renderer.hpp"
#include "glm/fwd.hpp"
#include "resource_uploader.hpp"
#include "../scene/mesh_data.hpp"

#include <iostream>
#include <iterator>
#include <stdexcept>
#include <cmath>

#include <glm/gtc/matrix_transform.hpp>

namespace application {

Renderer::Renderer(const graphics::internal::Context& context, const Scene& scene)
    : context_(context), scene_(scene) {
    try {
        VkPhysicalDeviceProperties device_properties;
        vkGetPhysicalDeviceProperties(context_.physical_device, &device_properties);

        std::cout << "Using Vulkan device: " << device_properties.deviceName << "\n"
                  << "Min uniform buffer offset alignment: "
                  << device_properties.limits.minUniformBufferOffsetAlignment
                  << " Sizeof ModelUniforms: " << sizeof(ModelUniforms) << std::endl;

        VkDeviceSize alignment = device_properties.limits.minUniformBufferOffsetAlignment;
        model_uniform_stride = (sizeof(ModelUniforms) + alignment - 1) / alignment * alignment;

        const Mesh tour = makeTorus(0.8f, 0.35f, 128, 64);
        const Mesh plane = makePlane(10.0f);
        const Mesh sphere = makeSphere(12, 24);
        const Mesh cone = makeConeLines(24);

        ResourceUploader uploader(context_.device, context_.graphics_queue,
                                  context_.graphics_queue_index);

        generateMaterialMaps("textures/space.png", "textures/space_specular.png",
                             "textures/space_emissive.png");

        textureLoading(uploader, "textures/space_specular.png", materials[0].specular,
                       VK_FORMAT_R8G8B8A8_UNORM);

        textureLoading(uploader, "textures/space_emissive.png", materials[0].emissive);

        const std::array<uint8_t, 4> black_pixel{0, 0, 0, 255};

        black_texture.emplace(context_.device, context_.allocator, uploader, black_pixel.data(), 1,
                              1, VK_FORMAT_R8G8B8A8_UNORM);

        textureLoading(uploader, "textures/space.png", materials[0].albedo);
        textureLoading(uploader, "textures/milkyWay.png", materials[1].albedo);

        // Светлый матовый камень: specular и emissive используют чёрную заглушку.
        textureLoading(uploader, "textures/floor_limestone.png", materials[2].albedo);

        plane_mesh.emplace(context_.allocator, uploader, plane);
        torus_mesh.emplace(context_.allocator, uploader, tour);
        sphere_mesh.emplace(context_.allocator, uploader, sphere);
        cone_mesh.emplace(context_.allocator, uploader, cone);

        shadow_map.emplace(context_.device, context_.physical_device, context_.allocator);
        spot_shadow_map.emplace(context_.device, context_.physical_device, context_.allocator);

        std::cout << "Vertices: " << tour.vertices.size() << std::endl;
        std::cout << "Indices: " << tour.indices.size() << std::endl;
        std::cout << "Index Count: " << torus_mesh.value().indexCount() << std::endl;

        const VkDescriptorSetLayoutBinding uniform_binding = {
            .binding = 0, // шейдер будет обращаться к записи 0
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1, // в записи один дескриптор буфера
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT |
                          VK_SHADER_STAGE_FRAGMENT_BIT, // UBO читают обе стадии шейдера
            .pImmutableSamplers = nullptr               // не используем сэмплеры
        };

        const VkDescriptorSetLayoutBinding point_light_storage_binding = {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = nullptr};

        const VkDescriptorSetLayoutBinding spotlight_storage_binding = {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = nullptr};

        const VkSampler shadow_sampler = shadow_map.value().sampler();
        const VkSampler spot_shadow_sampler = spot_shadow_map.value().sampler();

        const VkDescriptorSetLayoutBinding shadow_binding = {
            .binding = 3,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = &shadow_sampler,
        };

        const VkDescriptorSetLayoutBinding spot_shadow_binding = {
            .binding = 4,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = &spot_shadow_sampler,
        };

        const VkDescriptorSetLayoutBinding scene_bindings[] = {
            uniform_binding,
            point_light_storage_binding,
            spotlight_storage_binding,
            shadow_binding,
            spot_shadow_binding
        };

        scene_set_layout = createDescriptorSetLayout(
            scene_bindings, static_cast<uint32_t>(std::size(scene_bindings)));

        VkDescriptorSetLayoutBinding model_binding = uniform_binding;
        model_binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;

        const VkDescriptorSetLayoutBinding texture_binding = {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pImmutableSamplers = nullptr,
        };

        VkDescriptorSetLayoutBinding specular_binding = texture_binding;
        specular_binding.binding = 2;

        VkDescriptorSetLayoutBinding emissive_binding = texture_binding;
        emissive_binding.binding = 3;

        const VkDescriptorSetLayoutBinding model_bindings[] = {model_binding, texture_binding,
                                                               specular_binding, emissive_binding};

        model_set_layout = createDescriptorSetLayout(
            model_bindings, static_cast<uint32_t>(std::size(model_bindings)));

        descriptor_pool = createDescriptorPool();
        createUniformBuffer(scene_resources, sizeof(SceneUniforms));

        scene_resources.descriptor_set = allocateDescriptorSet(scene_set_layout);

        writeUniformBufferDescriptor(scene_resources.descriptor_set, scene_resources,
                                     sizeof(SceneUniforms));

        writeShadowMapDescriptor(3, shadow_map.value());
        writeShadowMapDescriptor(4, spot_shadow_map.value());

        createUniformBuffer(shadow_resources, sizeof(ShadowUniforms));
        createUniformBuffer(spot_shadow_resources, sizeof(ShadowUniforms));
        // Проход теней использует только binding 0 того же layout сцены.
        shadow_resources.descriptor_set = allocateDescriptorSet(scene_set_layout);
        spot_shadow_resources.descriptor_set = allocateDescriptorSet(scene_set_layout);
        writeUniformBufferDescriptor(shadow_resources.descriptor_set, shadow_resources,
                                     sizeof(ShadowUniforms));
        writeUniformBufferDescriptor(spot_shadow_resources.descriptor_set, spot_shadow_resources,
                                     sizeof(ShadowUniforms));

        createUniformBuffer(model_resources, model_uniform_stride * model_uniform_capacity);

        for (auto& material : materials) {
            material.descriptor_set = allocateDescriptorSet(model_set_layout);
        }

        updateSamplers();
        writeModelUniformDescriptors();

        point_light_capacity = scene_.point_lights.empty() ? 1 : scene_.point_lights.size();

        const VkDeviceSize point_light_bytes = sizeof(PointLight) * point_light_capacity;
        createPointLightBuffer(point_light_bytes);
        writeStorageBufferDescriptor(1, point_light_buffer, point_light_bytes);

        spotlight_capacity = scene_.spot_lights.empty() ? 1 : scene_.spot_lights.size();
        const VkDeviceSize spot_light_bytes = sizeof(SpotLight) * spotlight_capacity;

        createSpotLightBuffer(spot_light_bytes);
        writeStorageBufferDescriptor(2, spot_light_buffer, spot_light_bytes);

        pipeline_layout = createPipelineLayout();
        pipeline = createGraphicsPipeline(pipeline_layout, "shaders/triangle.vert.spv",
                                          "shaders/triangle.frag.spv");
        shadow_pipeline = createShadowPipeline();
        marker_pipeline_layout = createPipelineLayout();
        marker_pipeline = createGraphicsPipeline(marker_pipeline_layout, "shaders/marker.vert.spv",
                                                 "shaders/marker.frag.spv", true);
        cone_pipeline = createGraphicsPipeline(marker_pipeline_layout, "shaders/marker.vert.spv",
                                               "shaders/marker.frag.spv", true,
                                               VK_PRIMITIVE_TOPOLOGY_LINE_LIST);

    } catch (...) {
        destroy();
        throw;
    }
}

Renderer::~Renderer() {
    destroy();
}

void Renderer::destroy() noexcept {
    vkQueueWaitIdle(context_.graphics_queue);
    vkDestroyPipeline(context_.device, pipeline, nullptr);
    vkDestroyPipeline(context_.device, shadow_pipeline, nullptr);
    vkDestroyPipeline(context_.device, marker_pipeline, nullptr);
    vkDestroyPipeline(context_.device, cone_pipeline, nullptr);
    vkDestroyPipelineLayout(context_.device, pipeline_layout, nullptr);
    vkDestroyPipelineLayout(context_.device, marker_pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context_.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context_.device, scene_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(context_.device, model_set_layout, nullptr);

    torus_mesh.reset();
    sphere_mesh.reset();
    cone_mesh.reset();
    plane_mesh.reset();
    shadow_map.reset();
    spot_shadow_map.reset();
    for (auto& material : materials) {
        material.albedo.reset();
        material.specular.reset();
        material.emissive.reset();
    }
    black_texture.reset();
    vmaDestroyBuffer(context_.allocator, point_light_buffer, point_light_allocation);
    vmaDestroyBuffer(context_.allocator, spot_light_buffer, spot_light_allocation);
    destroyUniformBuffer(scene_resources);
    destroyUniformBuffer(shadow_resources);
    destroyUniformBuffer(spot_shadow_resources);
    destroyUniformBuffer(model_resources);
}

void Renderer::requestSamplerUpdate() {
    samplers_dirty = true;
}

void Renderer::render(const graphics::internal::FrameData& fd, float time_seconds) {
    if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
        throw std::runtime_error("Failed to reset scene command buffer");
    }
    ensureModelUniformCapacity();
    ensurePointLightCapacity();
    ensureSpotLightCapacity();

    if (samplers_dirty) {
        updateSamplers();
    }

    const ShadowUniforms shadow_uniforms = {
        .light_view_projection = makeSunViewProjection()
    };

    updateUniformBuffer(&shadow_uniforms, sizeof(shadow_uniforms), shadow_resources);

    ShadowUniforms spot_shadow_uniforms = {
        .light_view_projection = glm::mat4(1.0f)
    };

    const int spot_index = scene_.spot_light_index;

    const bool has_spot_light =
        spot_index >= 0 &&
        static_cast<size_t>(spot_index) < scene_.spot_lights.size();

    if (has_spot_light) {
        const SpotLight& light = scene_.spot_lights[spot_index];

        spot_shadow_uniforms.light_view_projection =
            makeSpotViewProjection(light);
    }

    updateUniformBuffer(
        &spot_shadow_uniforms,
        sizeof(spot_shadow_uniforms),
        spot_shadow_resources
    );

    const VkCommandBufferBeginInfo command_buffer_begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin) != VK_SUCCESS) {
        throw std::runtime_error("Failed to begin scene command buffer");
    }

    const VkViewport viewport = {.x = 0.0f,
                                 .y = 0.0f,
                                 .width = static_cast<float>(context_.swapchain_extent.width),
                                 .height = static_cast<float>(context_.swapchain_extent.height),
                                 .minDepth = 0.0f,
                                 .maxDepth = 1.0f};

    const VkRect2D scissor = {.offset = {0, 0}, .extent = context_.swapchain_extent};

    const VkDeviceSize offset = 0;

    const float aspect = static_cast<float>(context_.swapchain_extent.width) /
                         static_cast<float>(context_.swapchain_extent.height);

    const SceneUniforms scene_uniforms = {
        .view_projection =
            scene_.camera.makeProjectionMatrix(aspect) * scene_.camera.makeViewMatrix(),
        .light_view_projection = shadow_uniforms.light_view_projection,
        .spot_view_projection = spot_shadow_uniforms.light_view_projection,
        .camera_position = glm::vec4(scene_.camera.position, 1.0f),
        .ambient = glm::vec4(scene_.ambient_light.color, scene_.ambient_light.intensity),
        .light_direction = glm::vec4(scene_.directional_light.direction, 0.0f),
        .light_color_intensity =
            glm::vec4(scene_.directional_light.color, scene_.directional_light.intensity),
        .light_counts = glm::uvec4(static_cast<uint32_t>(scene_.point_lights.size()),
                                   static_cast<uint32_t>(scene_.spot_lights.size()), scene_.spot_light_index, 0u),
        .shadow_parameters = glm::vec4(
            scene_.shadows.enabled ? 1.0f : 0.0f,
            (scene_.spot_enabled && has_spot_light) ? 1.0f : 0.0f,
            0.0f,
            0.0f
        )
    };

    if (!scene_.point_lights.empty()) {
        const VkDeviceSize light_bytes = sizeof(PointLight) * scene_.point_lights.size();

        if (vmaCopyMemoryToAllocation(context_.allocator, scene_.point_lights.data(),
                                      point_light_allocation, 0, light_bytes) != VK_SUCCESS) {
            throw std::runtime_error("Failed to update point light buffer");
        }
    }

    if (!scene_.spot_lights.empty()) {
        const VkDeviceSize light_bytes = sizeof(SpotLight) * scene_.spot_lights.size();

        if (vmaCopyMemoryToAllocation(context_.allocator, scene_.spot_lights.data(),
                                      spot_light_allocation, 0, light_bytes) != VK_SUCCESS) {
            throw std::runtime_error("Failed to update spot light buffer");
        }
    }

    updateUniformBuffer(&scene_uniforms, sizeof(SceneUniforms), scene_resources);

    for (uint32_t i = 0; i < OBJECTS_COUNT; ++i) {
        const auto& state = scene_.object_states[i];

        const ModelUniforms model_data = {.model = makeModelMatrix(state),
                                          .color = glm::vec4(state.color, 1.0f),
                                          .specular_shininess =
                                              glm::vec4(state.specular_color, state.shininess)};

        updateUniformBuffer(&model_data, sizeof(model_data), model_resources,
                            i * model_uniform_stride);
    }

    updateMarkerUniforms();

    recordShadowPass(
        fd.command_buffer,
        shadow_map.value(),
        shadow_resources.descriptor_set,
        shadow_map_layout,
        true
    );

    recordShadowPass(
        fd.command_buffer,
        spot_shadow_map.value(),
        spot_shadow_resources.descriptor_set,
        spot_shadow_map_layout,
        has_spot_light
    );

    VkClearValue clear_values[2]{};
    clear_values[0].color = {.float32 = {0.08f, 0.12f, 0.20f, 1.0f}};
    clear_values[1].depthStencil = {1.0f, 0};

    const VkRenderPassBeginInfo render_pass_begin = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context_.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = {.extent = context_.swapchain_extent},
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };
    vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                            0, // первый набор привязываем в место set = 0
                            1, &scene_resources.descriptor_set, 0,
                            nullptr // динамические смещения не используются
    );

    for (uint32_t i = 0; i < OBJECTS_COUNT; ++i) {
        const auto& state = scene_.object_states[i];
        const MeshGpu& mesh =
            state.mesh_type == MeshType::Plane ? plane_mesh.value() : torus_mesh.value();
        const VkBuffer vertex_buffer = mesh.vertexBuffer();
        vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
        vkCmdBindIndexBuffer(fd.command_buffer, mesh.indexBuffer(), 0, VK_INDEX_TYPE_UINT32);

        const uint32_t dynamic_offset = static_cast<uint32_t>(i * model_uniform_stride);

        const VkDescriptorSet material_set = materials[state.material_index].descriptor_set;

        const TexturePushConstants data = {
            .effect_enabled = state.texture_effect_enabled ? 1u : 0u,
            .time = time_seconds,
            .speed = state.texture_effect_speed,
            .strength = state.texture_effect_strength};

        vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(data), &data);

        vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, // первый набор привязываем в место set = 1
                                1, &material_set, 1,
                                &dynamic_offset // передаём смещение для текущего объекта
        );

        vkCmdDrawIndexed(fd.command_buffer, mesh.indexCount(), 1, 0, 0, 0);
    }

    drawLightMarkers(fd.command_buffer);
    drawSpotLightCones(fd.command_buffer);

    vkCmdEndRenderPass(fd.command_buffer);

    if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
        throw std::runtime_error("Failed to end scene command buffer");
    }
}

glm::mat4 Renderer::makeSunViewProjection() const {
    glm::vec3 to_light = scene_.directional_light.direction;

    if (glm::dot(to_light, to_light) < 0.000001f) {
        to_light = glm::vec3(0.0f, 1.0f, 0.0f);
    } else {
        to_light = glm::normalize(to_light);
    }

    // Область теней следует за положением камеры, сохраняя ориентацию по солнцу.
    const glm::vec3 center = scene_.camera.position;
    const glm::vec3 eye = center + to_light * 15.0f;

    const glm::vec3 up =
        std::abs(to_light.y) > 0.99f
            ? glm::vec3(0.0f, 0.0f, 1.0f)
            : glm::vec3(0.0f, 1.0f, 0.0f);

    const glm::mat4 view = glm::lookAtRH(eye, center, up);

    const float half_extent = scene_.shadows.half_extent;

    glm::mat4 projection = glm::orthoRH_ZO(
        -half_extent, half_extent,
        -half_extent, half_extent,
        0.1f, 40.0f
    );

    projection[1][1] *= -1.0f;

    return projection * view;
}


glm::mat4 Renderer::makeSpotViewProjection(const SpotLight& light) const {
    const glm::vec3 light_position = glm::vec3(light.position);
    const glm::vec3 light_direction = glm::normalize(glm::vec3(light.direction_inner_cos));

    const glm::vec3 up =
        std::abs(light_direction.y) > 0.99f
            ? glm::vec3(0.0f, 0.0f, 1.0f)
            : glm::vec3(0.0f, 1.0f, 0.0f);

    const glm::mat4 view = glm::lookAtRH(light_position, light_position + light_direction, up);

    const float outer_angle = std::acos(light.outer_cos.x);
    const float aspect_ratio = 1.0f;
    const float near_plane = 0.1f;
    const float far_plane = 20.0f;

    glm::mat4 projection = glm::perspectiveRH_ZO(
        outer_angle * 2.0f,
        aspect_ratio,
        near_plane,
        far_plane
    );

    projection[1][1] *= -1.0f;

    return projection * view;
}

} // namespace application
