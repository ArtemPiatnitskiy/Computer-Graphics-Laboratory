#pragma once

#include "../graphics_internal.hpp"
#include "../scene/scene.hpp"
#include "mesh_gpu.hpp"
#include "texture_gpu.hpp"
#include "shadow_map.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace application {
class ResourceUploader;

class Renderer {
public:
    Renderer(const graphics::internal::Context& context, const Scene& scene);

    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void render(const graphics::internal::FrameData& fd, float time_seconds);

    void requestSamplerUpdate();

private:
    static constexpr uint32_t OBJECTS_COUNT = Scene::object_count;
    static constexpr uint32_t SCENE_COUNT = 1;
    static constexpr uint32_t SHADOW_COUNT = 2;
    static constexpr uint32_t MATERIALS_COUNT = 3;

    const graphics::internal::Context& context_;
    const Scene& scene_;

    struct SceneUniforms {
        alignas(16) glm::mat4 view_projection;
        alignas(16) glm::mat4 light_view_projection;
        alignas(16) glm::mat4 spot_view_projection;
        alignas(16) glm::vec4 camera_position;
        alignas(16) glm::vec4 ambient;
        alignas(16) glm::vec4 light_direction; // XYZ — направление к источнику; W не используется
        alignas(16) glm::vec4 light_color_intensity;
        alignas(16) glm::uvec4
            light_counts; // X — число точечных источников; Y — прожекторов; ZW пока не используются
        alignas(16) glm::vec4 shadow_parameters; // X — включены ли тени солнца
    };

    struct ShadowUniforms {
        alignas(16) glm::mat4 light_view_projection;
    };

    struct ModelUniforms {
        alignas(16) glm::mat4 model;
        alignas(16) glm::vec4 color;
        alignas(16) glm::vec4 specular_shininess; // RGB цвет блика + shininess
    };

    struct UniformResources {
        VkBuffer uniform_buffer = VK_NULL_HANDLE;
        VmaAllocation uniform_allocation = nullptr;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    };

    struct TexturePushConstants {
        uint32_t effect_enabled;
        float time;
        float speed;
        float strength;
    };

    static_assert(sizeof(TexturePushConstants) == 16);
    static_assert(sizeof(SceneUniforms) == 288);
    static_assert(sizeof(ShadowUniforms) == 64);
    static_assert(sizeof(ModelUniforms) == 96);

    struct MaterialResources {
        std::optional<TextureGpu> albedo;
        VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        std::optional<TextureGpu> specular;
        std::optional<TextureGpu> emissive;
    };

    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipeline shadow_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout marker_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline marker_pipeline = VK_NULL_HANDLE;
    VkPipeline cone_pipeline = VK_NULL_HANDLE;

    VkBuffer point_light_buffer = VK_NULL_HANDLE;
    VmaAllocation point_light_allocation = nullptr;

    VkBuffer spot_light_buffer = VK_NULL_HANDLE;
    VmaAllocation spot_light_allocation = nullptr;

    VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;

    VkDeviceSize model_uniform_stride = 0;
    std::size_t model_uniform_capacity = OBJECTS_COUNT;
    std::size_t point_light_capacity = 1;
    std::size_t spotlight_capacity = 1;

    std::optional<MeshGpu> torus_mesh;
    std::optional<MeshGpu> sphere_mesh;
    std::optional<MeshGpu> cone_mesh;
    std::optional<MeshGpu> plane_mesh;

    UniformResources scene_resources{};
    UniformResources shadow_resources{};
    UniformResources spot_shadow_resources{};
    UniformResources model_resources{};

    std::array<MaterialResources, MATERIALS_COUNT> materials{};
    std::optional<TextureGpu> black_texture;
    std::optional<ShadowMap> shadow_map;
    std::optional<ShadowMap> spot_shadow_map;    

    VkImageLayout spot_shadow_map_layout =
        VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout shadow_map_layout = VK_IMAGE_LAYOUT_UNDEFINED;

    bool samplers_dirty = false;

    std::vector<uint32_t> readShaderFile(const std::string& path);
    VkShaderModule createShaderModule(const std::string& path);

    void textureLoading(ResourceUploader& uploader, const std::string& path,
                        std::optional<TextureGpu>& resources,
                        VkFormat format = VK_FORMAT_R8G8B8A8_SRGB);

    void generateMaterialMaps(const std::string& albedo_path, const std::string& specular_path,
                              const std::string& emissive_path);

    void createUniformBuffer(UniformResources& resources, VkDeviceSize bytes);
    void createPointLightBuffer(VkDeviceSize bytes);
    void createSpotLightBuffer(VkDeviceSize bytes);

    void updateUniformBuffer(const void* data, VkDeviceSize uniform_bytes, UniformResources& object,
                             VkDeviceSize offset = 0);

    void destroyUniformBuffer(UniformResources& object);

    VkDescriptorSetLayout createDescriptorSetLayout(const VkDescriptorSetLayoutBinding* bindings,
                                                    uint32_t binding_count);

    VkDescriptorPool createDescriptorPool();
    VkDescriptorSet allocateDescriptorSet(VkDescriptorSetLayout layout);

    void writeUniformBufferDescriptor(
        VkDescriptorSet descriptor_set, const UniformResources& resources,
        VkDeviceSize uniform_bytes,
        VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);

    void writeModelUniformDescriptors();

    void writeTextureDescriptor(VkDescriptorSet descriptor_set, uint32_t binding,
                                const TextureGpu& resources);

    void writeMaterialTextureDescriptors();
    void writeShadowMapDescriptor(uint32_t binding, const ShadowMap& map);
    void writeStorageBufferDescriptor(uint32_t binding, VkBuffer buffer, VkDeviceSize bytes);
    void updateSamplers();

    void ensurePointLightCapacity();
    void ensureSpotLightCapacity();
    void ensureModelUniformCapacity();

    VkPipelineLayout createPipelineLayout();

    VkVertexInputBindingDescription makeVertexBindingDescription();

    std::array<VkVertexInputAttributeDescription, 3> makeVertexPositionAttributeDescriptions();

    VkPipelineInputAssemblyStateCreateInfo
    makeInputAssemblyState(VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

    VkPipelineViewportStateCreateInfo makeViewportState();
    VkPipelineRasterizationStateCreateInfo makeRasterizationState();
    VkPipelineMultisampleStateCreateInfo makeMultisampleState();
    VkPipelineDepthStencilStateCreateInfo makeDepthStencilState();
    VkPipelineColorBlendAttachmentState makeColorBlendAttachmentState();

    VkPipeline
    createGraphicsPipeline(VkPipelineLayout pipeline_layout, const std::string& vertex_path,
                           const std::string& fragment_path, bool position_only = false,
                           VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

    VkPipeline createShadowPipeline();
    void recordShadowPass(
        VkCommandBuffer command_buffer,
        const ShadowMap& map,
        VkDescriptorSet light_set,
        VkImageLayout& map_layout,
        bool draw_geometry
    );

    glm::mat4 makeModelMatrix(const ObjectState& state);
    glm::mat4 makeSpotConeModel(const SpotLight& light);

    glm::mat4 makeSunViewProjection() const;

    glm::mat4 makeSpotViewProjection(const SpotLight& light) const;

    void drawLightMarker(VkCommandBuffer command_buffer, std::size_t uniform_index);

    void drawLightMarkers(VkCommandBuffer command_buffer);
    void updateMarkerUniforms();
    void drawSpotLightCones(VkCommandBuffer command_buffer);

    void destroy() noexcept;
};
} // namespace application
