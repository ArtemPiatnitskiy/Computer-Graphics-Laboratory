#include "renderer.hpp"
#include "buffer_allocation.hpp"
#include "resource_uploader.hpp"

#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define STB_PERLIN_IMPLEMENTATION
#include <stb_perlin.h>

namespace application {

std::vector<uint32_t> Renderer::readShaderFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open shader file: " + path);
    }
    const auto size = file.tellg();

    if (size <= 0 || size % sizeof(uint32_t) != 0) {
        throw std::runtime_error("Shader file size is not a multiple of 4 bytes: " + path);
    }

    std::vector<uint32_t> buffer(size / sizeof(uint32_t));

    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        throw std::runtime_error("Failed to read shader file: " + path);
    }
    file.close();

    return buffer;
}

VkShaderModule Renderer::createShaderModule(const std::string& path) {
    std::vector<uint32_t> shader_code = readShaderFile(path);
    const VkShaderModuleCreateInfo create_info = {.sType =
                                                      VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                                  .codeSize = shader_code.size() * sizeof(uint32_t),
                                                  .pCode = shader_code.data()};

    VkShaderModule shader_module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(context_.device, &create_info, nullptr, &shader_module) !=
        VK_SUCCESS) {
        throw std::runtime_error("Failed to create shader module: " + path);
    }
    return shader_module;
}

void Renderer::textureLoading(ResourceUploader& uploader, const std::string& path,
                              std::optional<TextureGpu>& resources, VkFormat format) {
    int width, height, channels;

    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path.c_str(), &width, &height, &channels, STBI_rgb_alpha), stbi_image_free);
    if (!pixels) {
        throw std::runtime_error("Failed to load texture image: " + path);
    }

    resources.emplace(context_.device, context_.allocator, uploader, pixels.get(),
                      static_cast<uint32_t>(width), static_cast<uint32_t>(height), format);
}

void Renderer::generateMaterialMaps(const std::string& albedo_path,
                                    const std::string& specular_path,
                                    const std::string& emissive_path) {
    int width, height, channels;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels_albedo(
        stbi_load(albedo_path.c_str(), &width, &height, &channels, STBI_rgb_alpha),
        stbi_image_free);

    if (!pixels_albedo) {
        throw std::runtime_error("Failed to load albedo texture: " + albedo_path);
    }

    const size_t pixel_count = static_cast<size_t>(width) * height;

    std::vector<uint8_t> specular_pixels(pixel_count * 4);
    std::vector<uint8_t> emissive_pixels(pixel_count * 4);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t p = 4 * (static_cast<size_t>(y) * width + x);

            const glm::vec3 rgb{pixels_albedo.get()[p] / 255.0f,
                                pixels_albedo.get()[p + 1] / 255.0f,
                                pixels_albedo.get()[p + 2] / 255.0f};

            const float brightness = 0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;

            const float mask = glm::smoothstep(0.10f, 0.45f, brightness);
            const uint8_t specular_value = static_cast<uint8_t>(mask * 255.0f + 0.5f);

            specular_pixels[p] = specular_value;
            specular_pixels[p + 1] = specular_value;
            specular_pixels[p + 2] = specular_value;
            specular_pixels[p + 3] = 255;

            const float u = (static_cast<float>(x) + 0.5f) / width;
            const float v = (static_cast<float>(y) + 0.5f) / height;

            const float noise = stb_perlin_noise3(u * 8.0f, v * 8.0f, 0.5f, 8, 8, 0);

            const float fog = glm::smoothstep(0.55f, 0.75f, 0.5f + 0.5f * noise);

            const float stars = glm::smoothstep(0.60f, 0.90f, brightness);

            const glm::vec3 emission = glm::clamp(rgb * stars + glm::vec3(0.15f, 0.05f, 0.8f) * fog,
                                                  glm::vec3(0.0f), glm::vec3(1.0f));

            emissive_pixels[p] = static_cast<uint8_t>(emission.r * 255.0f + 0.5f);

            emissive_pixels[p + 1] = static_cast<uint8_t>(emission.g * 255.0f + 0.5f);

            emissive_pixels[p + 2] = static_cast<uint8_t>(emission.b * 255.0f + 0.5f);

            emissive_pixels[p + 3] = 255;
        }
    }

    const int result =
        stbi_write_png(specular_path.c_str(), width, height, 4, specular_pixels.data(), width * 4);
    const int result_emissive =
        stbi_write_png(emissive_path.c_str(), width, height, 4, emissive_pixels.data(), width * 4);

    if (result == 0 || result_emissive == 0) {
        throw std::runtime_error("Failed to write specular or emissive texture");
    }
}

void Renderer::createUniformBuffer(UniformResources& resources, VkDeviceSize bytes) {
    createBuffer(context_.allocator, bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                 resources.uniform_buffer, resources.uniform_allocation);
}

void Renderer::createPointLightBuffer(VkDeviceSize bytes) {
    createBuffer(context_.allocator, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_light_buffer,
                 point_light_allocation);
}

void Renderer::createSpotLightBuffer(VkDeviceSize bytes) {
    createBuffer(context_.allocator, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_light_buffer,
                 spot_light_allocation);
}

void Renderer::updateUniformBuffer(const void* data, VkDeviceSize uniform_bytes,
                                   UniformResources& object, VkDeviceSize offset) {
    if (vmaCopyMemoryToAllocation(context_.allocator, data, object.uniform_allocation, offset,
                                  uniform_bytes) != VK_SUCCESS) {
        throw std::runtime_error("Failed to update uniform buffer");
    }
}

void Renderer::destroyUniformBuffer(UniformResources& object) {
    vmaDestroyBuffer(context_.allocator, object.uniform_buffer, object.uniform_allocation);
}

VkDescriptorSetLayout
Renderer::createDescriptorSetLayout(const VkDescriptorSetLayoutBinding* bindings,
                                    uint32_t binding_count) {
    const VkDescriptorSetLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = binding_count,
        .pBindings = bindings};

    VkDescriptorSetLayout result_layout = VK_NULL_HANDLE;

    if (vkCreateDescriptorSetLayout(context_.device, &layout_info, nullptr, &result_layout) !=
        VK_SUCCESS) {
        throw std::runtime_error("Failed to create descriptor set layout");
    }
    return result_layout;
}

VkDescriptorPool Renderer::createDescriptorPool() {
    const VkDescriptorPoolSize pool_sizes[] = {
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = SCENE_COUNT + SHADOW_COUNT},
        // Оба набора выделяются с scene_set_layout, содержащим два SSBO-binding.
        {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 2 * (SCENE_COUNT + SHADOW_COUNT)},
        {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = MATERIALS_COUNT},
        {
            .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount =
                3 * MATERIALS_COUNT + 2 * (SCENE_COUNT + SHADOW_COUNT)
            }
        };

    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = SCENE_COUNT + SHADOW_COUNT + MATERIALS_COUNT,
        .poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes)),
        .pPoolSizes = pool_sizes,
    };

    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;

    if (vkCreateDescriptorPool(context_.device, &pool_info, nullptr, &descriptor_pool) !=
        VK_SUCCESS) {
        throw std::runtime_error("Failed to create descriptor pool");
    }
    return descriptor_pool;
}

VkDescriptorSet Renderer::allocateDescriptorSet(VkDescriptorSetLayout layout) {
    const VkDescriptorSetAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout};

    VkDescriptorSet result_set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(context_.device, &allocate_info, &result_set) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate descriptor set");
    }
    return result_set;
}

void Renderer::writeUniformBufferDescriptor(VkDescriptorSet descriptor_set,
                                            const UniformResources& resources,
                                            VkDeviceSize uniform_bytes,
                                            VkDescriptorType descriptor_type) {
    const VkDescriptorBufferInfo buffer_info = {
        .buffer = resources.uniform_buffer, .offset = 0, .range = uniform_bytes};

    const VkWriteDescriptorSet descriptor_write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                                   .dstSet = descriptor_set,
                                                   .dstBinding = 0,
                                                   .dstArrayElement = 0,
                                                   .descriptorCount = 1,
                                                   .descriptorType = descriptor_type,
                                                   .pBufferInfo = &buffer_info};

    vkUpdateDescriptorSets(context_.device, 1, &descriptor_write, 0, nullptr);
}

void Renderer::writeModelUniformDescriptors() {
    for (const auto& material : materials) {
        writeUniformBufferDescriptor(material.descriptor_set, model_resources,
                                     sizeof(ModelUniforms),
                                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
    }
}

void Renderer::writeTextureDescriptor(VkDescriptorSet descriptor_set, uint32_t binding,
                                      const TextureGpu& resources) {
    const VkDescriptorImageInfo image_info = {.sampler = resources.sampler(),
                                              .imageView = resources.imageView(),
                                              .imageLayout =
                                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    const VkWriteDescriptorSet descriptor_write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                                   .dstSet = descriptor_set,
                                                   .dstBinding = binding,
                                                   .dstArrayElement = 0,
                                                   .descriptorCount = 1,
                                                   .descriptorType =
                                                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                   .pImageInfo = &image_info};

    vkUpdateDescriptorSets(context_.device, 1, &descriptor_write, 0, nullptr);
}

void Renderer::writeShadowMapDescriptor(
    uint32_t binding,
    const ShadowMap& map) {
    const VkDescriptorImageInfo image_info = {
        // Сэмплер сравнения уже закреплён в scene_set_layout.
        .imageView = map.imageView(),
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = scene_resources.descriptor_set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = &image_info,
    };
    vkUpdateDescriptorSets(context_.device, 1, &write, 0, nullptr);
}

void Renderer::writeMaterialTextureDescriptors() {
    for (const auto& material : materials) {
        writeTextureDescriptor(material.descriptor_set, 1, material.albedo.value());

        const auto& specular_texture =
            material.specular ? material.specular.value() : black_texture.value();

        const auto& emissive_texture =
            material.emissive ? material.emissive.value() : black_texture.value();

        writeTextureDescriptor(material.descriptor_set, 2, specular_texture);
        writeTextureDescriptor(material.descriptor_set, 3, emissive_texture);
    }
}

void Renderer::writeStorageBufferDescriptor(uint32_t binding, VkBuffer buffer, VkDeviceSize bytes) {
    const VkDescriptorBufferInfo buffer_info = {.buffer = buffer, .offset = 0, .range = bytes};

    const VkWriteDescriptorSet descriptor_write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                                   .dstSet = scene_resources.descriptor_set,
                                                   .dstBinding = binding,
                                                   .dstArrayElement = 0,
                                                   .descriptorCount = 1,
                                                   .descriptorType =
                                                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                   .pBufferInfo = &buffer_info};

    vkUpdateDescriptorSets(context_.device, 1, &descriptor_write, 0, nullptr);
}

void Renderer::ensurePointLightCapacity() {
    if (scene_.point_lights.size() <= point_light_capacity)
        return;

    size_t new_capacity = scene_.point_lights.size() * 2;

    VkDeviceSize new_bytes = sizeof(PointLight) * new_capacity;

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VmaAllocation new_allocation = nullptr;

    createBuffer(context_.allocator, new_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, new_buffer,
                 new_allocation);

    const VkBuffer old_buffer = point_light_buffer;
    const VmaAllocation old_allocation = point_light_allocation;

    point_light_buffer = new_buffer;
    point_light_allocation = new_allocation;

    writeStorageBufferDescriptor(1, point_light_buffer, new_bytes);

    vmaDestroyBuffer(context_.allocator, old_buffer, old_allocation);

    point_light_capacity = new_capacity;
}

void Renderer::ensureSpotLightCapacity() {
    if (scene_.spot_lights.size() <= spotlight_capacity)
        return;

    size_t new_capacity = scene_.spot_lights.size() * 2;

    VkDeviceSize new_bytes = sizeof(SpotLight) * new_capacity;

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VmaAllocation new_allocation = nullptr;

    createBuffer(context_.allocator, new_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, new_buffer,
                 new_allocation);

    const VkBuffer old_buffer = spot_light_buffer;
    const VmaAllocation old_allocation = spot_light_allocation;

    spot_light_buffer = new_buffer;
    spot_light_allocation = new_allocation;

    writeStorageBufferDescriptor(2, spot_light_buffer, new_bytes);

    vmaDestroyBuffer(context_.allocator, old_buffer, old_allocation);

    spotlight_capacity = new_capacity;
}

void Renderer::ensureModelUniformCapacity() {
    const size_t required_count =
        OBJECTS_COUNT + scene_.point_lights.size() + 2 * scene_.spot_lights.size();

    if (required_count <= model_uniform_capacity)
        return;

    const size_t new_capacity = required_count * 2;

    VkDeviceSize new_bytes = model_uniform_stride * new_capacity;

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VmaAllocation new_allocation = nullptr;

    const VkBuffer old_buffer = model_resources.uniform_buffer;
    const VmaAllocation old_allocation = model_resources.uniform_allocation;

    createBuffer(context_.allocator, new_bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, new_buffer,
                 new_allocation);

    model_resources.uniform_buffer = new_buffer;
    model_resources.uniform_allocation = new_allocation;

    writeModelUniformDescriptors();

    vmaDestroyBuffer(context_.allocator, old_buffer, old_allocation);

    model_uniform_capacity = new_capacity;
}

void Renderer::updateSamplers() {
    constexpr VkFilter filters[] = {VK_FILTER_NEAREST, VK_FILTER_LINEAR};
    constexpr VkSamplerAddressMode address_modes[] = {VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                                      VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                                                      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};

    const VkFilter filter = filters[scene_.settings.texture_filter];
    const VkSamplerAddressMode address_mode = address_modes[scene_.settings.texture_address_mode];

    // Старые дескрипторы уже не используются очередью при замене сэмплеров.
    try {
        for (auto& material : materials) {
            material.albedo.value().recreateSampler(filter, address_mode);
            if (material.specular) {
                material.specular->recreateSampler(filter, address_mode);
            }
            if (material.emissive) {
                material.emissive->recreateSampler(filter, address_mode);
            }
        }
        black_texture.value().recreateSampler(filter, address_mode);

    } catch (...) {
        // Часть текстур могла получить новые сэмплеры до ошибки.
        writeMaterialTextureDescriptors();
        throw;
    }
    writeMaterialTextureDescriptors();
    samplers_dirty = false;
}

} // namespace application
