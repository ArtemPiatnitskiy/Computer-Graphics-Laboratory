#include "application.hpp"
#include "graphics_internal.hpp"
#include <cstdint>
#include <exception>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <fstream>
#include <iterator>
#include <numbers>
#include <cmath>
#include <array>
#include <iostream>
#include <memory>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define STB_PERLIN_IMPLEMENTATION
#include <stb_perlin.h>

#include <imgui.h>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace application {

	namespace {
		constexpr uint32_t OBJECTS_COUNT = 2;
		constexpr uint32_t SCENE_COUNT = 1;
		constexpr uint32_t MATERIALS_COUNT = 2;

		VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
		VkPipeline pipeline = VK_NULL_HANDLE;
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

		VkCommandPool upload_command_pool = VK_NULL_HANDLE;

		VkDeviceSize model_uniform_stride = 0;
		size_t model_uniform_capacity = OBJECTS_COUNT;

		glm::vec3 camera_position{0.0f, 0.0f, 4.0f};
		glm::vec3 camera_forward{0.0f, 0.0f, -1.0f};
		float camera_speed = 2.0f;
		bool mouse_look_enabled = false;

		float camera_yaw = -90.0f;
		float camera_pitch = 0.0f;
		float mouse_sensitivity = 0.1f; // градусов на единицу смещения мыши
		float camera_fov_degrees = 50.0f;

		glm::vec3 ambient_color{1.0f};
		float ambient_intensity = 0.2f;

		glm::vec3 light_direction{-0.5f, 0.8f, -1.0f};
		glm::vec3 light_color{1.0f};
		float light_intensity = 0.8f;

		struct Vertex {
			float x, y, z, nx, ny, nz;
			float red, green, blue;
			float tex_u = 0.0f;
			float tex_v = 0.0f;
		};
		struct Mesh {
			std::vector<Vertex> vertices;
			std::vector<uint32_t> indices;
		};

		struct MeshResources {
			VkBuffer vertex_buffer = VK_NULL_HANDLE;
			VmaAllocation vertex_allocation = nullptr;

			VkBuffer index_buffer = VK_NULL_HANDLE;
			VmaAllocation index_allocation = nullptr;

			uint32_t index_count = 0;
		};

		MeshResources torus_mesh{};
		MeshResources sphere_mesh{};
		MeshResources cone_mesh{};

		struct SceneUniforms {
			alignas(16) glm::mat4 view_projection;
			alignas(16) glm::vec4 camera_position;
			alignas(16) glm::vec4 ambient;
			alignas(16) glm::vec4 light_direction; // XYZ — направление к источнику; W не используется
			alignas(16) glm::vec4 light_color_intensity;
			alignas(16) glm::uvec4 light_counts; // X — число точечных источников; Y — прожекторов; ZW пока не используются
		};

		struct ModelUniforms {
			alignas(16) glm::mat4 model;
			alignas(16) glm::vec4 color;
			alignas(16) glm::vec4 specular_shininess; // RGB цвет блика + shininess
		};

		// struct MarkerPushConstants {
		// 	alignas(16) glm::mat4 model;
		// 	alignas(16) glm::vec4 color;
		// };

		bool show_light_markers = true;

		// static_assert(sizeof(MarkerPushConstants) == 80);

		struct ObjectState {
			glm::vec3 position{0.0f};
			float rotation_x_degrees = 0.0f;
			float rotation_y_degrees = 0.0f;
			glm::vec3 scale{1.0f};
			glm::vec3 color{1.0f};
			glm::vec3 specular_color{1.0f};
			float shininess = 128.0f;
			int material_index = 0;
			bool texture_effect_enabled = false;
			float texture_effect_speed = 1.0f;
			float texture_effect_strength = 0.5f;
		};

		std::array<ObjectState, OBJECTS_COUNT> object_states{};
		int selected_object = 0;

		struct UniformResources {
			VkBuffer uniform_buffer = VK_NULL_HANDLE;
			VmaAllocation uniform_allocation = nullptr;
			VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
		};

		UniformResources scene_resources{};
		UniformResources model_resources{};

		struct TexturePushConstants {
			uint32_t effect_enabled;
			float time;
			float speed;
			float strength;
		};

		static_assert(sizeof(TexturePushConstants) == 16);

		struct PointLight {
			alignas(16) glm::vec4 position{0.0f, 2.0f, 2.0f, 1.0f};
			alignas(16) glm::vec4 color_intensity{1.0f, 1.0f, 1.0f, 4.0f}; // RGB + intensity
		};

		std::vector<PointLight> point_lights{PointLight{}};
		size_t point_light_capacity = 1;
		int selected_point_light = 0;

		struct SpotLight {
			alignas(16) glm::vec4 position{
				0.0f, 2.0f, 2.0f, 1.0f
			};

			alignas(16) glm::vec4 direction_inner_cos{
				0.0f, -1.0f, -1.0f,
				glm::cos(glm::radians(20.0f))
			};

			alignas(16) glm::vec4 color_intensity{
				1.0f, 1.0f, 1.0f, 4.0f
			};

			alignas(16) glm::vec4 outer_cos{
				glm::cos(glm::radians(30.0f)),
				0.0f, 0.0f, 0.0f
			};
		};

		std::vector<SpotLight> spot_lights{SpotLight{}};
		size_t spotlight_capacity = 1;
		int selected_spot_light = 0;

		struct TextureResources {
			VkImage image = VK_NULL_HANDLE;
			VmaAllocation allocation = nullptr;
			VkImageView image_view = VK_NULL_HANDLE;
			VkSampler sampler = VK_NULL_HANDLE;
		};

		struct MaterialResources {
			TextureResources albedo{};
			VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
			TextureResources specular{};
			TextureResources emissive{};
		};

		std::array<MaterialResources, MATERIALS_COUNT> materials{};
		TextureResources black_texture{};

		bool is_animate = false;

		int texture_filter = 1;       // 0 — nearest, 1 — linear
		int texture_address_mode = 0; // 0 — repeat, 1 — mirror, 2 — clamp
		bool samplers_dirty = false;

		double animation_phase = 0.0; // Фаза анимации в радианах
		float animation_speed = 1.0f; // радиан фазы в секунду
		float trajectory_size = 0.6f;

		int projection_mod = 1; // 1 - перспективная; 2 - ортографическая

	Mesh makeTorus(float R, float r, uint32_t rings, uint32_t sides) {
		Mesh mesh;
		for (uint32_t ring = 0; ring <= rings; ++ring) {
			float u = 2.0f * std::numbers::pi_v<float> * ring / rings;
			for (uint32_t side = 0; side <= sides; ++side) {
				float v = 2.0f * std::numbers::pi_v<float> * side / sides;

				float x = (R + r * std::cos(v)) * std::cos(u);
				float y = (R + r * std::cos(v)) * std::sin(u);
				float z = r * std::sin(v);

				float nx = std::cos(v) * std::cos(u);
				float ny = std::cos(v) * std::sin(u);
				float nz = std::sin(v);

				const float red   = 0.5f * (x / (R + r) + 1.0f);
				const float green = 0.5f * (y / (R + r) + 1.0f);
				const float blue  = 0.5f * (z / r + 1.0f);

				const float tex_u = static_cast<float>(ring) / rings;
				const float tex_v = static_cast<float>(side) / sides;

				mesh.vertices.push_back(
					{
					x, y, z,
					nx, ny, nz,
					red, green, blue,
					tex_u, tex_v
					}
				);

			}
		}

		for (uint32_t ring = 0; ring < rings; ++ring) {
			for (uint32_t side = 0; side < sides; ++side) {
				const uint32_t row_stride = sides + 1;

				const uint32_t a = ring * row_stride + side;
				const uint32_t b = (ring + 1) * row_stride + side;
				const uint32_t c = a + 1;
				const uint32_t d = b + 1;

				mesh.indices.insert(mesh.indices.end(), { a, c, b, c, d, b });
			}
		}

		return mesh;
	}

	Mesh makeSphere(uint32_t stacks, uint32_t slices) {
		Mesh mesh;
		for (uint32_t row = 0; row <= stacks; ++row) {
			 const float phi =
			 	std::numbers::pi_v<float> * row / stacks;
			
			for (uint32_t column = 0; column <= slices; ++column) {
				const float theta =
					2.0f * std::numbers::pi_v<float> * column / slices;
				
				const glm::vec3 n{
					std::sin(phi) * std::cos(theta),
					std::cos(phi),
					std::sin(phi) * std::sin(theta)
				};

				mesh.vertices.push_back(
					{
						n.x, n.y, n.z,
						n.x, n.y, n.z,
						1.0f, 1.0f, 1.0f
					}
				);
			}
		}

		const uint32_t row_width = slices + 1;

		for (uint32_t row = 0; row < stacks; ++row) {
			for (uint32_t column = 0; column < slices; ++column) {
				const uint32_t a = row * row_width + column;
				const uint32_t b = a + row_width;
				const uint32_t c = a + 1;
				const uint32_t d = b + 1;

				if (row != 0) {
					mesh.indices.insert(mesh.indices.end(), {a, c, b});
				}
				if (row + 1 != stacks) {
					mesh.indices.insert(mesh.indices.end(), {c, d, b});
				}
			}
		}
		return mesh;
	}

	Mesh makeConeLines(uint32_t segments) {
		Mesh mesh;

		mesh.vertices.push_back({
			0.0f, 0.0f, 0.0f,
			0.0f, 0.0f, 0.0f,
			1.0f, 1.0f, 1.0f
		});

		for (uint32_t i = 0; i < segments; ++i) {
			const float angle =
				2.0f * std::numbers::pi_v<float> * i / segments;

			mesh.vertices.push_back({
				std::cos(angle), std::sin(angle), 1.0f,
				0.0f, 0.0f, 0.0f,
				1.0f, 1.0f, 1.0f
			});
		}

		for (uint32_t i = 0; i < segments; ++i) {
			const uint32_t a = 1 + i;
			const uint32_t b = 1 + (i + 1) % segments;

			mesh.indices.insert(mesh.indices.end(), {
				a, b,
				0, a
			});
		}

		return mesh;
	}

	std::vector<uint32_t> readShaderFile(const std::string& path) {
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

	VkShaderModule createShaderModule(const std::string& path) {
		std::vector<uint32_t> shader_code = readShaderFile(path);
		const VkShaderModuleCreateInfo create_info = {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = shader_code.size() * sizeof(uint32_t),
			.pCode = shader_code.data()
		};

		VkShaderModule shader_module = VK_NULL_HANDLE;
		if (vkCreateShaderModule(
			graphics::internal::context.device,
			&create_info,
			nullptr,
			&shader_module
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create shader module: " + path);
		}
		return shader_module;
	}

	void createBuffer(
		VkDeviceSize bytes,
		VkBufferUsageFlags usage,
		VkBuffer& buffer,
		VmaAllocation& allocation,
		bool host_access = true
	) {
		if (bytes == 0) {
			throw std::invalid_argument("Buffer size must be greater than zero");
		}

		const VkBufferCreateInfo buffer_info = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = bytes,
			.usage = usage,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE
		};

		VmaAllocationCreateInfo allocation_info{};

		if (host_access) {
			allocation_info.flags =
				VMA_ALLOCATION_CREATE_MAPPED_BIT |
				VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
			allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
		} else {
			allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
			allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		}

		const VkResult result = vmaCreateBuffer(
			graphics::internal::context.allocator,
			&buffer_info,
			&allocation_info,
			&buffer,
			&allocation,
			nullptr
		);
		if (result != VK_SUCCESS) {
			throw std::runtime_error(
				"Failed to create buffer (bytes=" + std::to_string(bytes) +
				", usage=" + std::to_string(usage) +
				", VkResult=" + std::to_string(result) + ")"
			);
		}
	}

	void copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize bytes) {
		const auto& context = graphics::internal::context;

		VkCommandBuffer command_buffer = VK_NULL_HANDLE;

		const VkCommandBufferAllocateInfo allocate_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = upload_command_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1
		};

		vkAllocateCommandBuffers(
			context.device,
			&allocate_info,
			&command_buffer
		);

		const VkCommandBufferBeginInfo begin_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
		};

		vkBeginCommandBuffer(
			command_buffer,
			&begin_info
		);

		const VkBufferCopy region = {
			.srcOffset = 0,
			.dstOffset = 0,
			.size = bytes
		};

		vkCmdCopyBuffer(command_buffer, source, destination, 1, &region);

		const VkMemoryBarrier barrier = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask =
				VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
				VK_ACCESS_INDEX_READ_BIT
		};

		vkCmdPipelineBarrier(
			command_buffer,
			VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
			0,
			1, &barrier,
			0, nullptr,
			0, nullptr
		);

		if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
			throw std::runtime_error("Failed to end upload command buffer");
		}

		const VkSubmitInfo submit_info = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &command_buffer
		};

		if (vkQueueSubmit(
			context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to submit upload commands");
		}

		if (vkQueueWaitIdle(context.graphics_queue) != VK_SUCCESS) {
			throw std::runtime_error("Failed to wait for upload completion");
		}

		vkFreeCommandBuffers(
			context.device, upload_command_pool, 1, &command_buffer
		);
	}

	void copyBufferToImage(
		VkBuffer source,
		VkImage destination,
		uint32_t width,
		uint32_t height
	) {
		const auto& context = graphics::internal::context;

		VkCommandBuffer command_buffer = VK_NULL_HANDLE;

		const VkCommandBufferAllocateInfo allocate_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = upload_command_pool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 1
		};

		if (vkAllocateCommandBuffers(
			context.device,
			&allocate_info,
			&command_buffer
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to allocate upload command buffer");
		}

		const VkCommandBufferBeginInfo begin_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
			.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
		};

		if (vkBeginCommandBuffer(
			command_buffer,
			&begin_info
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to begin upload command buffer");
		}

		const VkImageMemoryBarrier image_barrier = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = 0,
			.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = destination,
			.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1
			}
		};

		VkBufferImageCopy region = {
			.bufferOffset = 0,
			.bufferRowLength = 0,
			.bufferImageHeight = 0,
			.imageSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = 0,
				.baseArrayLayer = 0,
				.layerCount = 1
			},
			.imageOffset = { 0, 0, 0 },
			.imageExtent = { width, height, 1 }
		};

		vkCmdPipelineBarrier(
			command_buffer,
			VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
			VK_PIPELINE_STAGE_TRANSFER_BIT,
			0,
			0, nullptr,
			0, nullptr,
			1, &image_barrier
		);

		vkCmdCopyBufferToImage(
			command_buffer,
			source,
			destination,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			1, &region
		);

		const VkImageMemoryBarrier transfer_to_sampled = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, // Ждём, когда закончится запись в память изображения
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			// В конце барьера должно быть готово чтение из шейдера
			.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, // в состояние, оптимальное для чтения/сэпмлирования
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			// из шейдера GPU
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = destination,
				.subresourceRange = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.baseMipLevel = 0,
				.levelCount = 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			}
		};

		vkCmdPipelineBarrier(
			command_buffer,
			VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
			0,
			0, nullptr,
			0, nullptr,
			1, &transfer_to_sampled
		);

		if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
			throw std::runtime_error("Failed to end upload command buffer");
		}

		const VkSubmitInfo submit_info = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &command_buffer
		};

		if (vkQueueSubmit(
			context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to submit upload commands");
		}

		if (vkQueueWaitIdle(context.graphics_queue) != VK_SUCCESS) {
			throw std::runtime_error("Failed to wait for upload completion");
		}

		vkFreeCommandBuffers(
			context.device, upload_command_pool, 1, &command_buffer
		);
	}

	void uploadMeshBuffer(
		const void* data,
		VkDeviceSize bytes,
		VkBufferUsageFlags usage,
		VkBuffer& buffer,
		VmaAllocation& allocation
	) {
		VkBuffer staging_buffer = VK_NULL_HANDLE;
		VmaAllocation staging_allocation = nullptr;

		createBuffer(
			bytes,
			VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			staging_buffer,
			staging_allocation
		);

		vmaCopyMemoryToAllocation(
			graphics::internal::context.allocator,
			data,
			staging_allocation,
			0,
			bytes
		);

		createBuffer(
			bytes,
			usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			buffer,
			allocation,
			false
		);

		copyBuffer(staging_buffer, buffer, bytes);

		vmaDestroyBuffer(
			graphics::internal::context.allocator,
			staging_buffer,
			staging_allocation
		);
	}

	void createImage(
		uint32_t width,
		uint32_t height,
		VkFormat format,
		TextureResources& resources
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
			graphics::internal::context.allocator,
			&image_info,
			&allocation_info,
			&resources.image,
			&resources.allocation,
			nullptr
		);

		if (result != VK_SUCCESS) {
			throw std::runtime_error("Failed to create image");
		}
	}

	void createImageView(TextureResources& resources, VkFormat format) {
		VkImageViewCreateInfo view_info = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = resources.image,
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
			graphics::internal::context.device,
			&view_info,
			nullptr,
			&resources.image_view
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create texture image view");
		};
	}

	void createSampler(
		TextureResources& resources,
		VkFilter filter = VK_FILTER_LINEAR,
		VkSamplerAddressMode address_mode = VK_SAMPLER_ADDRESS_MODE_REPEAT
	) {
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

		if (vkCreateSampler(
			graphics::internal::context.device,
			&sampler_info,
			nullptr,
			&resources.sampler
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create texture sampler");
		}
	}

	void recreateSampler(
		TextureResources& resources,
		VkFilter filter,
		VkSamplerAddressMode address_mode
	) {
		if (resources.image == VK_NULL_HANDLE) return;

		const VkSampler old_sampler = resources.sampler;
		createSampler(resources, filter, address_mode);

		vkDestroySampler(
			graphics::internal::context.device,
			old_sampler,
			nullptr
		);
	}

	void createTextureFromPixels(
		const void* pixels,
		uint32_t width,
		uint32_t height,
		VkFormat format,
		TextureResources& resources
	) {
		const VkDeviceSize bytes =
			static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;

		VkBuffer staging_buffer = VK_NULL_HANDLE;
		VmaAllocation staging_allocation = nullptr;

		createBuffer(
			bytes,
			VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			staging_buffer,
			staging_allocation
		);

		if (vmaCopyMemoryToAllocation(
			graphics::internal::context.allocator,
			pixels,
			staging_allocation,
			0,
			bytes
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to copy texture data to staging buffer");
		}

		createImage(
			width,
			height,
			format,
			resources
		);

		copyBufferToImage(
			staging_buffer,
			resources.image,
			static_cast<uint32_t>(width),
			static_cast<uint32_t>(height)
		);

		vmaDestroyBuffer(
			graphics::internal::context.allocator,
			staging_buffer,
			staging_allocation
		);

		createImageView(resources, format);
		createSampler(resources);

	}

	void textureLoading(
		const std::string& path,
		TextureResources& resources,
		VkFormat format = VK_FORMAT_R8G8B8A8_SRGB
	) {
		int width, height, channels;
		std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
			stbi_load(
				path.c_str(),
				&width, &height,
				&channels,
				STBI_rgb_alpha
			),
			stbi_image_free
		);
		if (!pixels) {
			throw std::runtime_error("Failed to load texture image: " + path);
		}

		createTextureFromPixels(
			pixels.get(),
			static_cast<uint32_t>(width),
			static_cast<uint32_t>(height),
			format,
			resources
		);
	}

	void generateMaterialMaps(
		const std::string& albedo_path,
		const std::string& specular_path,
		const std::string& emissive_path
	) {
		int width, height, channels;
		std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels_albedo(
			stbi_load(
				albedo_path.c_str(),
				&width, &height,
				&channels,
				STBI_rgb_alpha
			),
			stbi_image_free
		);

		if (!pixels_albedo) {
			throw std::runtime_error("Failed to load albedo texture: " + albedo_path);
		}

		const size_t pixel_count = static_cast<size_t>(width) * height;

		std::vector<uint8_t> specular_pixels(pixel_count * 4);
		std::vector<uint8_t> emissive_pixels(pixel_count * 4);

		for (int y = 0; y < height; ++y) {
			for (int x = 0; x < width; ++x) {
				const size_t p =
					4 * (static_cast<size_t>(y) * width + x);

				const glm::vec3 rgb{
					pixels_albedo.get()[p]     / 255.0f,
					pixels_albedo.get()[p + 1] / 255.0f,
					pixels_albedo.get()[p + 2] / 255.0f
				};

				const float brightness =
					0.2126f * rgb.r +
					0.7152f * rgb.g +
					0.0722f * rgb.b;

				const float mask = glm::smoothstep(0.10f, 0.45f, brightness);
				const uint8_t specular_value =
					static_cast<uint8_t>(mask * 255.0f + 0.5f);

				specular_pixels[p] = specular_value;
				specular_pixels[p + 1] = specular_value;
				specular_pixels[p + 2] = specular_value;
				specular_pixels[p + 3] = 255;

				const float u = (static_cast<float>(x) + 0.5f) / width;
				const float v = (static_cast<float>(y) + 0.5f) / height;

				const float noise = stb_perlin_noise3(
					u * 8.0f, v * 8.0f, 0.5f,
					8, 8, 0
				);

				const float fog =
					glm::smoothstep(0.55f, 0.75f, 0.5f + 0.5f * noise);

				const float stars =
					glm::smoothstep(0.60f, 0.90f, brightness);

				const glm::vec3 emission = glm::clamp(
					rgb * stars + glm::vec3(0.15f, 0.05f, 0.8f) * fog,
					glm::vec3(0.0f),
					glm::vec3(1.0f)
				);

				emissive_pixels[p] =
					static_cast<uint8_t>(emission.r * 255.0f + 0.5f);

				emissive_pixels[p + 1] =
					static_cast<uint8_t>(emission.g * 255.0f + 0.5f);

				emissive_pixels[p + 2] =
					static_cast<uint8_t>(emission.b * 255.0f + 0.5f);

				emissive_pixels[p + 3] = 255;
			}
		}

		const int result = stbi_write_png(
			specular_path.c_str(),
			width, height,
			4,
			specular_pixels.data(),
			width * 4
		);
		const int result_emissive = stbi_write_png(
			emissive_path.c_str(),
			width, height,
			4,
			emissive_pixels.data(),
			width * 4
		);

		if (result == 0 || result_emissive == 0) {
			throw std::runtime_error("Failed to write specular or emissive texture");
		}
	}

	void createUniformBuffer(UniformResources& resources, VkDeviceSize bytes) {
		createBuffer(
			bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			resources.uniform_buffer, resources.uniform_allocation
		);
	}

	void createPointLightBuffer(VkDeviceSize bytes) {
		createBuffer(
			bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			point_light_buffer, point_light_allocation
		);
	}

	void createSpotLightBuffer(VkDeviceSize bytes) {
		createBuffer(
			bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			spot_light_buffer, spot_light_allocation
		);
	}

	void createMeshBuffers(
		const Mesh& mesh,
		MeshResources& resources
	) {
		const VkDeviceSize vertex_bytes = mesh.vertices.size() * sizeof(Vertex);
		const VkDeviceSize index_bytes = mesh.indices.size() * sizeof(uint32_t);

		uploadMeshBuffer(
			mesh.vertices.data(), vertex_bytes,
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
			resources.vertex_buffer, resources.vertex_allocation
		);

		uploadMeshBuffer(
			mesh.indices.data(), index_bytes,
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			resources.index_buffer, resources.index_allocation
		);

		resources.index_count = static_cast<uint32_t>(mesh.indices.size());
	}

	void destroyMeshBuffers(MeshResources& resources) {
		auto& allocator = graphics::internal::context.allocator;

		vmaDestroyBuffer(
			allocator, resources.vertex_buffer, resources.vertex_allocation
		);
		vmaDestroyBuffer(
			allocator, resources.index_buffer, resources.index_allocation
		);

		resources = {};
	}

	void updateUniformBuffer(
		const void* data,
		VkDeviceSize uniform_bytes,
		UniformResources& object,
		VkDeviceSize offset = 0
	) {
		if (vmaCopyMemoryToAllocation(
			graphics::internal::context.allocator,
			data,
			object.uniform_allocation,
			offset,
			uniform_bytes
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to update uniform buffer");
		}
	}

	void destroyUniformBuffer(UniformResources& object) {
		vmaDestroyBuffer(
			graphics::internal::context.allocator,
			object.uniform_buffer,
			object.uniform_allocation
		);
	}

	void destroyTexture(TextureResources& resources) {
		const auto& context = graphics::internal::context;
		vkDestroySampler(context.device, resources.sampler, nullptr);
		vkDestroyImageView(context.device, resources.image_view, nullptr);
		vmaDestroyImage(
			context.allocator,
			resources.image,
			resources.allocation
		);
		resources = {};
	}

	VkDescriptorSetLayout createDescriptorSetLayout(
		const VkDescriptorSetLayoutBinding* bindings,
		uint32_t binding_count
	) {
		const VkDescriptorSetLayoutCreateInfo layout_info = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = binding_count,
			.pBindings = bindings
		};

		VkDescriptorSetLayout result_layout = VK_NULL_HANDLE;

		if (vkCreateDescriptorSetLayout(
			graphics::internal::context.device,
			&layout_info,
			nullptr,
			&result_layout
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create descriptor set layout");
		}
		return result_layout;
	}

	VkDescriptorPool createDescriptorPool() {
		const VkDescriptorPoolSize pool_sizes[] = {
			{
				.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
				.descriptorCount = OBJECTS_COUNT + SCENE_COUNT
			},
			{
				.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
				.descriptorCount = 2 * SCENE_COUNT
			},
			{
				.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.descriptorCount = MATERIALS_COUNT
			},
			{
				.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.descriptorCount = 3 * MATERIALS_COUNT
			}
		};

		const VkDescriptorPoolCreateInfo pool_info = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = SCENE_COUNT + MATERIALS_COUNT,
			.poolSizeCount = static_cast<uint32_t>(std::size(pool_sizes)),
			.pPoolSizes = pool_sizes,
		};

		VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;

		if (vkCreateDescriptorPool(
			graphics::internal::context.device,
			&pool_info,
			nullptr,
			&descriptor_pool
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create descriptor pool");
		}
		return descriptor_pool;
	}

	void createUploadCommandPool() {
		const auto& context = graphics::internal::context;

		const VkCommandPoolCreateInfo pool_info = {
			.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
			.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
			.queueFamilyIndex = context.graphics_queue_index
		};

		if (vkCreateCommandPool(
			context.device,
			&pool_info,
			nullptr,
			&upload_command_pool
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create upload command pool");
		}
	}

	VkDescriptorSet allocateDescriptorSet(VkDescriptorSetLayout layout) {
		const VkDescriptorSetAllocateInfo allocate_info = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = descriptor_pool,
			.descriptorSetCount = 1,
			.pSetLayouts = &layout
		};

		VkDescriptorSet result_set = VK_NULL_HANDLE;
		if (vkAllocateDescriptorSets(
			graphics::internal::context.device,
			&allocate_info,
			&result_set
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to allocate descriptor set");
		}
		return result_set;
	}

	void writeUniformBufferDescriptor(
		VkDescriptorSet descriptor_set,
		const UniformResources& resources,
		VkDeviceSize uniform_bytes,
		VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
	){
		const VkDescriptorBufferInfo buffer_info = {
			.buffer = resources.uniform_buffer,
			.offset = 0,
			.range = uniform_bytes
		};

		const VkWriteDescriptorSet descriptor_write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = descriptor_type,
			.pBufferInfo = &buffer_info
		};

		vkUpdateDescriptorSets(
			graphics::internal::context.device,
			1, &descriptor_write,
			0, nullptr
		);
	}

	void writeModelUniformDescriptors() {
		for (const auto& material : materials) {
			writeUniformBufferDescriptor(
				material.descriptor_set,
				model_resources,
				sizeof(ModelUniforms),
				VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
			);
		}
	}

	void writeTextureDescriptor(
		VkDescriptorSet descriptor_set,
		uint32_t binding,
		const TextureResources& resources
	) {
		const VkDescriptorImageInfo image_info = {
			.sampler = resources.sampler,
			.imageView = resources.image_view,
			.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
		};

		const VkWriteDescriptorSet descriptor_write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = binding,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image_info
		};

		vkUpdateDescriptorSets(
			graphics::internal::context.device,
			1, &descriptor_write,
			0, nullptr
		);
	}

	void writeMaterialTextureDescriptors() {
		for (const auto& material : materials) {
			writeTextureDescriptor(material.descriptor_set, 1, material.albedo);

			const auto& specular_texture =
				material.specular.image != VK_NULL_HANDLE
					? material.specular : black_texture;

			const auto& emissive_texture =
				material.emissive.image != VK_NULL_HANDLE
					? material.emissive : black_texture;

			writeTextureDescriptor(material.descriptor_set, 2, specular_texture);
			writeTextureDescriptor(material.descriptor_set, 3, emissive_texture);
		}
	}

	void writePointLightDescriptor(VkDeviceSize light_bytes) {
		const VkDescriptorBufferInfo buffer_info = {
			.buffer = point_light_buffer,
			.offset = 0,
			.range = light_bytes
		};

		const VkWriteDescriptorSet descriptor_write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_resources.descriptor_set,
			.dstBinding = 1,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &buffer_info
		};

		vkUpdateDescriptorSets(
			graphics::internal::context.device,
			1, &descriptor_write,
			0, nullptr
		);
	}

	void writeSpotLightDescriptor(VkDeviceSize light_bytes) {
		const VkDescriptorBufferInfo buffer_info = {
			.buffer = spot_light_buffer,
			.offset = 0,
			.range = light_bytes
		};

		const VkWriteDescriptorSet descriptor_write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_resources.descriptor_set,
			.dstBinding = 2,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &buffer_info
		};

		vkUpdateDescriptorSets(
			graphics::internal::context.device,
			1, &descriptor_write,
			0, nullptr
		);
	}

	void ensurePointLightCapacity() {
		if (point_lights.size() <= point_light_capacity) return;

		size_t new_capacity = point_lights.size() * 2;

		VkDeviceSize new_bytes = sizeof(PointLight) * new_capacity;

		VkBuffer new_buffer = VK_NULL_HANDLE;
		VmaAllocation new_allocation = nullptr;

		createBuffer(
			new_bytes,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			new_buffer,
			new_allocation
		);

		const VkBuffer old_buffer = point_light_buffer;
		const VmaAllocation old_allocation = point_light_allocation;

		point_light_buffer = new_buffer;
		point_light_allocation = new_allocation;

		writePointLightDescriptor(new_bytes);

		vmaDestroyBuffer(
			graphics::internal::context.allocator,
			old_buffer,
			old_allocation
		);

		point_light_capacity = new_capacity;
	}

	void ensureSpotLightCapacity() {
		if (spot_lights.size() <= spotlight_capacity) return;

		size_t new_capacity = spot_lights.size() * 2;

		VkDeviceSize new_bytes = sizeof(SpotLight) * new_capacity;

		VkBuffer new_buffer = VK_NULL_HANDLE;
		VmaAllocation new_allocation = nullptr;

		createBuffer(
			new_bytes,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			new_buffer,
			new_allocation
		);

		const VkBuffer old_buffer = spot_light_buffer;
		const VmaAllocation old_allocation = spot_light_allocation;

		spot_light_buffer = new_buffer;
		spot_light_allocation = new_allocation;

		writeSpotLightDescriptor(new_bytes);

		vmaDestroyBuffer(
			graphics::internal::context.allocator,
			old_buffer,
			old_allocation
		);

		spotlight_capacity = new_capacity;
	}

	void ensureModelUniformCapacity() {
		const size_t required_count =
			OBJECTS_COUNT + point_lights.size() + 2 * spot_lights.size();

		if (required_count <= model_uniform_capacity) return;

		const size_t new_capacity = required_count * 2;

		VkDeviceSize new_bytes = model_uniform_stride * new_capacity;

		VkBuffer new_buffer = VK_NULL_HANDLE;
		VmaAllocation new_allocation = nullptr;

		const VkBuffer old_buffer = model_resources.uniform_buffer;
		const VmaAllocation old_allocation = model_resources.uniform_allocation;

		createBuffer(
			new_bytes,
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			new_buffer,
			new_allocation
		);

		model_resources.uniform_buffer = new_buffer;
		model_resources.uniform_allocation = new_allocation;

		writeModelUniformDescriptors();

		vmaDestroyBuffer(
			graphics::internal::context.allocator,
			old_buffer,
			old_allocation
		);

		model_uniform_capacity = new_capacity;
	}

	VkPipelineLayout createPipelineLayout() {
		
		VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

		const VkDescriptorSetLayout layouts[] = {
			scene_set_layout,
			model_set_layout
		};

		const VkPushConstantRange push_constant_range = {
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
			.offset = 0,
			.size = sizeof(TexturePushConstants)
		};

		const VkPipelineLayoutCreateInfo pipeline_layout_info = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = static_cast<uint32_t>(std::size(layouts)),
			.pSetLayouts = layouts,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_constant_range
		};

		if (vkCreatePipelineLayout(
			graphics::internal::context.device,
			&pipeline_layout_info,
			nullptr,
			&pipeline_layout
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to create pipeline layout");
		}
		return pipeline_layout;
	}

	VkPipelineLayout createMarkerPipelineLayout() {

		// const VkPipelineLayoutCreateInfo create_info = {
		// 	.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		// 	.setLayoutCount = 1,
		// 	.pSetLayouts = &scene_set_layout,
		// 	.pushConstantRangeCount = 1,
		// 	.pPushConstantRanges = &push_range
		// };

		// VkPipelineLayout result = VK_NULL_HANDLE;

		// if (vkCreatePipelineLayout(
		// 	graphics::internal::context.device,
		// 	&create_info,
		// 	nullptr,
		// 	&result
		// ) != VK_SUCCESS) {
		// 	throw std::runtime_error(
		// 		"Failed to create marker pipeline layout"
		// 	);
		// }

		// return result;
		return createPipelineLayout();
	}

	VkVertexInputBindingDescription makeVertexBindingDescription() {
		const VkVertexInputBindingDescription binding = {
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX
		};
		return binding;
	}

	std::array<VkVertexInputAttributeDescription, 3> makeVertexPositionAttributeDescriptions() {
		return {
			VkVertexInputAttributeDescription{
				.location = 0,
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, x)
			},
			VkVertexInputAttributeDescription{
				.location = 1,
				.binding = 0,
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, nx)
			},
			VkVertexInputAttributeDescription{
				.location = 2,
				.binding = 0,
				.format = VK_FORMAT_R32G32_SFLOAT,
				.offset = offsetof(Vertex, tex_u)
			}
		};
	}

	VkPipelineInputAssemblyStateCreateInfo makeInputAssemblyState(
		VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
	) {
		const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
			.topology = topology,
			.primitiveRestartEnable = VK_FALSE
		};
		return input_assembly;
	}

	VkPipelineViewportStateCreateInfo makeViewportState() {
		const VkPipelineViewportStateCreateInfo viewport_state = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
			.viewportCount = 1,
			.scissorCount = 1
		};
		return viewport_state;
	}

	VkPipelineRasterizationStateCreateInfo makeRasterizationState() {
		const VkPipelineRasterizationStateCreateInfo rasterizer = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
			.rasterizerDiscardEnable = VK_FALSE,
			.polygonMode = VK_POLYGON_MODE_FILL,
			.cullMode = VK_CULL_MODE_NONE,
			.frontFace = VK_FRONT_FACE_CLOCKWISE,
			.lineWidth = 1.0f
		};
		return rasterizer;
	}

	VkPipelineMultisampleStateCreateInfo makeMultisampleState() {
		const VkPipelineMultisampleStateCreateInfo multisampling = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
			.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		};
		return multisampling;
	}

	VkPipelineDepthStencilStateCreateInfo makeDepthStencilState() {
		const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
			.depthTestEnable = VK_TRUE,
			.depthWriteEnable = VK_TRUE,
			.depthCompareOp = VK_COMPARE_OP_LESS,
		};
		return depth_stencil;
	}

	VkPipelineColorBlendAttachmentState makeColorBlendAttachmentState() {
		const VkPipelineColorBlendAttachmentState color_attachment = {
			.blendEnable = VK_FALSE,
			.colorWriteMask = 
							VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
							VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
		};
		return color_attachment;
	}

	VkPipeline createGraphicsPipeline(
		VkPipelineLayout pipeline_layout,
		const std::string& vertex_path,
		const std::string& fragment_path,
		bool position_only = false,
		VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
	) {

		VkPipeline result_pipeline = VK_NULL_HANDLE;

		VkShaderModule vert_module = VK_NULL_HANDLE;

		VkShaderModule frag_module = VK_NULL_HANDLE;

		try {
			vert_module = createShaderModule(vertex_path);

			frag_module = createShaderModule(fragment_path);

			const VkPipelineShaderStageCreateInfo stages[] = {
			{
					.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
					.stage = VK_SHADER_STAGE_VERTEX_BIT,
					.module = vert_module,
					.pName = "main",
				},
			{
					.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
					.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
					.module = frag_module,
					.pName = "main",
				}
			};

			const VkVertexInputBindingDescription binding = makeVertexBindingDescription();

			const auto attributes = makeVertexPositionAttributeDescriptions();

			const VkPipelineVertexInputStateCreateInfo vertex_input = {
				.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
				.vertexBindingDescriptionCount = 1,
				.pVertexBindingDescriptions = &binding,
				.vertexAttributeDescriptionCount = 
					position_only ? 1u : static_cast<uint32_t>(attributes.size()),
				.pVertexAttributeDescriptions = attributes.data(),
			};

			const VkPipelineInputAssemblyStateCreateInfo input_assembly = makeInputAssemblyState(topology);

			const VkPipelineViewportStateCreateInfo viewport_state = makeViewportState();

			const VkDynamicState dynamic_states[] = {
				VK_DYNAMIC_STATE_VIEWPORT,
				VK_DYNAMIC_STATE_SCISSOR,
			};

			const VkPipelineDynamicStateCreateInfo dynamic_state = {
				.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
				.dynamicStateCount = 2,
				.pDynamicStates = dynamic_states
			};

			const VkPipelineRasterizationStateCreateInfo rasterizer = makeRasterizationState();

			const VkPipelineMultisampleStateCreateInfo multisampling = makeMultisampleState();

			const VkPipelineDepthStencilStateCreateInfo depth_stencil = makeDepthStencilState();

			const VkPipelineColorBlendAttachmentState color_attachment = makeColorBlendAttachmentState();

			const VkPipelineColorBlendStateCreateInfo color_blending = {
				.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
				.attachmentCount = 1,
				.pAttachments = &color_attachment
			};

			const VkGraphicsPipelineCreateInfo pipeline_info = {
				.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
				.stageCount = 2,
				.pStages = stages,
				.pVertexInputState = &vertex_input,
				.pInputAssemblyState = &input_assembly,
				.pViewportState = &viewport_state,
				.pRasterizationState = &rasterizer,
				.pMultisampleState = &multisampling,
				.pDepthStencilState = &depth_stencil,
				.pColorBlendState = &color_blending,
				.pDynamicState = &dynamic_state,
				.layout = pipeline_layout,
				.renderPass = graphics::internal::context.render_pass,
				.subpass = 0,
			};

			if (vkCreateGraphicsPipelines(
				graphics::internal::context.device,
				VK_NULL_HANDLE, 1,
				&pipeline_info,
				nullptr,
				&result_pipeline
			) != VK_SUCCESS) {
				throw std::runtime_error("Failed to create graphics pipeline");
			}
		} catch (const std::exception& e) {
			vkDestroyShaderModule(graphics::internal::context.device, vert_module, nullptr);
			vkDestroyShaderModule(graphics::internal::context.device, frag_module, nullptr);
			vkDestroyPipeline(graphics::internal::context.device, result_pipeline, nullptr);
			throw;
		}

		vkDestroyShaderModule(graphics::internal::context.device, vert_module, nullptr);
		vkDestroyShaderModule(graphics::internal::context.device, frag_module, nullptr);
		return result_pipeline;
	}

	glm::mat4 makeViewMatrix() {
		// Переводим мировые координаты в систему текущей камеры.
		const auto view_matrix = glm::lookAtRH(
			camera_position, // положение камеры
			camera_position + camera_forward, // точка, на которую смотрим
			glm::vec3(0.0f, 1.0f, 0.0f)  // направление вверх
		);
		return view_matrix;
	}

	glm::mat4 makeProjectionMatrix(float aspect, int mode) {
		glm::mat4 result(1.0f);
		const auto fov = glm::radians(camera_fov_degrees);
		// RH означает выбранную нами правую систему координат
		// ZO — глубина NDC после деления на W в диапазоне [0, 1].
		switch(mode) {
			case 1 :
				result = glm::perspectiveRH_ZO(
					fov, // полный вертикальный угол обзора перспективной камеры
					aspect, // ширина изображения, делённая на высоту (соотношение сторон)
					// расстояния до ближней и дальней плоскостей отсечения, измеренные вдоль направления взгляда.
					0.1f,
					100.0f
				);
				break;
			case 2 :
				const float half_height = 1.8f; // задаёт ортографическую область высотой 3.6 единицы.
				// Ширину согласуем с пропорциями окна.
				const float half_width = half_height * aspect;

				result = glm::orthoRH_ZO(
					-half_width, half_width,
					-half_height, half_height,
					0.1f, 100.0f
				);
				break;
		}
		result[1][1] *= -1; // Согласуем направление Y проекции с viewport Vulkan положительной высоты.
		return result;
	}

	glm::vec3 makeAnimationOffset(float phase, float size) {
		const float envelope = 0.5f * (1.0f - glm::cos(phase));
    	const float max_amplitude = 0.6f * size;
		auto animation_offset = glm::vec3(
			size * glm::sin(phase),
			max_amplitude * envelope * glm::sin(4.0f * phase),
			0.15f * size * glm::sin(2.0f * phase)
    	);
		return animation_offset;
	}

	glm::mat4 makeModelMatrix(const ObjectState& state) {

		const glm::mat4 transformation = glm::translate(
			glm::mat4(1.0f),
			state.position
		);

		const glm::mat4 rotation_x = glm::rotate(
			glm::mat4(1.0f),
			glm::radians(state.rotation_x_degrees),
			glm::vec3(1.0f, 0.0f, 0.0f)
		);

		const glm::mat4 rotation_y = glm::rotate(
			glm::mat4(1.0f),
			glm::radians(state.rotation_y_degrees),
			glm::vec3(0.0f, 1.0f, 0.0f)
		);

		const glm::mat4 scaling = glm::scale(
			glm::mat4(1.0f),
			state.scale
		);

		return transformation * rotation_x * rotation_y * scaling;
	}

	void animateFigure(double time, ObjectState& state) {
		static double previous_time = time;
		auto& object_position = state.position;
		auto& rotation_x_degrees = state.rotation_x_degrees;

		const double delta_time = time - previous_time;
		previous_time = time;

		if (is_animate) {
			const float previous_phase = static_cast<float>(animation_phase);
			const double phase_step = animation_speed * delta_time;
			animation_phase += phase_step;
			const float phase = static_cast<float>(animation_phase);

			// Прибавляем только перемещение за этот кадр.
			object_position += makeAnimationOffset(phase, trajectory_size)
			                 - makeAnimationOffset(previous_phase, trajectory_size);
			rotation_x_degrees += glm::degrees(0.5f * static_cast<float>(phase_step));
			// Один оборот не меняет ориентацию; сохраняем угол в диапазоне ползунка.
			rotation_x_degrees = std::remainder(rotation_x_degrees, 360.0f);
		}
	}

	void drawLightMarker(
		VkCommandBuffer command_buffer,
		size_t uniform_index
	) {
		const uint32_t dynamic_offset = static_cast<uint32_t>(uniform_index * model_uniform_stride);

		// const MarkerPushConstants data = {
		// 	.model =
		// 		glm::translate(glm::mat4(1.0f), glm::vec3(position)) *
		// 		glm::scale(glm::mat4(1.0f), glm::vec3(0.08f)),
		// 	.color = glm::vec4(glm::vec3(color_intensity), 1.0f)
		// };

		// vkCmdPushConstants(
		// 	command_buffer,
		// 	marker_pipeline_layout,
		// 	VK_SHADER_STAGE_VERTEX_BIT,
		// 	0,
		// 	sizeof(data),
		// 	&data
		// );

		vkCmdBindDescriptorSets(
			command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			marker_pipeline_layout,
			1, 1, &materials[0].descriptor_set,
			1, &dynamic_offset
		);

		vkCmdDrawIndexed(
			command_buffer, sphere_mesh.index_count,
			1, 0, 0, 0
		);
	}

	void drawLightMarkers(VkCommandBuffer command_buffer) {
		if (!show_light_markers) return;
		vkCmdBindPipeline(
			command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			marker_pipeline
		);

		const VkDeviceSize offset = 0;

		vkCmdBindVertexBuffers(
			command_buffer, 0, 1,
			&sphere_mesh.vertex_buffer, &offset
		);

		vkCmdBindIndexBuffer(
			command_buffer,
			sphere_mesh.index_buffer,
			0,
			VK_INDEX_TYPE_UINT32
		);

		vkCmdBindDescriptorSets(
			command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			marker_pipeline_layout,
			0, 1, &scene_resources.descriptor_set,
			0, nullptr
		);

		for (size_t i = 0; i < point_lights.size(); ++i) {
			drawLightMarker(
				command_buffer, OBJECTS_COUNT + i
			);
		}

		for (size_t i = 0; i < spot_lights.size(); ++i) {
			drawLightMarker(
				command_buffer, OBJECTS_COUNT + point_lights.size() + i
			);
		}
	}

	glm::mat4 makeSpotConeModel(const SpotLight& light) {
		const glm::vec3 D =
			glm::normalize(glm::vec3(light.direction_inner_cos));

		const glm::vec3 reference_up =
			std::abs(D.y) > 0.99f
				? glm::vec3(0.0f, 0.0f, 1.0f)
				: glm::vec3(0.0f, 1.0f, 0.0f);

		const glm::vec3 R =
			glm::normalize(glm::cross(reference_up, D));

		const glm::vec3 U = glm::cross(D, R);

		glm::mat4 rotation(1.0f);
		rotation[0] = glm::vec4(R, 0.0f);
		rotation[1] = glm::vec4(U, 0.0f);
		rotation[2] = glm::vec4(D, 0.0f);

		const float height = 1.5f;

		const float outer_angle = glm::acos(
			glm::clamp(light.outer_cos.x, -1.0f, 1.0f)
		);

		const float radius = height * glm::tan(outer_angle);

		return
			glm::translate(glm::mat4(1.0f), glm::vec3(light.position)) *
			rotation *
			glm::scale(
				glm::mat4(1.0f),
				glm::vec3(radius, radius, height)
			);
	}

	void updateMarkerUniforms(){
		for (size_t i = 0; i < point_lights.size(); ++i) {
			const auto& light = point_lights[i];

			const ModelUniforms data = {
				.model =
					glm::translate(glm::mat4(1.0f), glm::vec3(light.position)) *
					glm::scale(glm::mat4(1.0f), glm::vec3(0.08f)),
				.color = glm::vec4(glm::vec3(light.color_intensity), 1.0f),
				.specular_shininess = glm::vec4(0.0f)
			};

			const size_t uniform_index = OBJECTS_COUNT + i;

			updateUniformBuffer(
				&data, sizeof(data), model_resources,
				uniform_index * model_uniform_stride
			);
		}

		for (size_t i = 0; i < spot_lights.size(); ++i) {
			const auto& light = spot_lights[i];

			const ModelUniforms data = {
				.model =
					glm::translate(glm::mat4(1.0f), glm::vec3(light.position)) *
					glm::scale(glm::mat4(1.0f), glm::vec3(0.08f)),
				.color = glm::vec4(glm::vec3(light.color_intensity), 1.0f),
				.specular_shininess = glm::vec4(0.0f)
			};

			const size_t uniform_index = OBJECTS_COUNT + point_lights.size() + i;

			updateUniformBuffer(
				&data, sizeof(data), model_resources,
				uniform_index * model_uniform_stride
			);
		}

		for (size_t i = 0; i < spot_lights.size(); ++i) {
			const auto& light = spot_lights[i];

			const glm::vec3 direction = glm::vec3(light.direction_inner_cos);
			if (glm::dot(direction, direction) < 0.000001f) continue;

			const ModelUniforms data = {
				.model = makeSpotConeModel(light),
				.color = glm::vec4(1.0f),
				.specular_shininess = glm::vec4(0.0f)
			};

			const size_t uniform_index = OBJECTS_COUNT + point_lights.size() + spot_lights.size() + i;

			updateUniformBuffer(
				&data, sizeof(data), model_resources,
				uniform_index * model_uniform_stride
			);
		}
	}

	void drawSpotLightCones(VkCommandBuffer command_buffer) {
		if (!show_light_markers) return;

		vkCmdBindPipeline(
			command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			cone_pipeline
		);

		const VkDeviceSize offset = 0;

		vkCmdBindVertexBuffers(
			command_buffer, 0, 1,
			&cone_mesh.vertex_buffer, &offset
		);

		vkCmdBindIndexBuffer(
			command_buffer,
			cone_mesh.index_buffer,
			0,
			VK_INDEX_TYPE_UINT32
		);

		vkCmdBindDescriptorSets(
			command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			marker_pipeline_layout,
			0, 1, &scene_resources.descriptor_set,
			0, nullptr
		);

		for (size_t i = 0; i < spot_lights.size(); ++i) {
			const auto& light = spot_lights[i];
			const glm::vec3 direction =
				glm::vec3(light.direction_inner_cos);

			if (glm::dot(direction, direction) < 0.000001f) continue;
			const size_t uniform_index = OBJECTS_COUNT + point_lights.size() + spot_lights.size() + i;

			const uint32_t dynamic_offset =
				static_cast<uint32_t>(uniform_index * model_uniform_stride);

			// const MarkerPushConstants data = {
			// 	.model = makeSpotConeModel(light),
			// 	.color = glm::vec4(1.0f)
			// };

			// vkCmdPushConstants(
			// 	command_buffer,
			// 	marker_pipeline_layout,
			// 	VK_SHADER_STAGE_VERTEX_BIT,
			// 	0,
			// 	sizeof(data),
			// 	&data
			// );

			vkCmdBindDescriptorSets(
				command_buffer,
				VK_PIPELINE_BIND_POINT_GRAPHICS,
				marker_pipeline_layout,
				1, 1, &materials[0].descriptor_set,
				1, &dynamic_offset
			);

			vkCmdDrawIndexed(
				command_buffer,
				cone_mesh.index_count,
				1, 0, 0, 0
			);
		}
	}

}

bool initialize() {
	VkPhysicalDeviceProperties device_properties;
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &device_properties);

	std::cout << "Using Vulkan device: " << device_properties.deviceName << "\n" << "Min uniform buffer offset alignment: "
	<< device_properties.limits.minUniformBufferOffsetAlignment << " Sizeof ModelUniforms: " << sizeof(ModelUniforms) << std::endl;

	VkDeviceSize alignment = device_properties.limits.minUniformBufferOffsetAlignment;
	model_uniform_stride = (sizeof(ModelUniforms) + alignment - 1) / alignment * alignment;

	const Mesh tour = makeTorus(0.8f, 0.35f, 128, 64);
	const Mesh sphere = makeSphere(12, 24);
	const Mesh cone = makeConeLines(24);

	createUploadCommandPool();

	generateMaterialMaps(
		"textures/space.png",
		"textures/space_specular.png",
		"textures/space_emissive.png"
	);

	textureLoading(
		"textures/space_specular.png",
		materials[0].specular,
		VK_FORMAT_R8G8B8A8_UNORM
	);

	textureLoading(
		"textures/space_emissive.png",
		materials[0].emissive
	);

	const std::array<uint8_t, 4> black_pixel{0, 0, 0, 255};

	createTextureFromPixels(
		black_pixel.data(),
		1, 1,
		VK_FORMAT_R8G8B8A8_UNORM,
		black_texture
	);

	textureLoading("textures/space.png", materials[0].albedo);
	textureLoading("textures/milkyWay.png", materials[1].albedo);

	createMeshBuffers(tour, torus_mesh);
	createMeshBuffers(sphere, sphere_mesh);
	createMeshBuffers(cone, cone_mesh);

	std::cout << "Vertices: " << tour.vertices.size() << std::endl;
	std::cout << "Indices: " << tour.indices.size() << std::endl;
	std::cout << "Index Count: " << torus_mesh.index_count << std::endl;

	object_states[1].position = glm::vec3(1.6f, 0.0f, 0.0f);
	object_states[1].rotation_x_degrees = 0.0f;
	object_states[1].scale = glm::vec3(0.45f);
	object_states[1].color = glm::vec3(0.5f, 0.8f, 1.0f);

	const VkDescriptorSetLayoutBinding uniform_binding = {
		.binding = 0, // шейдер будет обращаться к записи 0
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1, // в записи один дескриптор буфера
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, // UBO читают обе стадии шейдера
		.pImmutableSamplers = nullptr // не используем сэмплеры
	};

	const VkDescriptorSetLayoutBinding point_light_storage_binding = {
        .binding = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .pImmutableSamplers = nullptr
	};

	const VkDescriptorSetLayoutBinding spotlight_storage_binding = {
		.binding = 2,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.pImmutableSamplers = nullptr
	};

	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		uniform_binding,
		point_light_storage_binding,
		spotlight_storage_binding
	};	


	scene_set_layout = createDescriptorSetLayout(
		scene_bindings,
		static_cast<uint32_t>(std::size(scene_bindings))
	);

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

	const VkDescriptorSetLayoutBinding model_bindings[] = {
		model_binding,
		texture_binding,
		specular_binding,
		emissive_binding
	};

	model_set_layout = createDescriptorSetLayout(
		model_bindings,
		static_cast<uint32_t>(std::size(model_bindings))
	);

	descriptor_pool = createDescriptorPool();
	createUniformBuffer(scene_resources, sizeof(SceneUniforms));

	scene_resources.descriptor_set = allocateDescriptorSet(scene_set_layout);

	writeUniformBufferDescriptor(
		scene_resources.descriptor_set,
		scene_resources,
		sizeof(SceneUniforms)
	);

	createUniformBuffer(
		model_resources,
		model_uniform_stride * model_uniform_capacity
	);

	for (auto& material : materials) {
		material.descriptor_set = allocateDescriptorSet(model_set_layout);
	}

	writeMaterialTextureDescriptors();
	writeModelUniformDescriptors();

	writeModelUniformDescriptors();

	point_light_capacity = point_lights.empty() ? 1 : point_lights.size();

	const VkDeviceSize point_light_bytes = sizeof(PointLight) * point_light_capacity;
	createPointLightBuffer(point_light_bytes);
	writePointLightDescriptor(point_light_bytes);

	spotlight_capacity = spot_lights.empty() ? 1 : spot_lights.size();
	const VkDeviceSize spot_light_bytes = sizeof(SpotLight) * spotlight_capacity;

	createSpotLightBuffer(spot_light_bytes);
	writeSpotLightDescriptor(spot_light_bytes);

	pipeline_layout = createPipelineLayout();
	pipeline =createGraphicsPipeline(
		pipeline_layout,
		"shaders/triangle.vert.spv",
		"shaders/triangle.frag.spv"
	);
	marker_pipeline_layout = createMarkerPipelineLayout();
	marker_pipeline = createGraphicsPipeline(
		marker_pipeline_layout,
		"shaders/marker.vert.spv",
		"shaders/marker.frag.spv",
		true
	);
	cone_pipeline = createGraphicsPipeline(
		marker_pipeline_layout,
		"shaders/marker.vert.spv",
		"shaders/marker.frag.spv",
		true,
		VK_PRIMITIVE_TOPOLOGY_LINE_LIST
	);

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);
	destroyMeshBuffers(torus_mesh);
	destroyMeshBuffers(sphere_mesh);
	destroyMeshBuffers(cone_mesh);
	for (auto& material : materials) {
		destroyTexture(material.albedo);
		if (material.specular.image != VK_NULL_HANDLE) {
			destroyTexture(material.specular);
		}
		if (material.emissive.image != VK_NULL_HANDLE) {
			destroyTexture(material.emissive);
		}
	}
	destroyTexture(black_texture);
	vmaDestroyBuffer(context.allocator, point_light_buffer, point_light_allocation);
	vmaDestroyBuffer(context.allocator, spot_light_buffer, spot_light_allocation);
	destroyUniformBuffer(scene_resources);
	destroyUniformBuffer(model_resources);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipeline(context.device, marker_pipeline, nullptr);
	vkDestroyPipeline(context.device, cone_pipeline, nullptr);
	vkDestroyPipelineLayout(
		context.device, pipeline_layout, nullptr
	);
	vkDestroyPipelineLayout(
    	context.device, marker_pipeline_layout, nullptr
	);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyCommandPool(context.device, upload_command_pool, nullptr);
}

namespace {

	void drawCameraControls() {
		ImGui::RadioButton("Perspective", &projection_mod, 1);
		ImGui::SameLine();
		ImGui::RadioButton("Orthographic", &projection_mod, 2);
		ImGui::SliderFloat(
			"Camera FOV", &camera_fov_degrees,
			1.0f, 179.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::DragFloat3("Camera Position", glm::value_ptr(camera_position), 0.05f);
		ImGui::DragFloat("Camera Yaw", &camera_yaw, 0.5f);
		ImGui::SliderFloat(
			"Camera Pitch", &camera_pitch,
			-89.0f, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void drawAmbientControls() {
		ImGui::ColorEdit3("Ambient Color", glm::value_ptr(ambient_color));
		ImGui::SliderFloat(
			"Ambient Intensity", &ambient_intensity,
			0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void drawDirectionalLightControls() {
		ImGui::ColorEdit3("Light Color", glm::value_ptr(light_color));
		ImGui::SliderFloat(
			"Light Intensity", &light_intensity,
			0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::SliderFloat3(
			"Light Direction", glm::value_ptr(light_direction), -1.0f, 1.0f
		);
	}

	void drawPointLightControls() {
		if (ImGui::Button("Add Point Light")) {
			point_lights.emplace_back();
			selected_point_light = static_cast<int>(point_lights.size()) - 1;
		}
		if (point_lights.empty()) return;

		ImGui::SliderInt(
			"Selected Point Light", &selected_point_light,
			0, static_cast<int>(point_lights.size()) - 1,
			"%d", ImGuiSliderFlags_AlwaysClamp
		);
		if (ImGui::Button("Remove Point Light")) {
			point_lights.erase(point_lights.begin() + selected_point_light);
			if (selected_point_light > 0) --selected_point_light;
		}
		if (point_lights.empty()) return;

		auto& light = point_lights[selected_point_light];
		ImGui::DragFloat3("Point Position", glm::value_ptr(light.position), 0.05f);
		ImGui::ColorEdit3("Point Color", glm::value_ptr(light.color_intensity));
		ImGui::SliderFloat(
			"Point Intensity", &light.color_intensity.w,
			0.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void drawSpotAngleControls(SpotLight& light) {
		float inner_degrees = glm::degrees(glm::acos(
			glm::clamp(light.direction_inner_cos.w, -1.0f, 1.0f)
		));
		float outer_degrees = glm::degrees(glm::acos(
			glm::clamp(light.outer_cos.x, -1.0f, 1.0f)
		));

		bool angles_changed = ImGui::SliderFloat(
			"Spot Inner Angle", &inner_degrees,
			0.0f, outer_degrees, "%.1f deg", ImGuiSliderFlags_AlwaysClamp
		);
		angles_changed |= ImGui::SliderFloat(
			"Spot Outer Angle", &outer_degrees,
			inner_degrees, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp
		);
		if (angles_changed) {
			light.direction_inner_cos.w = glm::cos(glm::radians(inner_degrees));
			light.outer_cos.x = glm::cos(glm::radians(outer_degrees));
		}
	}

	void drawSpotLightControls() {
		if (ImGui::Button("Add Spot Light")) {
			spot_lights.emplace_back();
			selected_spot_light = static_cast<int>(spot_lights.size()) - 1;
		}
		if (spot_lights.empty()) return;

		ImGui::SliderInt(
			"Selected Spot Light", &selected_spot_light,
			0, static_cast<int>(spot_lights.size()) - 1,
			"%d", ImGuiSliderFlags_AlwaysClamp
		);
		if (ImGui::Button("Remove Spot Light")) {
			spot_lights.erase(spot_lights.begin() + selected_spot_light);
			if (selected_spot_light > 0) --selected_spot_light;
		}
		if (spot_lights.empty()) return;

		auto& light = spot_lights[selected_spot_light];
		ImGui::DragFloat3("Spot Position", glm::value_ptr(light.position), 0.05f);
		ImGui::ColorEdit3("Spot Color", glm::value_ptr(light.color_intensity));
		ImGui::SliderFloat(
			"Spot Intensity", &light.color_intensity.w,
			0.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::DragFloat3(
			"Spot Direction", glm::value_ptr(light.direction_inner_cos), 0.02f
		);
		drawSpotAngleControls(light);
	}

	void drawSceneWindow() {
		ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_FirstUseEver);
		ImGui::SetNextWindowSize(ImVec2(370.0f, 650.0f), ImGuiCond_FirstUseEver);
		if (ImGui::Begin("Scene")) {
			const char* filter_names[] = {"Nearest", "Linear"};
			const char* address_names[] = {"Repeat", "Mirrored repeat", "Clamp to edge"};

			if (ImGui::Combo("Texture filter", &texture_filter, filter_names, 2)) {
				samplers_dirty = true;
			}

			if (ImGui::Combo("Texture addressing", &texture_address_mode, address_names, 3)) {
				samplers_dirty = true;
			}
			ImGui::Checkbox("Show Light Markers", &show_light_markers);
			if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
				drawCameraControls();
			}
			if (ImGui::CollapsingHeader("Ambient Light")) {
				drawAmbientControls();
			}
			if (ImGui::CollapsingHeader("Directional Light")) {
				drawDirectionalLightControls();
			}
			if (ImGui::CollapsingHeader("Point Lights")) {
				drawPointLightControls();
			}
			if (ImGui::CollapsingHeader("Spot Lights", ImGuiTreeNodeFlags_DefaultOpen)) {
				drawSpotLightControls();
			}
		}
		ImGui::End();
	}

	void drawObjectTransformControls(ObjectState& object) {
		ImGui::SliderFloat("Rotation X", &object.rotation_x_degrees, -180.0f, 180.0f);
		ImGui::SliderFloat("Rotation Y", &object.rotation_y_degrees, -180.0f, 180.0f);
		ImGui::SliderFloat3("Position", glm::value_ptr(object.position), -3.0f, 3.0f);
		ImGui::SliderFloat3(
			"Scale", glm::value_ptr(object.scale),
			0.1f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void drawMaterialControls(ObjectState& object) {
		const char* material_names[] = {
			"Space",
			"Milky Way"
		};

		ImGui::Combo(
			"Texture",
			&object.material_index,
			material_names,
			static_cast<int>(std::size(material_names))
		);
		ImGui::ColorEdit3("Color", glm::value_ptr(object.color));
		ImGui::ColorEdit3("Specular Color", glm::value_ptr(object.specular_color));
		ImGui::SliderFloat(
			"Shininess", &object.shininess,
			1.0f, 256.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::Checkbox("Texture effect", &object.texture_effect_enabled);
		ImGui::SliderFloat("Effect speed", &object.texture_effect_speed, 0.0f, 3.0f);
		ImGui::SliderFloat("Effect strength", &object.texture_effect_strength, 0.0f, 1.0f);
	}

	void drawAnimationControls() {
		ImGui::Checkbox("Animate", &is_animate);
		ImGui::SliderFloat(
			"Animation Speed", &animation_speed,
			0.1f, 3.0f, "%.2f rad/s", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::SliderFloat(
			"Trajectory Size", &trajectory_size,
			0.1f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void drawObjectsWindow(double time) {
		const float right_edge = ImGui::GetIO().DisplaySize.x - 16.0f;
		ImGui::SetNextWindowPos(
			ImVec2(right_edge, 16.0f), ImGuiCond_FirstUseEver, ImVec2(1.0f, 0.0f)
		);
		ImGui::SetNextWindowSize(ImVec2(370.0f, 440.0f), ImGuiCond_FirstUseEver);
		const bool expanded = ImGui::Begin("Objects");
		if (expanded) {
			ImGui::RadioButton("Object 1", &selected_object, 0);
			ImGui::SameLine();
			ImGui::RadioButton("Object 2", &selected_object, 1);
		}

		// Анимация выбранного объекта продолжается и при свёрнутом окне.
		auto& object = object_states[selected_object];
		animateFigure(time, object);
		if (expanded) {
			if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
				drawObjectTransformControls(object);
			}
			if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
				drawMaterialControls(object);
			}
			if (ImGui::CollapsingHeader("Animation")) {
				drawAnimationControls();
			}
		}
		ImGui::End();
	}

	void updateMouseLook(GLFWwindow* window) {
		const auto& io = ImGui::GetIO();
		bool mouse_look_just_enabled = false;
		if (ImGui::IsKeyPressed(ImGuiKey_LeftAlt, false)) {
			mouse_look_enabled = !mouse_look_enabled;
			mouse_look_just_enabled = mouse_look_enabled;
			glfwSetInputMode(
				window, GLFW_CURSOR,
				mouse_look_enabled ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL
			);
		}
		if (mouse_look_enabled && !mouse_look_just_enabled) {
			camera_yaw += io.MouseDelta.x * mouse_sensitivity;
			camera_pitch -= io.MouseDelta.y * mouse_sensitivity;
			camera_pitch = glm::clamp(camera_pitch, -89.0f, 89.0f);
		}
	}

	void updateCameraMovement() {
		const auto& io = ImGui::GetIO();
		const float yaw = glm::radians(camera_yaw);
		const float pitch = glm::radians(camera_pitch);
		camera_forward = glm::normalize(glm::vec3(
			std::cos(pitch) * std::cos(yaw),
			std::sin(pitch),
			std::cos(pitch) * std::sin(yaw)
		));

		if (io.WantCaptureKeyboard) return;
		const glm::vec3 world_up{0.0f, 1.0f, 0.0f};
		const glm::vec3 camera_right = glm::normalize(glm::cross(camera_forward, world_up));
		glm::vec3 movement{0.0f};
		if (ImGui::IsKeyDown(ImGuiKey_W)) movement += camera_forward;
		if (ImGui::IsKeyDown(ImGuiKey_S)) movement -= camera_forward;
		if (ImGui::IsKeyDown(ImGuiKey_A)) movement -= camera_right;
		if (ImGui::IsKeyDown(ImGuiKey_D)) movement += camera_right;
		if (ImGui::IsKeyDown(ImGuiKey_Space)) movement.y += 1.0f;
		if (ImGui::IsKeyDown(ImGuiKey_LeftShift)) movement.y -= 1.0f;
		if (glm::dot(movement, movement) > 0.0f) {
			camera_position += glm::normalize(movement) * camera_speed * io.DeltaTime;
		}
	}

} // namespace

void update(double time, GLFWwindow* window) {
	updateMouseLook(window);
	drawSceneWindow();
	drawObjectsWindow(time);
	updateCameraMovement();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	const float time_seconds = static_cast<float>(glfwGetTime());

	vkResetCommandBuffer(fd.command_buffer, 0);
	ensureModelUniformCapacity();
	ensurePointLightCapacity();
	ensureSpotLightCapacity();

	if (samplers_dirty) {
		constexpr VkFilter filters[] = {
			VK_FILTER_NEAREST,
			VK_FILTER_LINEAR
		};
		constexpr VkSamplerAddressMode address_modes[] = {
			VK_SAMPLER_ADDRESS_MODE_REPEAT,
			VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
			VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
		};

		const VkFilter filter = filters[texture_filter];
		const VkSamplerAddressMode address_mode = address_modes[texture_address_mode];

		// prepare() дождался предыдущего кадра; старые команды уже сброшены.
		for (auto& material : materials) {
			recreateSampler(material.albedo, filter, address_mode);
			recreateSampler(material.specular, filter, address_mode);
			recreateSampler(material.emissive, filter, address_mode);
		}
		recreateSampler(black_texture, filter, address_mode);

		writeMaterialTextureDescriptors();
		samplers_dirty = false;
	}

	const VkCommandBufferBeginInfo command_buffer_begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &command_buffer_begin);

	VkClearValue clear_values[2]{};
	clear_values[0].color = { .float32 = { 0.08f, 0.12f, 0.20f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };


	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(
		fd.command_buffer,
		&render_pass_begin,
		VK_SUBPASS_CONTENTS_INLINE
	);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f
	};

	const VkRect2D scissor = {
		.offset = { 0, 0 },
		.extent = context.swapchain_extent
	};

	const VkDeviceSize offset = 0;

	const float aspect = 
		static_cast<float>(context.swapchain_extent.width) /
		static_cast<float>(context.swapchain_extent.height);

	const SceneUniforms scene_uniforms = {
		.view_projection = makeProjectionMatrix(aspect, projection_mod) * makeViewMatrix(),
		.camera_position = glm::vec4(camera_position, 1.0f),
		.ambient = glm::vec4(ambient_color, ambient_intensity),
		.light_direction = glm::vec4(light_direction, 0.0f),
		.light_color_intensity = glm::vec4(light_color, light_intensity),
		.light_counts = glm::uvec4(
			static_cast<uint32_t>(point_lights.size()),
			static_cast<uint32_t>(spot_lights.size()),
			0u,
			0u
		)
	};

	if (!point_lights.empty()) {
		const VkDeviceSize light_bytes = sizeof(PointLight) * point_lights.size();

		if (vmaCopyMemoryToAllocation(
			context.allocator,
			point_lights.data(),
			point_light_allocation,
			0,
			light_bytes
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to update point light buffer");
		}
	}

	if (!spot_lights.empty()) {
		const VkDeviceSize light_bytes = sizeof(SpotLight) * spot_lights.size();

		if (vmaCopyMemoryToAllocation(
			context.allocator,
			spot_lights.data(),
			spot_light_allocation,
			0,
			light_bytes
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to update spot light buffer");
		}
	}

	updateUniformBuffer(&scene_uniforms, sizeof(SceneUniforms), scene_resources);

	for (uint32_t i = 0; i < OBJECTS_COUNT; ++i) {
		const auto& state = object_states[i];

		const ModelUniforms model_data = {
			.model = makeModelMatrix(state),
			.color = glm::vec4(state.color, 1.0f),
			.specular_shininess = 
				glm::vec4(state.specular_color, state.shininess)
		};

		updateUniformBuffer(
			&model_data,
			sizeof(model_data),
			model_resources,
			i * model_uniform_stride
		);
	}

	updateMarkerUniforms();

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	vkCmdBindVertexBuffers(
		fd.command_buffer,
		0,
		1,
		&torus_mesh.vertex_buffer,
		&offset
	);
	vkCmdBindIndexBuffer(
		fd.command_buffer,
		torus_mesh.index_buffer,
		0,
		VK_INDEX_TYPE_UINT32
	);

	vkCmdBindDescriptorSets(
		fd.command_buffer,
		VK_PIPELINE_BIND_POINT_GRAPHICS,
		pipeline_layout,
		0, // первый набор привязываем в место set = 0
		1, &scene_resources.descriptor_set,
		0, nullptr // динамические смещения не используются
	);

	for (uint32_t i = 0; i < OBJECTS_COUNT; ++i) {
		const uint32_t dynamic_offset = static_cast<uint32_t>(i * model_uniform_stride);

		const VkDescriptorSet material_set =
			materials[object_states[i].material_index].descriptor_set;

		const TexturePushConstants data = {
			.effect_enabled = object_states[i].texture_effect_enabled ? 1u : 0u,
			.time = time_seconds,
			.speed = object_states[i].texture_effect_speed,
			.strength = object_states[i].texture_effect_strength
		};

		vkCmdPushConstants(
			fd.command_buffer,
			pipeline_layout,
			VK_SHADER_STAGE_FRAGMENT_BIT,
			0,
			sizeof(data),
			&data
		);

		vkCmdBindDescriptorSets(
			fd.command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout,
			1, // первый набор привязываем в место set = 1
			1, &material_set,
			1, &dynamic_offset // передаём смещение для текущего объекта
		);

		vkCmdDrawIndexed(
			fd.command_buffer,
			torus_mesh.index_count,
			1,
			0,
			0,
			0
		);
	}

	drawLightMarkers(fd.command_buffer);
	drawSpotLightCones(fd.command_buffer);

	vkCmdEndRenderPass(fd.command_buffer);

	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
