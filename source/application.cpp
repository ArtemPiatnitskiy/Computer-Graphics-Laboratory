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

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <stdexcept>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace application {

	namespace {
		constexpr uint32_t OBJECTS_COUNT = 2;
		constexpr uint32_t SCENE_COUNT = 1;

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

		struct MarkerPushConstants {
			alignas(16) glm::mat4 model;
			alignas(16) glm::vec4 color;
		};

		bool show_light_markers = true;

		static_assert(sizeof(MarkerPushConstants) == 80);

		struct ObjectState {
			glm::vec3 position{0.0f};
			float rotation_x_degrees = 0.0f;
			float rotation_y_degrees = 0.0f;
			glm::vec3 scale{1.0f};
			glm::vec3 color{1.0f};
			glm::vec3 specular_color{1.0f};
			float shininess = 128.0f;
		};

		std::array<ObjectState, OBJECTS_COUNT> object_states{};
		int selected_object = 0;

		struct UniformResources {
			VkBuffer uniform_buffer = VK_NULL_HANDLE;
			VmaAllocation uniform_allocation = nullptr;
			VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
		};

		UniformResources scene_resources{};
		std::array<UniformResources, OBJECTS_COUNT> objects{};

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

		bool is_animate = false;

		double animation_phase = 0.0; // Фаза анимации в радианах
		float animation_speed = 1.0f; // радиан фазы в секунду
		float trajectory_size = 0.6f;

		int projection_mod = 1; // 1 - перспективная; 2 - ортографическая

	Mesh makeTorus(float R, float r, uint32_t rings, uint32_t sides) {
		Mesh mesh;
		for (uint32_t ring = 0; ring < rings; ++ring) {
			float u = 2.0f * std::numbers::pi_v<float> * ring / rings;
			for (uint32_t side = 0; side < sides; ++side) {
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

				mesh.vertices.push_back({
					x, y, z,
					nx, ny, nz,
					red, green, blue 
			});

			}
		}

		for (uint32_t ring = 0; ring < rings; ++ring) {
			for (uint32_t side = 0; side < sides; ++side) {
				uint32_t nextRing = (ring + 1) % rings;
				uint32_t nextSide = (side + 1) % sides;

				uint32_t a = ring     * sides + side;
				uint32_t b = nextRing * sides + side;
				uint32_t c = ring     * sides + nextSide;
				uint32_t d = nextRing * sides + nextSide;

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
		VmaAllocation& allocation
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

		// Все текущие буферы заполняем с CPU; назначение буфера задаёт usage.
		const VmaAllocationCreateInfo allocation_info = {
			.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
					VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO
		};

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

		createBuffer(
			vertex_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
			resources.vertex_buffer, resources.vertex_allocation
		);
		createBuffer(
			index_bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			resources.index_buffer, resources.index_allocation
		);

		if (
			vmaCopyMemoryToAllocation(
			graphics::internal::context.allocator,
			mesh.vertices.data(),
			resources.vertex_allocation,
			0,
			vertex_bytes
		) != VK_SUCCESS ||
			vmaCopyMemoryToAllocation(
			graphics::internal::context.allocator, 
			mesh.indices.data(),
			resources.index_allocation,
			0,
			index_bytes
		) != VK_SUCCESS) {
			throw std::runtime_error("Failed to copy index data to buffer");
		}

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

	void updateUniformBuffer(const void* data, VkDeviceSize uniform_bytes, UniformResources& object) {
		if (vmaCopyMemoryToAllocation(
			graphics::internal::context.allocator,
			data,
			object.uniform_allocation,
			0,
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
			}
		};

		const VkDescriptorPoolCreateInfo pool_info = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = OBJECTS_COUNT + SCENE_COUNT,
			.poolSizeCount = 2,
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

	void writeUniformBufferDescriptor(UniformResources& object, VkDeviceSize uniform_bytes) {
		const VkDescriptorBufferInfo buffer_info = {
			.buffer = object.uniform_buffer,
			.offset = 0,
			.range = uniform_bytes
		};

		const VkWriteDescriptorSet descriptor_write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = object.descriptor_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &buffer_info
		};

		vkUpdateDescriptorSets(
			graphics::internal::context.device,
			1, &descriptor_write,
			0, nullptr
		);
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

	VkPipelineLayout createPipelineLayout() {
		
		VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

		const VkDescriptorSetLayout layouts[] = {
			scene_set_layout,
			model_set_layout
		};

		const VkPipelineLayoutCreateInfo pipeline_layout_info = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = static_cast<uint32_t>(std::size(layouts)),
			.pSetLayouts = layouts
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
		const VkPushConstantRange push_range = {
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
			.offset = 0,
			.size = sizeof(MarkerPushConstants)
		};

		const VkPipelineLayoutCreateInfo create_info = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &scene_set_layout,
			.pushConstantRangeCount = 1,
			.pPushConstantRanges = &push_range
		};

		VkPipelineLayout result = VK_NULL_HANDLE;

		if (vkCreatePipelineLayout(
			graphics::internal::context.device,
			&create_info,
			nullptr,
			&result
		) != VK_SUCCESS) {
			throw std::runtime_error(
				"Failed to create marker pipeline layout"
			);
		}

		return result;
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
				.format = VK_FORMAT_R32G32B32_SFLOAT,
				.offset = offsetof(Vertex, red)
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
		const glm::vec4& position,
		const glm::vec4& color_intensity
	) {
		const MarkerPushConstants data = {
			.model =
				glm::translate(glm::mat4(1.0f), glm::vec3(position)) *
				glm::scale(glm::mat4(1.0f), glm::vec3(0.08f)),
			.color = glm::vec4(glm::vec3(color_intensity), 1.0f)
		};

		vkCmdPushConstants(
			command_buffer,
			marker_pipeline_layout,
			VK_SHADER_STAGE_VERTEX_BIT,
			0,
			sizeof(data),
			&data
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

		for (const auto& light : point_lights) {
			drawLightMarker(
				command_buffer, light.position, light.color_intensity
			);
		}

		for (const auto& light : spot_lights) {
			drawLightMarker(
				command_buffer, light.position, light.color_intensity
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

		for (const auto& light : spot_lights) {
			const glm::vec3 direction =
				glm::vec3(light.direction_inner_cos);

			if (glm::dot(direction, direction) < 0.000001f) continue;

			const MarkerPushConstants data = {
				.model = makeSpotConeModel(light),
				.color = glm::vec4(1.0f)
			};

			vkCmdPushConstants(
				command_buffer,
				marker_pipeline_layout,
				VK_SHADER_STAGE_VERTEX_BIT,
				0,
				sizeof(data),
				&data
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
	const Mesh tour = makeTorus(0.8f, 0.35f, 128, 64);
	const Mesh sphere = makeSphere(12, 24);
	const Mesh cone = makeConeLines(24);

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
	model_set_layout = createDescriptorSetLayout(&uniform_binding, 1);
	descriptor_pool = createDescriptorPool();
	createUniformBuffer(scene_resources, sizeof(SceneUniforms));

	scene_resources.descriptor_set = allocateDescriptorSet(scene_set_layout);

	writeUniformBufferDescriptor(scene_resources, sizeof(SceneUniforms));

	for (auto& object : objects) {
		createUniformBuffer(object, sizeof(ModelUniforms));
		object.descriptor_set = allocateDescriptorSet(model_set_layout);

		writeUniformBufferDescriptor(object, sizeof(ModelUniforms));

	}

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
	for (auto& object : objects) {
		destroyUniformBuffer(object);
	}
	vmaDestroyBuffer(context.allocator, point_light_buffer, point_light_allocation);
	vmaDestroyBuffer(context.allocator, spot_light_buffer, spot_light_allocation);
	destroyUniformBuffer(scene_resources);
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
		ImGui::ColorEdit3("Color", glm::value_ptr(object.color));
		ImGui::ColorEdit3("Specular Color", glm::value_ptr(object.specular_color));
		ImGui::SliderFloat(
			"Shininess", &object.shininess,
			1.0f, 256.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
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

	vkResetCommandBuffer(fd.command_buffer, 0);
	ensurePointLightCapacity();
	ensureSpotLightCapacity();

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

		updateUniformBuffer(&model_data, sizeof(model_data), objects[i]);
	}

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

	for (const auto& object : objects) {
		vkCmdBindDescriptorSets(
			fd.command_buffer,
			VK_PIPELINE_BIND_POINT_GRAPHICS,
			pipeline_layout,
			1, // первый набор привязываем в место set = 1
			1, &object.descriptor_set,
			0, nullptr // динамические смещения не используются
		);
		vkCmdDrawIndexed(fd.command_buffer, torus_mesh.index_count, 1, 0, 0, 0);
	}

	drawLightMarkers(fd.command_buffer);
	drawSpotLightCones(fd.command_buffer);

	vkCmdEndRenderPass(fd.command_buffer);

	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
