#include "renderer.hpp"
#include "../scene/mesh_data.hpp"

#include <iterator>
#include <stdexcept>

namespace application {

VkPipelineLayout Renderer::createPipelineLayout() {
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

    const VkDescriptorSetLayout layouts[] = {scene_set_layout, model_set_layout};

    const VkPushConstantRange push_constant_range = {.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
                                                     .offset = 0,
                                                     .size = sizeof(TexturePushConstants)};

    const VkPipelineLayoutCreateInfo pipeline_layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = static_cast<uint32_t>(std::size(layouts)),
        .pSetLayouts = layouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_constant_range};

    if (vkCreatePipelineLayout(context_.device, &pipeline_layout_info, nullptr, &pipeline_layout) !=
        VK_SUCCESS) {
        throw std::runtime_error("Failed to create pipeline layout");
    }
    return pipeline_layout;
}

VkVertexInputBindingDescription Renderer::makeVertexBindingDescription() {
    const VkVertexInputBindingDescription binding = {
        .binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX};
    return binding;
}

std::array<VkVertexInputAttributeDescription, 3>
Renderer::makeVertexPositionAttributeDescriptions() {
    return {VkVertexInputAttributeDescription{.location = 0,
                                              .binding = 0,
                                              .format = VK_FORMAT_R32G32B32_SFLOAT,
                                              .offset = offsetof(Vertex, x)},
            VkVertexInputAttributeDescription{.location = 1,
                                              .binding = 0,
                                              .format = VK_FORMAT_R32G32B32_SFLOAT,
                                              .offset = offsetof(Vertex, nx)},
            VkVertexInputAttributeDescription{.location = 2,
                                              .binding = 0,
                                              .format = VK_FORMAT_R32G32_SFLOAT,
                                              .offset = offsetof(Vertex, tex_u)}};
}

VkPipelineInputAssemblyStateCreateInfo
Renderer::makeInputAssemblyState(VkPrimitiveTopology topology) {
    const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = topology,
        .primitiveRestartEnable = VK_FALSE};
    return input_assembly;
}

VkPipelineViewportStateCreateInfo Renderer::makeViewportState() {
    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1};
    return viewport_state;
}

VkPipelineRasterizationStateCreateInfo Renderer::makeRasterizationState() {
    const VkPipelineRasterizationStateCreateInfo rasterizer = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_CLOCKWISE,
        .lineWidth = 1.0f};
    return rasterizer;
}

VkPipelineMultisampleStateCreateInfo Renderer::makeMultisampleState() {
    const VkPipelineMultisampleStateCreateInfo multisampling = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    return multisampling;
}

VkPipelineDepthStencilStateCreateInfo Renderer::makeDepthStencilState() {
    const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    return depth_stencil;
}

VkPipelineColorBlendAttachmentState Renderer::makeColorBlendAttachmentState() {
    const VkPipelineColorBlendAttachmentState color_attachment = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    return color_attachment;
}

VkPipeline Renderer::createShadowPipeline() {
    VkShaderModule vertex_module = VK_NULL_HANDLE;
    VkPipeline result = VK_NULL_HANDLE;

    try {
        vertex_module = createShaderModule("shaders/shadow.vert.spv");
        const VkPipelineShaderStageCreateInfo stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vertex_module,
            .pName = "main",
        };

        const auto binding = makeVertexBindingDescription();
        const auto attributes = makeVertexPositionAttributeDescriptions();
        const VkPipelineVertexInputStateCreateInfo vertex_input = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1,
            .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = 1, // Только позиция; stride остаётся sizeof(Vertex).
            .pVertexAttributeDescriptions = attributes.data(),
        };

        const auto input_assembly = makeInputAssemblyState();
        const auto viewport_state = makeViewportState();
        auto rasterizer = makeRasterizationState();
        rasterizer.depthBiasEnable = VK_TRUE;
        const auto multisampling = makeMultisampleState();
        const auto depth_stencil = makeDepthStencilState();

        const VkDynamicState dynamic_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
        };
        const VkPipelineDynamicStateCreateInfo dynamic_state = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = static_cast<uint32_t>(std::size(dynamic_states)),
            .pDynamicStates = dynamic_states,
        };

        const VkPipelineColorBlendStateCreateInfo color_blending = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 0,
        };
        // Формат задаётся при создании pipeline; конкретный view выберет проход.
        const VkPipelineRenderingCreateInfo rendering = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = 0,
            .depthAttachmentFormat = shadow_map.value().format(),
        };

        const VkGraphicsPipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &rendering,
            .stageCount = 1,
            .pStages = &stage,
            .pVertexInputState = &vertex_input,
            .pInputAssemblyState = &input_assembly,
            .pViewportState = &viewport_state,
            .pRasterizationState = &rasterizer,
            .pMultisampleState = &multisampling,
            .pDepthStencilState = &depth_stencil,
            .pColorBlendState = &color_blending,
            .pDynamicState = &dynamic_state,
            .layout = pipeline_layout,
            .renderPass = VK_NULL_HANDLE,
        };

        if (vkCreateGraphicsPipelines(context_.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                      &result) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create shadow graphics pipeline");
        }
    } catch (...) {
        vkDestroyPipeline(context_.device, result, nullptr);
        vkDestroyShaderModule(context_.device, vertex_module, nullptr);
        throw;
    }

    vkDestroyShaderModule(context_.device, vertex_module, nullptr);
    return result;
}

VkPipeline Renderer::createGraphicsPipeline(VkPipelineLayout pipeline_layout,
                                            const std::string& vertex_path,
                                            const std::string& fragment_path, bool position_only,
                                            VkPrimitiveTopology topology) {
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
            }};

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

        const VkPipelineInputAssemblyStateCreateInfo input_assembly =
            makeInputAssemblyState(topology);

        const VkPipelineViewportStateCreateInfo viewport_state = makeViewportState();

        const VkDynamicState dynamic_states[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };

        const VkPipelineDynamicStateCreateInfo dynamic_state = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = 2,
            .pDynamicStates = dynamic_states};

        const VkPipelineRasterizationStateCreateInfo rasterizer = makeRasterizationState();

        const VkPipelineMultisampleStateCreateInfo multisampling = makeMultisampleState();

        const VkPipelineDepthStencilStateCreateInfo depth_stencil = makeDepthStencilState();

        const VkPipelineColorBlendAttachmentState color_attachment =
            makeColorBlendAttachmentState();

        const VkPipelineColorBlendStateCreateInfo color_blending = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1,
            .pAttachments = &color_attachment};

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
            .renderPass = context_.render_pass,
            .subpass = 0,
        };

        if (vkCreateGraphicsPipelines(context_.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                      &result_pipeline) != VK_SUCCESS) {
            throw std::runtime_error("Failed to create graphics pipeline");
        }
    } catch (...) {
        vkDestroyShaderModule(context_.device, vert_module, nullptr);
        vkDestroyShaderModule(context_.device, frag_module, nullptr);
        vkDestroyPipeline(context_.device, result_pipeline, nullptr);
        throw;
    }

    vkDestroyShaderModule(context_.device, vert_module, nullptr);
    vkDestroyShaderModule(context_.device, frag_module, nullptr);
    return result_pipeline;
}

} // namespace application
