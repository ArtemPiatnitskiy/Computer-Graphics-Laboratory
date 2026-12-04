#version 450

layout(location = 0) in vec3 inPosition;

layout(std140, set = 0, binding = 0) uniform ShadowUniforms {
    mat4 light_view_projection;
} shadow;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
} object;

void main() {
    vec4 worldPosition = object.model * vec4(inPosition, 1.0);

    gl_Position =
        shadow.light_view_projection * worldPosition;
}