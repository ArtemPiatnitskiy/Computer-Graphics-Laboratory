#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 0) out vec3 markerColor;

layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 view_projection;
} scene;

layout(std140, set = 1, binding = 0) uniform MarkerData {
    mat4 model;
    vec4 color;
} marker;

void main() {
    gl_Position =
        scene.view_projection *
        marker.model *
        vec4(inPosition, 1.0);

    markerColor = marker.color.rgb;
}