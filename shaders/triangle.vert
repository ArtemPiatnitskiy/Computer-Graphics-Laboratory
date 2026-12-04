#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec3 fragWorldPosition;
layout(location = 2) out vec2 fragUV;
layout(location = 3) out vec4 fragShadowPosition;
layout(location = 4) out vec4 fragSpotShadowPosition;

layout(std140, set = 0, binding = 0) uniform Scene {
    mat4 view_projection;
    mat4 light_view_projection;
    mat4 spot_view_projection;
    vec4 camera_position;
    vec4 ambient; // RGB цвет + интенсивность
    vec4 light_direction; // XYZ — направление к источнику; W не используется
    vec4 light_color_intensity; // RGB цвет + интенсивность
    uvec4 light_counts; // X — число точечных источников; Y — прожекторов; ZW пока не используются
    vec4 shadow_parameters;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelData {
    mat4 model;
    vec4 color;
    vec4 specular_shininess; // RGB цвет блика + shininess
} modelData;
 
void main() {
    vec4 p = modelData.model * vec4(inPosition, 1.0);

    fragWorldPosition = p.xyz;
    fragShadowPosition = scene.light_view_projection * p;
    fragSpotShadowPosition = scene.spot_view_projection * p;


    mat3 normalMatrix = transpose(inverse(mat3(modelData.model)));
    fragNormal = normalMatrix * inNormal;

    fragUV = inTexCoord;

    gl_Position = scene.view_projection * p;
} 
