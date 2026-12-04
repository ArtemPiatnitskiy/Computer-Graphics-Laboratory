#version 450

layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec3 fragWorldPosition;
layout(location = 2) in vec2 fragUV;
layout(location = 3) in vec4 fragShadowPosition;
layout(location = 4) in vec4 fragSpotShadowPosition;

layout(location = 0) out vec4 outColor;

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

struct PointLight {
    vec4 position; // XYZ — мировая позиция; W не используется
    vec4 color_intensity; // RGB цвет + интенсивность
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
} pointLights;

struct SpotLight {
    vec4 position;
    vec4 direction_inner_cos;
    vec4 color_intensity;
    vec4 outer_cos;
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
} spotLights;

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 1, binding = 2) uniform sampler2D specularTexture;
layout(set = 1, binding = 3) uniform sampler2D emissiveTexture;
layout(set = 0, binding = 3) uniform sampler2DShadow sunShadowMap;
layout(set = 0, binding = 4) uniform sampler2DShadow spotShadowMap;

layout(std430, push_constant) uniform TextureEffect {
    uint effect_enabled;
    float time;
    float speed;
    float strength;
} texturePC;

float sunlightVisibility() {
    if (scene.shadow_parameters.x < 0.5 || fragShadowPosition.w <= 0.0) return 1.0;
    vec3 projected = fragShadowPosition.xyz / fragShadowPosition.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (projected.z <= 0.0 || projected.z >= 1.0 ||
        any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
    return texture(sunShadowMap, vec3(uv, projected.z));
}

float spotlightVisibility() {
    if (scene.shadow_parameters.y < 0.5) {
        return 1.0;
    }

    if (fragSpotShadowPosition.w <= 0.0) {
        return 1.0;
    }

    vec3 projected =
        fragSpotShadowPosition.xyz / fragSpotShadowPosition.w;

    vec2 uv = projected.xy * 0.5 + 0.5;

    if (projected.z <= 0.0 || projected.z >= 1.0 ||
        any(lessThan(uv, vec2(0.0))) ||
        any(greaterThan(uv, vec2(1.0)))) {
        return 1.0;
    }

    return texture(spotShadowMap, vec3(uv, projected.z));
}

void main() {
    vec3 V = normalize(
        scene.camera_position.xyz - fragWorldPosition
    );

    vec3 normal = normalize(fragNormal);
    vec3 lightVector = scene.light_direction.xyz;
    vec3 lightDirection = vec3(0.0);

    if (dot(lightVector, lightVector) > 0.000001) {
        lightDirection = normalize(lightVector);
    }

    float diffuse = max(dot(normal, lightDirection), 0.0);

    float shininess = modelData.specular_shininess.w;
    // vec3 specularColor = modelData.specular_shininess.rgb;
    vec3 specularColor =
        modelData.specular_shininess.rgb
        * texture(specularTexture, fragUV).rgb;

    float specular = 0.0;
    vec3 halfway = lightDirection + V;

    if (diffuse > 0.0 && dot(halfway, halfway) > 0.000001) {
        vec3 H = normalize(halfway);
        specular = pow(max(dot(normal, H), 0.0), shininess);
    }

    // vec3 albedo = modelData.color.rgb;
    vec3 albedo = texture(albedoTexture, fragUV).rgb;

    if (texturePC.effect_enabled != 0u) {
        // Здесь вычисляем изменённое альбедо.
        float t = texturePC.time * texturePC.speed;
        vec2 uvA = fragUV + vec2(0.03 * t, 0.0);
        vec2 uvB = fragUV * 1.5 + vec2(-0.02 * t, 0.01 * t);
        // vec2 uvA = fragUV + vec2(0.03 * t, 0.0);
        // vec2 uvB = fragUV + vec2(0.02 * t, 0.01 * t);

        vec3 a = texture(albedoTexture, uvA).rgb;
        vec3 b = texture(albedoTexture, uvB).rgb;
        vec3 tint = vec3(0.75) + 0.25 * sin(vec3(t) + vec3(0.0, 2.0, 4.0));

        vec3 effectColor = mix(a, b, 0.5) * tint;
        // vec3 effectColor = mix(a, b, 0.5);
        albedo = mix(albedo, effectColor, texturePC.strength);
    }


    vec3 ambientLight = 
        scene.ambient.rgb * scene.ambient.w;
    
    vec3 directLight = 
        scene.light_color_intensity.rgb * scene.light_color_intensity.w;
    
    vec3 color = 
        ambientLight * albedo +
        sunlightVisibility() * directLight * (diffuse * albedo + specularColor * specular);

    for (uint i = 0; i < scene.light_counts.x; ++i) {
        PointLight pointLight = pointLights.point_lights[i];

        vec3 toLight = pointLight.position.xyz - fragWorldPosition;
        float distanceSquared = dot(toLight, toLight);

        if (distanceSquared < 0.000001) continue;

        vec3 L = normalize(toLight);
        float pointDiffuse = max(dot(normal, L), 0.0);

        if (pointDiffuse <= 0.0) continue;

        float pointSpecular = 0.0;
        vec3 halfway = L + V;

        if (dot(halfway, halfway) > 0.000001) {
            vec3 H = normalize(halfway);
            pointSpecular = pow(max(dot(normal, H), 0.0), shininess);
        }

        vec3 lightPower = (pointLight.color_intensity.rgb * pointLight.color_intensity.w) / distanceSquared;

        color += lightPower * (albedo * pointDiffuse + specularColor * pointSpecular);
    }

    for (uint i = 0; i < scene.light_counts.y; ++i) {
        SpotLight spotLight = spotLights.spot_lights[i];

        vec3 toLight = spotLight.position.xyz - fragWorldPosition;
        float distanceSquared = dot(toLight, toLight);

        if (distanceSquared < 0.000001) continue;

        vec3 L = normalize(toLight);
        vec3 direction = spotLight.direction_inner_cos.xyz;
        if (dot(direction, direction) < 0.000001) continue;

        vec3 D = normalize(direction);
        float cosTheta = dot(D, -L);

        float cosInner = spotLight.direction_inner_cos.w;
        float cosOuter = spotLight.outer_cos.x;

        float cone;

        if (cosInner > cosOuter) {
            cone = smoothstep(cosOuter, cosInner, cosTheta);
        } else {
            cone = step(cosOuter, cosTheta);
        }

        if (cone <= 0.0) continue;
        float pointDiffuse = max(dot(normal, L), 0.0);

        if (pointDiffuse <= 0.0) continue;

        float pointSpecular = 0.0;
        vec3 halfway = L + V;   

        if (dot(halfway, halfway) > 0.000001) {
            vec3 H = normalize(halfway);
            pointSpecular = pow(max(dot(normal, H), 0.0), shininess);
        }

        vec3 lightPower = (spotLight.color_intensity.rgb * spotLight.color_intensity.w) / distanceSquared;
        lightPower *= cone;

        float visibility = 1.0;

        if (i == scene.light_counts.z) {
            visibility = spotlightVisibility();
        }

        color += visibility * lightPower *
            (albedo * pointDiffuse + specularColor * pointSpecular);
    }

    color += texture(emissiveTexture, fragUV).rgb;
    
    outColor = vec4(color, 1.0);
}
