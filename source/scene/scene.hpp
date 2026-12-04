#pragma once

#include "camera.hpp"
#include <array>
#include <cstddef>
#include <vector>
#include <optional>

namespace application {
    enum class MeshType {
        Torus,
        Plane
    };

    struct ObjectState {
        MeshType mesh_type = MeshType::Torus;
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

    struct AmbientLight {
        glm::vec3 color{1.0f};
        float intensity = 0.2f;
    };

    struct DirectionalLight {
        glm::vec3 direction{-0.5f, 0.8f, -1.0f};
        glm::vec3 color{1.0f};
        float intensity = 0.8f;
    };

    struct PointLight {
        alignas(16) glm::vec4 position{0.0f, 2.0f, 2.0f, 1.0f};
        alignas(16) glm::vec4 color_intensity{1.0f, 1.0f, 1.0f, 4.0f}; // RGB + intensity
	};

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

    struct AnimationSettings {
        bool enabled = false;
        float speed = 1.0f; // radians per second
        float trajectory_size = 0.6f;
    };

    struct ShadowSettings {
        bool enabled = true;
        float half_extent = 8.0f;
        float depth_bias_constant = 1.25f;
        float depth_bias_slope = 1.0f;
    };

    struct SceneSettings {
        int texture_filter = 1;       // 0 — nearest, 1 — linear
        int texture_address_mode = 0; // 0 — repeat, 1 — mirror, 2 — clamp
        bool show_light_markers = true;
    };

    struct Scene {
        static constexpr std::size_t object_count = 3; // два тора и пол
        Camera camera;
        std::array<ObjectState, object_count> object_states{};
        AmbientLight ambient_light;
        DirectionalLight directional_light;

        std::vector<PointLight> point_lights{PointLight{}};
        std::vector<SpotLight> spot_lights{SpotLight{}};

        SceneSettings settings;
        ShadowSettings shadows;

        AnimationSettings animation;

        void animateFigure(double time, ObjectState& state);

        Scene();


        bool spot_enabled = false;
        int spot_light_index = 0;

    private:
        double animation_phase = 0.0;
        std::optional<double> previous_animation_time;
    };

} // namespace application
