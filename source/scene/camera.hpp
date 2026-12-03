#pragma once

#include <glm/glm.hpp>

namespace application {
    struct Camera {
        glm::vec3 position{0.0f, 0.0f, 4.0f};
        glm::vec2 forward_angles{-90.0f, 0.0f}; // yaw, pitch
        glm::vec3 forward{0.0f, 0.0f, -1.0f}; // Обновляется из forward_angles перед движением и рисованием.
        float camera_fov_degrees = 50.0f;
        int projection_mode = 1; // 1 = perspective, 2 = orthographic

        glm::mat4 makeViewMatrix() const;

        glm::mat4 makeProjectionMatrix(float aspect) const;

        void updateForwardDirection();
    };
} // namespace application
