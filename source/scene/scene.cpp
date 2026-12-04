#include "scene.hpp"
#include <cmath>

namespace application {

    namespace {

        glm::vec3 makeAnimationOffset(float phase, float size) {
            const float envelope = 0.5f * (1.0f - glm::cos(phase));
            const float max_amplitude = 0.6f * size;
            const auto animation_offset = glm::vec3(
                size * glm::sin(phase),
                max_amplitude * envelope * glm::sin(4.0f * phase),
                0.15f * size * glm::sin(2.0f * phase)
            );
            return animation_offset;
        }

    } // namespace

    Scene::Scene() {
        object_states[1].position = glm::vec3(1.6f, 0.0f, 0.0f);
        object_states[1].rotation_x_degrees = 0.0f;
        object_states[1].scale = glm::vec3(0.45f);
        object_states[1].color = glm::vec3(0.5f, 0.8f, 1.0f);

        auto& floor = object_states[2];
        floor.mesh_type = MeshType::Plane;
        floor.position = glm::vec3(0.0f, -1.3f, 0.0f);
        floor.material_index = 2;
        floor.specular_color = glm::vec3(0.0f);
    }

    void Scene::animateFigure(double time, ObjectState& state) {
        // На первом вызове берём текущее время, поэтому первый шаг равен нулю.
        const double delta_time = time - previous_animation_time.value_or(time);
        // Запоминаем время и на паузе, чтобы она не вошла в следующий шаг.
        previous_animation_time = time;
        auto& object_position = state.position;
        auto& rotation_x_degrees = state.rotation_x_degrees;

        if (animation.enabled) {
            const float previous_phase = static_cast<float>(animation_phase);
            const double phase_step = animation.speed * delta_time;
            animation_phase += phase_step;
            const float phase = static_cast<float>(animation_phase);

            // Прибавляем только перемещение за этот кадр.
            object_position += makeAnimationOffset(phase, animation.trajectory_size)
                             - makeAnimationOffset(previous_phase, animation.trajectory_size);
            rotation_x_degrees += glm::degrees(0.5f * static_cast<float>(phase_step));
            // Один оборот не меняет ориентацию; сохраняем угол в диапазоне ползунка.
            rotation_x_degrees = std::remainder(rotation_x_degrees, 360.0f);
        }
    }

} // namespace application
