#include "camera.hpp"
#include <glm/gtc/matrix_transform.hpp>

#include <cmath>

namespace application {

    void Camera::updateForwardDirection() {
        const float yaw = glm::radians(forward_angles.x);
        const float pitch = glm::radians(forward_angles.y);

        forward = glm::normalize(glm::vec3(
            std::cos(pitch) * std::cos(yaw),
            std::sin(pitch),
            std::cos(pitch) * std::sin(yaw)
        ));
    }


    glm::mat4 Camera::makeViewMatrix() const {
        // Переводим мировые координаты в систему текущей камеры.
        const auto view_matrix = glm::lookAtRH(
            position, // положение камеры
            position + forward, // точка, на которую смотрим
            glm::vec3(0.0f, 1.0f, 0.0f)  // направление вверх
        );
        return view_matrix;
    }

    glm::mat4 Camera::makeProjectionMatrix(float aspect) const{
		glm::mat4 result(1.0f);
		const auto fov = glm::radians(camera_fov_degrees);
		// RH означает выбранную нами правую систему координат
		// ZO — глубина NDC после деления на W в диапазоне [0, 1].
		switch(projection_mode) {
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
} // namespace application
