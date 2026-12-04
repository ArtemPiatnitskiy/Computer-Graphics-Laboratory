#include "scene_ui.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <glm/gtc/type_ptr.hpp>

namespace application {

    bool SceneUI::updateUI(double time, GLFWwindow* window) {
        updateMouseLook(window);
        const bool sampling_changed = drawSceneWindow();
        drawObjectsWindow(time);
        scene_.camera.updateForwardDirection();
        updateCameraMovement();

        return sampling_changed;
    }

    void SceneUI::drawCameraControls() {
		ImGui::RadioButton("Perspective", &scene_.camera.projection_mode, 1);
		ImGui::SameLine();
		ImGui::RadioButton("Orthographic", &scene_.camera.projection_mode, 2);
		ImGui::SliderFloat(
			"Camera FOV", &scene_.camera.camera_fov_degrees,
			1.0f, 179.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::DragFloat3("Camera Position", glm::value_ptr(scene_.camera.position), 0.05f);
		ImGui::DragFloat("Camera Yaw", &scene_.camera.forward_angles.x, 0.5f);
		ImGui::SliderFloat(
			"Camera Pitch", &scene_.camera.forward_angles.y,
			-89.0f, 89.0f, "%.1f deg", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void SceneUI::drawAmbientControls() {
		ImGui::ColorEdit3("Ambient Color", glm::value_ptr(scene_.ambient_light.color));
		ImGui::SliderFloat(
			"Ambient Intensity", &scene_.ambient_light.intensity,
			0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void SceneUI::drawDirectionalLightControls() {
		ImGui::ColorEdit3("Light Color", glm::value_ptr(scene_.directional_light.color));
		ImGui::SliderFloat(
			"Light Intensity", &scene_.directional_light.intensity,
			0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::SliderFloat3(
			"Light Direction", glm::value_ptr(scene_.directional_light.direction), -1.0f, 1.0f
		);
	}

	void SceneUI::drawPointLightControls() {
		if (ImGui::Button("Add Point Light")) {
			scene_.point_lights.emplace_back();
			selected_point_light = static_cast<int>(scene_.point_lights.size()) - 1;
		}
		if (scene_.point_lights.empty()) return;

		ImGui::SliderInt(
			"Selected Point Light", &selected_point_light,
			0, static_cast<int>(scene_.point_lights.size()) - 1,
			"%d", ImGuiSliderFlags_AlwaysClamp
		);
		if (ImGui::Button("Remove Point Light")) {
			scene_.point_lights.erase(scene_.point_lights.begin() + selected_point_light);
			if (selected_point_light > 0) --selected_point_light;
		}
		if (scene_.point_lights.empty()) return;

		auto& light = scene_.point_lights[selected_point_light];
		ImGui::DragFloat3("Point Position", glm::value_ptr(light.position), 0.05f);
		ImGui::ColorEdit3("Point Color", glm::value_ptr(light.color_intensity));
		ImGui::SliderFloat(
			"Point Intensity", &light.color_intensity.w,
			0.0f, 20.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void SceneUI::drawSpotAngleControls(SpotLight& light) {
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

	void SceneUI::drawSpotLightControls() {
		if (ImGui::Button("Add Spot Light")) {
			scene_.spot_lights.emplace_back();
			selected_spot_light = static_cast<int>(scene_.spot_lights.size()) - 1;
		}
		if (scene_.spot_lights.empty()) return;

		ImGui::SliderInt(
			"Selected Spot Light", &selected_spot_light,
			0, static_cast<int>(scene_.spot_lights.size()) - 1,
			"%d", ImGuiSliderFlags_AlwaysClamp
		);
		if (ImGui::Button("Remove Spot Light")) {
			scene_.spot_lights.erase(scene_.spot_lights.begin() + selected_spot_light);
			if (selected_spot_light > 0) --selected_spot_light;
		}
		if (scene_.spot_lights.empty()) return;

		auto& light = scene_.spot_lights[selected_spot_light];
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

	bool SceneUI::drawSceneWindow() {
		bool sampling_changed = false;
		ImGui::SetNextWindowPos(ImVec2(16.0f, 16.0f), ImGuiCond_FirstUseEver);
		ImGui::SetNextWindowSize(ImVec2(370.0f, 650.0f), ImGuiCond_FirstUseEver);
		if (ImGui::Begin("Scene")) {
			const char* filter_names[] = {"Nearest", "Linear"};
			const char* address_names[] = {"Repeat", "Mirrored repeat", "Clamp to edge"};

			if (ImGui::Combo("Texture filter", &scene_.settings.texture_filter, filter_names, 2)) {
				sampling_changed = true;
			}
			if (ImGui::Combo("Texture addressing", &scene_.settings.texture_address_mode, address_names, 3)) {
				sampling_changed = true;
			}
			ImGui::Checkbox("Show Light Markers", &scene_.settings.show_light_markers);
			if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::Checkbox("Sun shadows", &scene_.shadows.enabled);
                ImGui::Checkbox("Spot shadows", &scene_.spot_enabled);
				float coverage = 2.0f * scene_.shadows.half_extent;
				if (ImGui::SliderFloat("Coverage size", &coverage, 2.0f, 60.0f,
									  "%.1f units", ImGuiSliderFlags_AlwaysClamp)) {
					scene_.shadows.half_extent = coverage * 0.5f;
				}
				ImGui::SliderFloat("Depth bias", &scene_.shadows.depth_bias_constant,
								   0.0f, 10.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
				ImGui::SliderFloat("Slope bias", &scene_.shadows.depth_bias_slope,
								   0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			}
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
		return sampling_changed;
	}

	void SceneUI::drawObjectTransformControls(ObjectState& object) {
		ImGui::SliderFloat("Rotation X", &object.rotation_x_degrees, -180.0f, 180.0f);
		ImGui::SliderFloat("Rotation Y", &object.rotation_y_degrees, -180.0f, 180.0f);
		ImGui::SliderFloat3("Position", glm::value_ptr(object.position), -3.0f, 3.0f);
		ImGui::SliderFloat3(
			"Scale", glm::value_ptr(object.scale),
			0.1f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void SceneUI::drawMaterialControls(ObjectState& object) {
		const char* material_names[] = {
			"Space",
			"Milky Way",
			"Limestone"
		};

		ImGui::Combo(
			"Texture",
			&object.material_index,
			material_names,
			static_cast<int>(std::size(material_names))
		);
		ImGui::ColorEdit3("Color", glm::value_ptr(object.color));
		ImGui::ColorEdit3("Specular Color", glm::value_ptr(object.specular_color));
		ImGui::SliderFloat(
			"Shininess", &object.shininess,
			1.0f, 256.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::Checkbox("Texture effect", &object.texture_effect_enabled);
		ImGui::SliderFloat("Effect speed", &object.texture_effect_speed, 0.0f, 3.0f);
		ImGui::SliderFloat("Effect strength", &object.texture_effect_strength, 0.0f, 1.0f);
	}

	void SceneUI::drawAnimationControls() {
		ImGui::Checkbox("Animate", &scene_.animation.enabled);
		ImGui::SliderFloat(
			"Animation Speed", &scene_.animation.speed,
			0.1f, 3.0f, "%.2f rad/s", ImGuiSliderFlags_AlwaysClamp
		);
		ImGui::SliderFloat(
			"Trajectory Size", &scene_.animation.trajectory_size,
			0.1f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp
		);
	}

	void SceneUI::drawObjectsWindow(double time) {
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
            ImGui::SameLine();
            ImGui::RadioButton("Floor", &selected_object, 2);
		}

		// Анимация выбранного объекта продолжается и при свёрнутом окне.
		auto& object = scene_.object_states[selected_object];
		scene_.animateFigure(time, object);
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

	void SceneUI::updateMouseLook(GLFWwindow* window) {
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
			scene_.camera.forward_angles.x += io.MouseDelta.x * mouse_sensitivity;
			scene_.camera.forward_angles.y -= io.MouseDelta.y * mouse_sensitivity;
			scene_.camera.forward_angles.y = glm::clamp(scene_.camera.forward_angles.y, -89.0f, 89.0f);
		}
	}

	void SceneUI::updateCameraMovement() {

		const auto& io = ImGui::GetIO();

		if (io.WantCaptureKeyboard) return;
		const auto& forward = scene_.camera.forward;
		const glm::vec3 world_up{0.0f, 1.0f, 0.0f};
		const glm::vec3 camera_right = glm::normalize(glm::cross(forward, world_up));
		glm::vec3 movement{0.0f};
		if (ImGui::IsKeyDown(ImGuiKey_W)) movement += forward;
		if (ImGui::IsKeyDown(ImGuiKey_S)) movement -= forward;
		if (ImGui::IsKeyDown(ImGuiKey_A)) movement -= camera_right;
		if (ImGui::IsKeyDown(ImGuiKey_D)) movement += camera_right;
		if (ImGui::IsKeyDown(ImGuiKey_Space)) movement.y += 1.0f;
		if (ImGui::IsKeyDown(ImGuiKey_LeftShift)) movement.y -= 1.0f;
		if (glm::dot(movement, movement) > 0.0f) {
			scene_.camera.position += glm::normalize(movement) * camera_speed * io.DeltaTime;
		}
	}

} // namespace application
