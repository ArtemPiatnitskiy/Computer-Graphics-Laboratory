#pragma once

#include "../scene/scene.hpp"

struct GLFWwindow;

namespace application {
    class SceneUI {
        public:
            explicit SceneUI(Scene& scene) : scene_(scene) {}

            bool updateUI(double time, GLFWwindow* window);

        private:
            Scene& scene_;

            int selected_object = 0;

            int selected_point_light = 0;

            int selected_spot_light = 0;

            bool mouse_look_enabled = false;

            float camera_speed = 2.0f;

            float mouse_sensitivity = 0.1f; // градусов на единицу смещения мыши

            bool drawSceneWindow();

            void drawObjectsWindow(double time);

            void drawCameraControls();

            void drawAmbientControls();

            void drawDirectionalLightControls();

            void drawPointLightControls();

            void drawSpotAngleControls(SpotLight& light);

            void drawSpotLightControls();

            void drawObjectTransformControls(ObjectState& object);

            void drawMaterialControls(ObjectState& object);

            void drawAnimationControls();

            void updateMouseLook(GLFWwindow* window);

            void updateCameraMovement();

    };
} // namespace application
