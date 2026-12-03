#include "application.hpp"
#include "render/renderer.hpp"
#include "scene/scene.hpp"
#include "ui/scene_ui.hpp"
#include <exception>
#include <iostream>
#include <optional>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
namespace application {
namespace {
Scene scene;
SceneUI scene_ui(scene);
std::optional<Renderer> renderer;
}
bool initialize() {
    try {
        renderer.emplace(graphics::internal::context, scene);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "Failed to initialize renderer: " << error.what() << '\n';
        return false;
    }
}
void shutdown() { renderer.reset(); }
void update(double time, GLFWwindow* window) {
    if (scene_ui.updateUI(time, window)) renderer->requestSamplerUpdate();
}
void render(const graphics::internal::FrameData& fd) {
    renderer->render(fd, static_cast<float>(glfwGetTime()));
}
}
