#include "application.hpp"

namespace application {

Application::Application(const graphics::internal::Context& context)
    : scene_ui_(scene_), renderer_(context, scene_) {}

void Application::update(double time, GLFWwindow* window) {
    if (scene_ui_.updateUI(time, window)) {
        renderer_.requestSamplerUpdate();
    }
}

void Application::render(const graphics::internal::FrameData& fd, float time_seconds) {
    renderer_.render(fd, time_seconds);
}

} // namespace application
