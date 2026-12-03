#pragma once

#include "graphics_internal.hpp"
#include "render/renderer.hpp"
#include "scene/scene.hpp"
#include "ui/scene_ui.hpp"

namespace application {

class Application {
public:
    explicit Application(const graphics::internal::Context& context);
    ~Application() = default;

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    void update(double time, GLFWwindow* window);
    void render(const graphics::internal::FrameData& fd, float time_seconds);

private:
    Scene scene_;
    SceneUI scene_ui_;
    Renderer renderer_;
};

} // namespace application
