#pragma once

#include <cstdint>
#include <vector>

namespace application {
struct Vertex {
        float x, y, z, nx, ny, nz;
        float red, green, blue;
        float tex_u = 0.0f;
        float tex_v = 0.0f;
    };
struct Mesh {
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
    };

Mesh makeTorus(float R, float r, uint32_t rings, uint32_t sides);

Mesh makeSphere(uint32_t stacks, uint32_t slices);

Mesh makeConeLines(uint32_t segments);

Mesh makePlane(float size = 1.0f); // size — полная длина стороны квадрата

} // namespace application
