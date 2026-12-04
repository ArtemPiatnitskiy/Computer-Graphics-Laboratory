#include "mesh_data.hpp"

#include <cmath>
#include <numbers>
#include <glm/glm.hpp>

namespace application {

Mesh makeTorus(float R, float r, uint32_t rings, uint32_t sides) {
    Mesh mesh;
    for (uint32_t ring = 0; ring <= rings; ++ring) {
        float u = 2.0f * std::numbers::pi_v<float> * ring / rings;
        for (uint32_t side = 0; side <= sides; ++side) {
            float v = 2.0f * std::numbers::pi_v<float> * side / sides;

            float x = (R + r * std::cos(v)) * std::cos(u);
            float y = (R + r * std::cos(v)) * std::sin(u);
            float z = r * std::sin(v);

            float nx = std::cos(v) * std::cos(u);
            float ny = std::cos(v) * std::sin(u);
            float nz = std::sin(v);

            const float red   = 0.5f * (x / (R + r) + 1.0f);
            const float green = 0.5f * (y / (R + r) + 1.0f);
            const float blue  = 0.5f * (z / r + 1.0f);

            const float tex_u = static_cast<float>(ring) / rings;
            const float tex_v = static_cast<float>(side) / sides;

            mesh.vertices.push_back(
                {
                x, y, z,
                nx, ny, nz,
                red, green, blue,
                tex_u, tex_v
                }
            );

        }
    }

    for (uint32_t ring = 0; ring < rings; ++ring) {
        for (uint32_t side = 0; side < sides; ++side) {
            const uint32_t row_stride = sides + 1;

            const uint32_t a = ring * row_stride + side;
            const uint32_t b = (ring + 1) * row_stride + side;
            const uint32_t c = a + 1;
            const uint32_t d = b + 1;

            mesh.indices.insert(mesh.indices.end(), { a, c, b, c, d, b });
        }
    }

    return mesh;
}

Mesh makeSphere(uint32_t stacks, uint32_t slices) {
    Mesh mesh;
    for (uint32_t row = 0; row <= stacks; ++row) {
            const float phi =
            std::numbers::pi_v<float> * row / stacks;

        for (uint32_t column = 0; column <= slices; ++column) {
            const float theta =
                2.0f * std::numbers::pi_v<float> * column / slices;

            const glm::vec3 n{
                std::sin(phi) * std::cos(theta),
                std::cos(phi),
                std::sin(phi) * std::sin(theta)
            };

            mesh.vertices.push_back(
                {
                    n.x, n.y, n.z,
                    n.x, n.y, n.z,
                    1.0f, 1.0f, 1.0f
                }
            );
        }
    }

    const uint32_t row_width = slices + 1;

    for (uint32_t row = 0; row < stacks; ++row) {
        for (uint32_t column = 0; column < slices; ++column) {
            const uint32_t a = row * row_width + column;
            const uint32_t b = a + row_width;
            const uint32_t c = a + 1;
            const uint32_t d = b + 1;

            if (row != 0) {
                mesh.indices.insert(mesh.indices.end(), {a, c, b});
            }
            if (row + 1 != stacks) {
                mesh.indices.insert(mesh.indices.end(), {c, d, b});
            }
        }
    }
    return mesh;
}

Mesh makeConeLines(uint32_t segments) {
    Mesh mesh;

    mesh.vertices.push_back({
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 1.0f
    });

    for (uint32_t i = 0; i < segments; ++i) {
        const float angle =
            2.0f * std::numbers::pi_v<float> * i / segments;

        mesh.vertices.push_back({
            std::cos(angle), std::sin(angle), 1.0f,
            0.0f, 0.0f, 0.0f,
            1.0f, 1.0f, 1.0f
        });
    }

    for (uint32_t i = 0; i < segments; ++i) {
        const uint32_t a = 1 + i;
        const uint32_t b = 1 + (i + 1) % segments;

        mesh.indices.insert(mesh.indices.end(), {
            a, b,
            0, a
        });
    }

    return mesh;
}

Mesh makePlane(float size) {
    Mesh mesh;

    const float half_size = size * 0.5f;

    mesh.vertices = {
        {-half_size, 0.0f, -half_size, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f},
        { half_size, 0.0f, -half_size, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f},
        { half_size, 0.0f,  half_size, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
        {-half_size, 0.0f,  half_size, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f}
    };

    mesh.indices = {0, 2, 1, 0, 3, 2};
    return mesh;
}

}
