// Rewrite SPIR-V so that ray query works without hardware support.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Returns false (and leaves "out" alone) if the shader does not use ray query.
// triangle = false: every ray misses (stage 3).
// triangle = true: rays are traced against a fixed test scene with a BVH (stage 4).
bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out,
                      bool triangle = false);
