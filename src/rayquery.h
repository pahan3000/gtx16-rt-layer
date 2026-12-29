// Rewrite SPIR-V so that ray query works without hardware support.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Returns false (and leaves "out" alone) if the shader does not use ray query.
// scene = 0: every ray misses (stage 3).
// Otherwise rays are traced against the BVH in the buffer at that address (stage 4).
bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out,
                      uint64_t scene = 0);
