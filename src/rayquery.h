// Stage 3: rewrite SPIR-V so that every ray query answers "no hit".
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Returns false (and leaves "out" alone) if the shader does not use ray query.
bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out);
