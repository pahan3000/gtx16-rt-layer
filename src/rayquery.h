// Rewrite SPIR-V so that ray query works without hardware support.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Returns false (and leaves "out" alone) if the shader does not use ray query.
// scene = 0: every ray misses (stage 3).
// Otherwise rays are traced against the BVH in the buffer at that address (stage 4).
// A scene binding the program fills with an address in its push data (descriptor heap).
struct PushScene {
    uint32_t set, binding, offset;  // offset: where in the push data the address (or index) is
    // A descriptor table: the address is in the descriptor heap, at
    // heap_offset + index * stride, where the index is in the push data. stride 0: not a table.
    uint32_t heap_offset = 0, stride = 0;
    bool fixed = false;  // the descriptor is always at heap_offset: no push data
};
bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out,
                      uint64_t scene = 0, const std::vector<PushScene> &pushed = {});
