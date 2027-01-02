// Rewrite SPIR-V so that ray query works without hardware support.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Where in the first scene buffer the descriptor heap's address is: the entry after the table of
// scenes (kTable and kScenes in src/trace.comp).
const uint64_t kHeapOffset = (1u + 1572864u * 12u + 65536u * 6u + 1u + 4u) * 16ull;

// Returns false (and leaves "out" alone) if the shader does not use ray query.
// scene = 0: every ray misses (stage 3).
// Otherwise rays are traced against the BVH in the buffer at that address (stage 4).
// A scene binding the program fills with an address in its push data (descriptor heap).
struct PushScene {
    uint32_t set, binding, offset;  // offset: where in the push data the address (or index) is
    // A descriptor table: the address is in the descriptor heap, at
    // heap_offset + index * stride, where the index is in the push data. stride 0: not a table.
    uint32_t heap_offset = 0, stride = 0;
};
bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out,
                      uint64_t scene = 0, const std::vector<PushScene> &pushed = {}, bool driver = false);

// Turns a compute shader, already rewritten with driver = true, into a ray generation shader.
// size: its group size, to work out how many rays a dispatch starts. False: cannot be moved.
bool make_raygen(std::vector<uint32_t> &code, uint32_t size[3]);

// Could a ray query shader be moved to the driver's own ray tracing (a ray generation
// shader)? 0: it does not use ray query. Otherwise kRayQueryUsed plus what stands out.
enum : uint32_t {
    kRayQueryUsed = 1,
    kNotCompute = 2,     // cannot move: only compute shaders can
    kSharedMemory = 4,   // cannot move: ray generation shaders have no shared memory
    kGroupBarrier = 8,   // cannot move: nor can their threads wait for each other
    kWaveOps = 16,       // may behave differently
    kDecidesHits = 32,   // needs an extra any-hit or intersection shader
};
uint32_t ray_query_traits(const uint32_t *code, size_t bytes);
