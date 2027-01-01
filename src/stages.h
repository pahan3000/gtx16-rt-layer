// For games that only ask for ray query: lets the game's "compute" settings also count for ray
// tracing shaders, so that its shaders can later run on the driver's ray tracing.
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>

using StagesLog = void (*)(const char *, ...);

// Only for devices where the layer itself turned ray tracing pipelines on.
void stages_device(VkDevice device, StagesLog log);
void stages_destroy(VkDevice device);
// Returns the function to give the program. next: what it would have got without this.
PFN_vkVoidFunction stages_hook(VkDevice device, const char *name, PFN_vkVoidFunction next);
// Builds the ray tracing version of one of the game's compute pipelines, to see that the driver
// accepts it, and throws it away again: nothing runs it yet. code: made by make_raygen,
// empty if the shader could not be moved.
void stages_try_raygen(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, VkPipelineCache cache,
                       const VkComputePipelineCreateInfo &info, const std::vector<uint32_t> &code,
                       StagesLog log);
