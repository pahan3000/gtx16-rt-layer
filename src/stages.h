// For games that only ask for ray query: lets the game's "compute" settings also count for ray
// tracing shaders, so that its shaders can later run on the driver's ray tracing.
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>

using StagesLog = void (*)(const char *, ...);

// Only for devices where the layer itself turned ray tracing pipelines on.
void stages_device(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                   const VkPhysicalDeviceMemoryProperties &memory, StagesLog log);
void stages_destroy(VkDevice device);
// Returns the function to give the program. next: what it would have got without this.
PFN_vkVoidFunction stages_hook(VkDevice device, const char *name, PFN_vkVoidFunction next);
// Builds the ray tracing version of one of the game's compute pipelines. From then on the
// game's vkCmdDispatch with that pipeline runs it instead. code and size: from make_raygen,
// code empty if the shader could not be moved.
void stages_raygen(VkDevice device, VkPipeline compute, VkPipelineCache cache,
                   const VkComputePipelineCreateInfo &info, const std::vector<uint32_t> &code,
                   const uint32_t size[3]);
