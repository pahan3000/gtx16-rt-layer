// For games that only ask for ray query: lets the game's "compute" settings also count for ray
// tracing shaders, so that its shaders can later run on the driver's ray tracing.
#pragma once
#include <vulkan/vulkan.h>

using StagesLog = void (*)(const char *, ...);

// Only for devices where the layer itself turned ray tracing pipelines on.
void stages_device(VkDevice device, StagesLog log);
void stages_destroy(VkDevice device);
// Returns the function to give the program. next: what it would have got without this.
PFN_vkVoidFunction stages_hook(VkDevice device, const char *name, PFN_vkVoidFunction next);
