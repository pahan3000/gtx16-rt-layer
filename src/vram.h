// What fills video memory: watches the program's allocations, images and ray tracing scenes.
#pragma once
#include <vulkan/vulkan.h>

// Returns our function in place of `next` for the calls we count, else `next`.
PFN_vkVoidFunction vram_hook(VkDevice device, const char *wanted, PFN_vkVoidFunction next,
                             PFN_vkGetDeviceProcAddr gdpa);
// One log line about what fills the memory heap `heap`, of which `used` bytes are in use.
void vram_report(void (*log)(const char *, ...), const VkPhysicalDeviceMemoryProperties &memory,
                 uint32_t heap, uint64_t used);
