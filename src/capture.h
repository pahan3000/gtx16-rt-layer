// Reads the triangles a program builds into an acceleration structure and makes a BVH of them.
// First version: one object that does not move; the last one built is the one traced.
// Instance transforms are not read yet, and secondary command buffers are not followed.
#pragma once
#include <vulkan/vulkan.h>

struct Capture;
using LogFn = void (*)(const char *, ...);

// Makes the buffer that the shader reads. capture_address is 0 if that failed.
Capture *capture_create(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                        const VkPhysicalDeviceMemoryProperties &memory, LogFn log);
void capture_destroy(Capture *capture);
uint64_t capture_address(const Capture *capture);  // where the shader finds the BVH
// Our version of a device function, or null if we do not watch it.
PFN_vkVoidFunction capture_hook(const char *name);
