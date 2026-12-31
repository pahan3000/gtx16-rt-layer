// Reads the triangles and placed objects a program builds into acceleration structures and
// makes one BVH of the whole scene. Not done yet: instance masks and numbers, several scenes
// secondary command buffers, and keeping the BVH unchanged while the GPU still reads it.
#pragma once
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

struct Capture;
using LogFn = void (*)(const char *, ...);

// Makes the buffer that the shader reads. capture_address is 0 if that failed.
Capture *capture_create(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                        const VkPhysicalDeviceMemoryProperties &memory, float tick, LogFn log,
                        uint32_t family, PFN_vkSetDeviceLoaderData set_loader_data);
void capture_destroy(Capture *capture);
void capture_report(Capture *capture);  // logs what the rays did since the last call
uint64_t capture_address(const Capture *capture);  // where the shader finds the BVH
void capture_keep_address(const Capture *capture, PFN_vkGetDeviceProcAddr gdpa);  // for the next run
// Our version of a device function, or null if we do not watch it.
PFN_vkVoidFunction capture_hook(const char *name);
