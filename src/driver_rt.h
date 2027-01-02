// Runs the game's ray query compute shaders as ray generation shaders, so that the driver's
// own ray tracing does the search. What cannot be moved keeps using our search.
#pragma once
#include "rayquery.h"
#include <atomic>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

using DriverLog = void (*)(const char *, ...);

// F8 in the game (layer.cpp). While true, the game's own compute pipeline runs instead of
// the driver's ray tracing; without our own scene its rays all miss.
extern std::atomic<bool> g_rays_off;

// Before vkCreateDevice: turns on the features we need. False: the program did not ask for
// ray tracing pipelines, so this path stays off. GTX16_DRIVER_RT=0 also turns it off.
bool drv_features(const VkDeviceCreateInfo &info);
void drv_device(VkDevice device, VkPhysicalDevice gpu, PFN_vkGetDeviceProcAddr gdpa,
                const VkPhysicalDeviceMemoryProperties &memory, DriverLog log);
// Without our own scene: a few bytes that hold the address of the program's descriptor heap,
// and the scene it built last. Returns the address to give the shaders as the scene buffer's
// address (heap: kHeapOffset after it), or 0 if that did not work.
uint64_t drv_heap_slot(VkDevice device);
void drv_destroy(VkDevice device);
bool drv_on(VkDevice device);
// Makes the ray tracing version of a compute pipeline, in the background: until it is ready
// the compute pipeline runs as it is. GTX16_DRIVER_WAIT=1: before returning instead.
// code: already made by make_raygen.
void drv_pipeline(VkDevice device, VkPipeline compute, const VkComputePipelineCreateInfo &info,
                  const std::vector<uint32_t> &code, const uint32_t size[3]);
// After drv_features said yes: also turns on VK_KHR_pipeline_binary, if the card has it, so the
// compiled shaders can be kept in our own files. GTX16_OWN_SAVE=0 turns it off.
void drv_save_features(VkDeviceCreateInfo &info, const std::vector<VkExtensionProperties> &has,
                       std::vector<const char *> &names);
PFN_vkVoidFunction drv_hook(VkDevice device, const char *name, PFN_vkVoidFunction below);
void drv_report();
