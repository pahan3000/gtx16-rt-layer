// Crash tracking: which shader was the card running when it was lost?
// Uses VK_NV_device_diagnostic_checkpoints (NVIDIA). GTX16_CRUMBS=0 turns it off.
#pragma once
#include <vulkan/vulkan.h>

#include <string>

#include "capture.h"

void crumbs_device(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, LogFn log);
void crumbs_forget_device(VkDevice device);
void crumbs_queue(VkDevice device, VkQueue queue);
void crumbs_shader(VkShaderModule module, const uint32_t *code, size_t bytes, bool ray);
void crumbs_forget_shader(VkShaderModule module);
std::string crumbs_stage(const VkPipelineShaderStageCreateInfo &stage);
// traits: see ray_query_traits in rayquery.h.
void crumbs_pipeline(VkPipeline pipeline, const std::string &what, uint32_t traits = 0);
// Every 5 seconds: how often each kind of ray query shader ran.
void crumbs_report();
// The function to hand out in place of "below"; "below" itself if this name is not tracked.
PFN_vkVoidFunction crumbs_hook(VkDevice device, const char *name, PFN_vkVoidFunction below);
// Writes the report to the log. "handle" is the device or one of its queues.
void crumbs_lost(const void *handle, const char *call);
