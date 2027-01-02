// Keeps the driver's compiled shaders in our own files (VK_KHR_pipeline_binary), one file per shader.
#pragma once
#include <string>
#include <vulkan/vulkan.h>

#ifdef VK_KHR_pipeline_binary
struct ShaderStore {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetPipelineKeyKHR key = nullptr;
    PFN_vkCreatePipelineBinariesKHR create = nullptr;
    PFN_vkGetPipelineBinaryDataKHR data = nullptr;
    PFN_vkDestroyPipelineBinaryKHR destroy = nullptr;
    PFN_vkReleaseCapturedPipelineDataKHR release = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR pipelines = nullptr;
    std::string folder;
    VkPipelineBinaryKeyKHR driver{};  // changes with the driver: old files are then not used
};

bool store_open(ShaderStore &s, VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const std::string &folder);
// Makes the pipeline from its file, or compiles it and writes the file. loaded: no compiling was
// needed. False: this way did not work; the caller makes the pipeline as before.
// name: differs for any two different pipelines. refused: there was a file the driver did not take.
bool store_pipeline(const ShaderStore &s, uint64_t name, const VkRayTracingPipelineCreateInfoKHR &info,
                    VkPipeline &out, bool &loaded, bool &refused);
#endif
