// The speed test's rays once more through the driver's own ray tracing pipeline, to see how far
// our search is from it. Included by bench.h.
#pragma once
#include "bench_rchit.h"
#include "bench_rgen.h"
#include "bench_rmiss.h"
#include "messy_rgen.h"

// The best time in ms for 512 x 512 rays, or -1 if this could not run. hits: how many rays hit.
template <class Input>
static double run_driver_rays(VkDevice device, VkPhysicalDevice gpu, VkPipelineLayout layout,
                              VkDescriptorSet set, uint32_t family, VkInstance instance,
                              PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                              VkQueryPool times, double ms_per_tick, float *result, Input input,
                              uint32_t &hits, bool messy) {
#define D(name) auto name = (PFN_##name)gdpa(device, #name)
    D(vkCreateShaderModule); D(vkDestroyShaderModule); D(vkCreateRayTracingPipelinesKHR);
    D(vkGetRayTracingShaderGroupHandlesKHR); D(vkDestroyPipeline); D(vkCreateCommandPool);
    D(vkDestroyCommandPool); D(vkAllocateCommandBuffers); D(vkBeginCommandBuffer);
    D(vkEndCommandBuffer); D(vkCmdBindPipeline); D(vkCmdBindDescriptorSets); D(vkCmdTraceRaysKHR);
    D(vkCmdPipelineBarrier); D(vkCmdResetQueryPool); D(vkCmdWriteTimestamp); D(vkGetDeviceQueue);
    D(vkQueueSubmit); D(vkQueueWaitIdle); D(vkGetQueryPoolResults);
#undef D
    auto properties = (PFN_vkGetPhysicalDeviceProperties2)gipa(instance, "vkGetPhysicalDeviceProperties2");
    if (!vkCreateRayTracingPipelinesKHR || !vkCmdTraceRaysKHR || !properties) return -1;
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR table{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &table};
    properties(gpu, &props);

    const struct { const uint32_t *code; size_t size; VkShaderStageFlagBits stage; } code[3] = {
        {messy ? kMessyRaygen : kBenchRaygen, messy ? sizeof(kMessyRaygen) : sizeof(kBenchRaygen),
         VK_SHADER_STAGE_RAYGEN_BIT_KHR},
        {kBenchMiss, sizeof(kBenchMiss), VK_SHADER_STAGE_MISS_BIT_KHR},
        {kBenchHit, sizeof(kBenchHit), VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR}};
    VkPipelineShaderStageCreateInfo stages[3];
    VkRayTracingShaderGroupCreateInfoKHR groups[3];
    for (uint32_t i = 0; i < 3; i++) {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = code[i].size;
        module.pCode = code[i].code;
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[i].stage = code[i].stage;
        stages[i].pName = "main";
        if (vkCreateShaderModule(device, &module, nullptr, &stages[i].module) != VK_SUCCESS) return -1;
        groups[i] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
        groups[i].type = i == 2 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR
                                : VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
        groups[i].generalShader = i == 2 ? VK_SHADER_UNUSED_KHR : i;
        groups[i].closestHitShader = i == 2 ? i : VK_SHADER_UNUSED_KHR;
        groups[i].anyHitShader = groups[i].intersectionShader = VK_SHADER_UNUSED_KHR;
    }
    VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    info.stageCount = info.groupCount = 3;
    info.pStages = stages;
    info.pGroups = groups;
    info.maxPipelineRayRecursionDepth = 1;
    info.layout = layout;
    VkPipeline pipeline;
    if (vkCreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr,
                                       &pipeline) != VK_SUCCESS)
        return -1;

    // The shader table: one aligned record each for raygen, miss and hit.
    const uint32_t size = table.shaderGroupHandleSize;
    const uint32_t step = (size + table.shaderGroupBaseAlignment - 1) /
                          table.shaderGroupBaseAlignment * table.shaderGroupBaseAlignment;
    VkDeviceAddress at = 0;
    uint8_t *records = (uint8_t *)input(step * 4, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, &at);
    std::vector<uint8_t> handles(size * 3);
    if (!records || vkGetRayTracingShaderGroupHandlesKHR(device, pipeline, 0, 3, handles.size(),
                                                         handles.data()) != VK_SUCCESS)
        return -1;
    const VkDeviceAddress first = (at + step - 1) / step * step;
    for (uint32_t i = 0; i < 3; i++)
        std::memcpy(records + (first - at) + i * step, handles.data() + i * size, size);
    const VkStridedDeviceAddressRegionKHR raygen{first, step, step}, miss{first + step, step, step},
        hit{first + 2 * step, step, step}, none{};

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = family;
    VkCommandPool commands;
    if (vkCreateCommandPool(device, &cpci, nullptr, &commands) != VK_SUCCESS) return -1;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = commands;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (vkAllocateCommandBuffers(device, &cbai, &cmd) != VK_SUCCESS ||
        vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS)
        return -1;
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdResetQueryPool(cmd, times, 0, 2);
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout, 0, 1, &set, 0, nullptr);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, 0);
    vkCmdTraceRaysKHR(cmd, &raygen, &miss, &hit, &none, 512, 512, 1);
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, 1);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    double best = 1e30;
    for (int frame = 0; frame < 10; frame++) {
        for (uint32_t i = 0; i < 512 * 512; i++) result[i] = -1.0f;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        uint64_t stamp[2];
        if (vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS ||
            vkQueueWaitIdle(queue) != VK_SUCCESS ||
            vkGetQueryPoolResults(device, times, 0, 2, sizeof(stamp), stamp, 8,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
            return -1;
        const double took = double(stamp[1] - stamp[0]) * ms_per_tick;
        if (took < best) best = took;
    }
    hits = 0;
    for (uint32_t i = 0; i < 512 * 512; i++) hits += result[i] > 0.0f;
    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    for (auto &stage : stages) vkDestroyShaderModule(device, stage.module, nullptr);
    return best;
}
