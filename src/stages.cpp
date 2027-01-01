#include "stages.h"
#include "rt_spv.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {
struct Device {
    StagesLog log = nullptr;
    PFN_vkCreateDescriptorSetLayout set_layout = nullptr;
    PFN_vkCreatePipelineLayout pipeline_layout = nullptr;
    PFN_vkCmdPushConstants push = nullptr;
    PFN_vkCmdPushConstants2KHR push2 = nullptr, push2_khr = nullptr;
    PFN_vkCmdPipelineBarrier barrier = nullptr;
    PFN_vkCmdPipelineBarrier2KHR barrier2 = nullptr, barrier2_khr = nullptr;
    unsigned said = 0;  // which kinds were already written to the log
};

std::mutex g_lock;
std::unordered_map<void *, Device> g_devices;

// A device and its command buffers share the same first pointer.
void *key(const void *handle) { return *static_cast<void *const *>(handle); }

// A copy, so that the program's call below runs without the lock.
Device get(const void *handle) {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_devices[key(handle)];
}

void say(const void *handle, unsigned kind, const char *what) {
    std::lock_guard<std::mutex> guard(g_lock);
    Device &d = g_devices[key(handle)];
    if (d.said & kind) return;
    d.said |= kind;
    d.log("game settings for NVIDIA ray tracing: %s changed", what);
}

bool add(VkShaderStageFlags &stages) {
    if (!(stages & VK_SHADER_STAGE_COMPUTE_BIT)) return false;
    stages |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    return true;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorSetLayout(VkDevice device,
        const VkDescriptorSetLayoutCreateInfo *info, const VkAllocationCallbacks *alloc,
        VkDescriptorSetLayout *out) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(info->pBindings, info->pBindings + info->bindingCount);
    bool changed = false;
    for (auto &b : bindings) changed |= add(b.stageFlags);
    VkDescriptorSetLayoutCreateInfo copy = *info;
    copy.pBindings = bindings.data();
    if (changed) say(device, 1, "descriptor layouts");
    return get(device).set_layout(device, &copy, alloc, out);
}

VKAPI_ATTR VkResult VKAPI_CALL CreatePipelineLayout(VkDevice device,
        const VkPipelineLayoutCreateInfo *info, const VkAllocationCallbacks *alloc,
        VkPipelineLayout *out) {
    std::vector<VkPushConstantRange> ranges(info->pPushConstantRanges,
                                            info->pPushConstantRanges + info->pushConstantRangeCount);
    bool changed = false;
    for (auto &r : ranges) changed |= add(r.stageFlags);
    VkPipelineLayoutCreateInfo copy = *info;
    copy.pPushConstantRanges = ranges.data();
    if (changed) say(device, 2, "pipeline layouts");
    return get(device).pipeline_layout(device, &copy, alloc, out);
}

// Vulkan wants the same stages here as in the layout's ranges.
VKAPI_ATTR void VKAPI_CALL CmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
        VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void *values) {
    if (add(stages)) say(cmd, 4, "push constants");
    get(cmd).push(cmd, layout, stages, offset, size, values);
}

void push2(VkCommandBuffer cmd, const VkPushConstantsInfoKHR *info, PFN_vkCmdPushConstants2KHR next) {
    VkPushConstantsInfoKHR copy = *info;
    if (add(copy.stageFlags)) say(cmd, 4, "push constants");
    next(cmd, &copy);
}
VKAPI_ATTR void VKAPI_CALL CmdPushConstants2(VkCommandBuffer cmd, const VkPushConstantsInfoKHR *info) {
    push2(cmd, info, get(cmd).push2);
}
VKAPI_ATTR void VKAPI_CALL CmdPushConstants2KHR(VkCommandBuffer cmd, const VkPushConstantsInfoKHR *info) {
    push2(cmd, info, get(cmd).push2_khr);
}

// Whatever waits for, or is waited on by, compute shaders must also do so for ray shaders.
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src,
        VkPipelineStageFlags dst, VkDependencyFlags flags, uint32_t memory_count,
        const VkMemoryBarrier *memory, uint32_t buffer_count, const VkBufferMemoryBarrier *buffers,
        uint32_t image_count, const VkImageMemoryBarrier *images) {
    if ((src | dst) & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) say(cmd, 8, "barriers");
    if (src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) src |= VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    if (dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) dst |= VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    get(cmd).barrier(cmd, src, dst, flags, memory_count, memory, buffer_count, buffers, image_count, images);
}

template <typename T> std::vector<T> widen(const T *list, uint32_t count, bool &changed) {
    std::vector<T> out(list, list + count);
    for (auto &b : out) {
        if (b.srcStageMask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR) {
            b.srcStageMask |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
            changed = true;
        }
        if (b.dstStageMask & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR) {
            b.dstStageMask |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
            changed = true;
        }
    }
    return out;
}

void barrier2(VkCommandBuffer cmd, const VkDependencyInfoKHR *info, PFN_vkCmdPipelineBarrier2KHR next) {
    bool changed = false;
    const auto memory = widen(info->pMemoryBarriers, info->memoryBarrierCount, changed);
    const auto buffers = widen(info->pBufferMemoryBarriers, info->bufferMemoryBarrierCount, changed);
    const auto images = widen(info->pImageMemoryBarriers, info->imageMemoryBarrierCount, changed);
    VkDependencyInfoKHR copy = *info;
    copy.pMemoryBarriers = memory.data();
    copy.pBufferMemoryBarriers = buffers.data();
    copy.pImageMemoryBarriers = images.data();
    if (changed) say(cmd, 8, "barriers");
    next(cmd, &copy);
}
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfoKHR *info) {
    barrier2(cmd, info, get(cmd).barrier2);
}
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2KHR(VkCommandBuffer cmd, const VkDependencyInfoKHR *info) {
    barrier2(cmd, info, get(cmd).barrier2_khr);
}
}  // namespace

void stages_device(VkDevice device, StagesLog log) {
    std::lock_guard<std::mutex> guard(g_lock);
    g_devices[key(device)] = Device{};
    g_devices[key(device)].log = log;
}

void stages_destroy(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    g_devices.erase(key(device));
}

PFN_vkVoidFunction stages_hook(VkDevice device, const char *name, PFN_vkVoidFunction next) {
    if (!next) return next;
    std::lock_guard<std::mutex> guard(g_lock);
    const auto found = g_devices.find(key(device));
    if (found == g_devices.end()) return next;
    Device &d = found->second;
#define HOOK(wanted, field, ours)                              \
    if (!std::strcmp(name, wanted)) {                          \
        d.field = reinterpret_cast<decltype(d.field)>(next);   \
        return reinterpret_cast<PFN_vkVoidFunction>(ours);     \
    }
    HOOK("vkCreateDescriptorSetLayout", set_layout, CreateDescriptorSetLayout)
    HOOK("vkCreatePipelineLayout", pipeline_layout, CreatePipelineLayout)
    HOOK("vkCmdPushConstants", push, CmdPushConstants)
    HOOK("vkCmdPushConstants2", push2, CmdPushConstants2)
    HOOK("vkCmdPushConstants2KHR", push2_khr, CmdPushConstants2KHR)
    HOOK("vkCmdPipelineBarrier", barrier, CmdPipelineBarrier)
    HOOK("vkCmdPipelineBarrier2", barrier2, CmdPipelineBarrier2)
    HOOK("vkCmdPipelineBarrier2KHR", barrier2_khr, CmdPipelineBarrier2KHR)
#undef HOOK
    return next;
}

void stages_try_raygen(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, VkPipelineCache cache,
                       const VkComputePipelineCreateInfo &info, const std::vector<uint32_t> &code,
                       StagesLog log) {
    static std::atomic<unsigned> made{0}, failed{0};
    if (code.empty()) {
        log("NVIDIA version of a ray shader: could NOT be converted (%u failed so far)", ++failed);
        return;
    }
#define LOAD(n) auto n = reinterpret_cast<PFN_vk##n>(gdpa(device, "vk" #n))
    LOAD(CreateShaderModule);
    LOAD(DestroyShaderModule);
    LOAD(CreateRayTracingPipelinesKHR);
    LOAD(DestroyPipeline);
#undef LOAD
    if (!CreateShaderModule || !DestroyShaderModule || !CreateRayTracingPipelinesKHR || !DestroyPipeline)
        return;
    // Ray generation (the game's shader), miss, closest hit, any hit.
    const uint32_t *words[4] = {code.data(), kMissSpv, kHitSpv, kSeenSpv};
    const size_t bytes[4] = {code.size() * 4, sizeof(kMissSpv), sizeof(kHitSpv), sizeof(kSeenSpv)};
    const VkShaderStageFlagBits kinds[4] = {VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
                                            VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
                                            VK_SHADER_STAGE_ANY_HIT_BIT_KHR};
    VkPipelineShaderStageCreateInfo stages[4]{};
    bool ok = true;
    for (int i = 0; i < 4; i++) {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = bytes[i];
        module.pCode = words[i];
        stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[i].stage = kinds[i];
        stages[i].pName = i ? "main" : info.stage.pName;
        ok &= CreateShaderModule(device, &module, nullptr, &stages[i].module) == VK_SUCCESS;
    }
    stages[0].pSpecializationInfo = info.stage.pSpecializationInfo;
    VkRayTracingShaderGroupCreateInfoKHR groups[3];
    for (uint32_t k = 0; k < 3; k++) {
        groups[k] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
        groups[k].type = k < 2 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR
                               : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        groups[k].generalShader = k < 2 ? k : VK_SHADER_UNUSED_KHR;
        groups[k].closestHitShader = k < 2 ? VK_SHADER_UNUSED_KHR : 2;
        groups[k].anyHitShader = k < 2 ? VK_SHADER_UNUSED_KHR : 3;
        groups[k].intersectionShader = VK_SHADER_UNUSED_KHR;
    }
    VkRayTracingPipelineCreateInfoKHR create{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
    create.stageCount = 4;
    create.pStages = stages;
    create.groupCount = 3;
    create.pGroups = groups;
    create.maxPipelineRayRecursionDepth = 1;
    create.layout = info.layout;  // the game's own
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult result = VK_ERROR_INITIALIZATION_FAILED;
    const auto start = std::chrono::steady_clock::now();
    if (ok)
        result = CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, cache, 1, &create, nullptr, &pipeline);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (result == VK_SUCCESS)
        log("NVIDIA version of a ray shader: OK in %.1f s (%u OK so far)", seconds, ++made);
    else
        log("NVIDIA version of a ray shader: FAILED, result %d (%u failed so far)", (int)result, ++failed);
    if (pipeline) DestroyPipeline(device, pipeline, nullptr);
    for (auto &stage : stages)
        if (stage.module) DestroyShaderModule(device, stage.module, nullptr);
}
