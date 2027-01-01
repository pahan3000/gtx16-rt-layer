#include "stages.h"
#include "driver_rt.h"
#include "rt_spv.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
// One hit record for each shader table offset an object can have (64 bytes each).
const uint32_t kRecords = 65536, kRecordSize = 64;

#define CALLS(X) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateRayTracingPipelinesKHR) \
    X(GetRayTracingShaderGroupHandlesKHR) X(CreateBuffer) X(DestroyBuffer) \
    X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) \
    X(MapMemory) X(GetBufferDeviceAddress) X(CmdTraceRaysKHR)

struct Device {
    StagesLog log = nullptr;
    VkDevice handle = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory{};
#define FIELD(n) PFN_vk##n n = nullptr;
    CALLS(FIELD)
#undef FIELD
    PFN_vkCmdBindPipeline bind = nullptr;
    PFN_vkCmdBindDescriptorSets sets = nullptr;
    PFN_vkCmdBindDescriptorSets2KHR sets2 = nullptr, sets2_khr = nullptr;
    PFN_vkCmdDispatch dispatch = nullptr;
    PFN_vkCmdDispatchIndirect indirect = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;
    PFN_vkCmdPushDescriptorSetKHR push_set = nullptr;
    PFN_vkCmdPipelineBarrier full = nullptr;  // the driver's own, for our barriers
    PFN_vkCreateDescriptorSetLayout set_layout = nullptr;
    PFN_vkCreatePipelineLayout pipeline_layout = nullptr;
    PFN_vkCmdPushConstants push = nullptr;
    PFN_vkCmdPushConstants2KHR push2 = nullptr, push2_khr = nullptr;
    PFN_vkCmdPipelineBarrier barrier = nullptr;
    PFN_vkCmdPipelineBarrier2KHR barrier2 = nullptr, barrier2_khr = nullptr;
    unsigned said = 0;  // which kinds were already written to the log
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
};
struct Traced {
    VkPipeline pipeline = VK_NULL_HANDLE;
    Buffer records;  // ray generation, then miss
    VkDeviceAddress hits = 0;
    uint32_t size[3] = {};
};
struct Rays {
    std::unordered_map<VkPipeline, Traced> traced;  // by the game's compute pipeline
    std::unordered_map<VkCommandBuffer, VkPipeline> bound;
    std::unordered_map<std::string, Buffer> tables;  // hit records, by the handle in them
    unsigned made = 0, failed = 0;
    bool off = false;  // the game does something the ray shaders cannot follow
    bool said_trace = false, said_indirect = false;
};

std::mutex g_lock;  // protects everything below
std::unordered_map<void *, Device> g_devices;
std::unordered_map<void *, Rays> g_rays;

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
VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        std::lock_guard<std::mutex> guard(g_lock);
        g_rays[key(cmd)].bound[cmd] = pipeline;
    }
    get(cmd).bind(cmd, point, pipeline);
}

// The game cannot use ray tracing itself (it did not ask for it), so that side is ours: give
// it the same descriptor sets as compute.
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets(VkCommandBuffer cmd, VkPipelineBindPoint point,
        VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet *sets,
        uint32_t offsets, const uint32_t *offset) {
    const Device d = get(cmd);
    d.sets(cmd, point, layout, first, count, sets, offsets, offset);
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE)
        d.sets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout, first, count, sets, offsets, offset);
}

void sets2(VkCommandBuffer cmd, const VkBindDescriptorSetsInfoKHR *info, PFN_vkCmdBindDescriptorSets2KHR next) {
    VkBindDescriptorSetsInfoKHR copy = *info;
    add(copy.stageFlags);
    next(cmd, &copy);
}
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets2(VkCommandBuffer cmd, const VkBindDescriptorSetsInfoKHR *info) {
    sets2(cmd, info, get(cmd).sets2);
}
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets2KHR(VkCommandBuffer cmd, const VkBindDescriptorSetsInfoKHR *info) {
    sets2(cmd, info, get(cmd).sets2_khr);
}

// Pushed descriptors are not copied yet: a game that uses them keeps our search.
VKAPI_ATTR void VKAPI_CALL CmdPushDescriptorSetKHR(VkCommandBuffer cmd, VkPipelineBindPoint point,
        VkPipelineLayout layout, uint32_t set, uint32_t count, const VkWriteDescriptorSet *writes) {
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Rays &r = g_rays[key(cmd)];
        if (!r.off) g_devices[key(cmd)].log("NVIDIA ray tracing: OFF, the game pushes descriptors");
        r.off = true;
    }
    get(cmd).push_set(cmd, point, layout, set, count, writes);
}

void wait(const Device &d, VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    d.full(cmd, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    const Device d = get(cmd);
    Traced t;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Rays &r = g_rays[key(cmd)];
        const auto bound = r.bound.find(cmd);
        if (!r.off && bound != r.bound.end()) {
            const auto found = r.traced.find(bound->second);
            if (found != r.traced.end() && !g_rays_off) t = found->second;
        }
        if (t.pipeline && !r.said_trace) {
            r.said_trace = true;
            d.log("NVIDIA ray tracing: IN USE (%u x %u rays in the first one)", x * t.size[0], y * t.size[1]);
        }
    }
    if (!t.pipeline) return d.dispatch(cmd, x, y, z);
    wait(d, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);
    d.bind(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, t.pipeline);
    const VkStridedDeviceAddressRegionKHR raygen{t.records.address, kRecordSize, kRecordSize},
        miss{t.records.address + kRecordSize, kRecordSize, kRecordSize},
        hit{t.hits, kRecordSize, VkDeviceSize(kRecords) * kRecordSize}, none{};
    d.CmdTraceRaysKHR(cmd, &raygen, &miss, &hit, &none, x * t.size[0], y * t.size[1], z * t.size[2]);
    wait(d, cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

// Not moved yet: the size is only known on the graphics card.
VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize at) {
    const Device d = get(cmd);
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Rays &r = g_rays[key(cmd)];
        const auto bound = r.bound.find(cmd);
        if (bound != r.bound.end() && r.traced.count(bound->second) && !r.said_indirect) {
            r.said_indirect = true;
            d.log("NVIDIA ray tracing: an indirect dispatch keeps our search");
        }
    }
    d.indirect(cmd, buffer, at);
}

void free_buffer(const Device &d, Buffer &b) {
    if (b.buffer) d.DestroyBuffer(d.handle, b.buffer, nullptr);
    if (b.memory) d.FreeMemory(d.handle, b.memory, nullptr);
    b = Buffer{};
}

VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks *alloc) {
    const Device d = get(device);
    Traced t;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Rays &r = g_rays[key(device)];
        const auto found = r.traced.find(pipeline);
        if (found != r.traced.end()) {
            t = found->second;
            r.traced.erase(found);
        }
    }
    if (t.pipeline) d.destroy_pipeline(device, t.pipeline, nullptr);
    free_buffer(d, t.records);
    d.destroy_pipeline(device, pipeline, alloc);
}

// A small buffer the graphics card can trace from, written from here.
bool make_table(const Device &d, VkDeviceSize size, Buffer &out, void **data) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (d.CreateBuffer(d.handle, &info, nullptr, &out.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements need;
    d.GetBufferMemoryRequirements(d.handle, out.buffer, &need);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, need.size, 0};
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool given = false;
    // Video memory first (the card reads this all the time), else normal memory.
    for (const VkMemoryPropertyFlags wanted : {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host})
        for (uint32_t i = 0; i < d.memory.memoryTypeCount && !given; i++) {
            if (!(need.memoryTypeBits >> i & 1) || (d.memory.memoryTypes[i].propertyFlags & wanted) != wanted)
                continue;
            allocate.memoryTypeIndex = i;
            given = d.AllocateMemory(d.handle, &allocate, nullptr, &out.memory) == VK_SUCCESS;
        }
    if (!given || d.BindBufferMemory(d.handle, out.buffer, out.memory, 0) != VK_SUCCESS ||
        d.MapMemory(d.handle, out.memory, 0, size, 0, data) != VK_SUCCESS)
        return false;
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out.buffer};
    out.address = d.GetBufferDeviceAddress(d.handle, &address);
    return out.address != 0;
}
}  // namespace

void stages_device(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                   const VkPhysicalDeviceMemoryProperties &memory, StagesLog log) {
    Device d;
    d.log = log;
    d.handle = device;
    d.memory = memory;
#define LOAD(n) d.n = reinterpret_cast<PFN_vk##n>(gdpa(device, "vk" #n));
    CALLS(LOAD)
#undef LOAD
    d.full = reinterpret_cast<PFN_vkCmdPipelineBarrier>(gdpa(device, "vkCmdPipelineBarrier"));
    std::lock_guard<std::mutex> guard(g_lock);
    g_devices[key(device)] = d;
    g_rays[key(device)] = Rays{};
}

void stages_destroy(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    const auto found = g_devices.find(key(device));
    if (found == g_devices.end()) return;
    const Device &d = found->second;
    Rays &r = g_rays[key(device)];
    for (auto &t : r.traced) {
        d.destroy_pipeline(device, t.second.pipeline, nullptr);
        free_buffer(d, t.second.records);
    }
    for (auto &t : r.tables) free_buffer(d, t.second);
    g_rays.erase(key(device));
    g_devices.erase(found);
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
    HOOK("vkCmdBindPipeline", bind, CmdBindPipeline)
    HOOK("vkCmdBindDescriptorSets", sets, CmdBindDescriptorSets)
    HOOK("vkCmdBindDescriptorSets2", sets2, CmdBindDescriptorSets2)
    HOOK("vkCmdBindDescriptorSets2KHR", sets2_khr, CmdBindDescriptorSets2KHR)
    HOOK("vkCmdPushDescriptorSetKHR", push_set, CmdPushDescriptorSetKHR)
    HOOK("vkCmdDispatch", dispatch, CmdDispatch)
    HOOK("vkCmdDispatchIndirect", indirect, CmdDispatchIndirect)
    HOOK("vkDestroyPipeline", destroy_pipeline, DestroyPipeline)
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

void stages_raygen(VkDevice device, VkPipeline compute, VkPipelineCache cache,
                   const VkComputePipelineCreateInfo &info, const std::vector<uint32_t> &code,
                   const uint32_t size[3]) {
    const Device d = get(device);
    auto count = [&](bool ok) {
        std::lock_guard<std::mutex> guard(g_lock);
        Rays &r = g_rays[key(device)];
        return ok ? ++r.made : ++r.failed;
    };
    if (code.empty() || !d.destroy_pipeline) {
        d.log("NVIDIA version of a ray shader: could NOT be converted (%u failed so far)", count(false));
        return;
    }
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
        ok &= d.CreateShaderModule(device, &module, nullptr, &stages[i].module) == VK_SUCCESS;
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
    Traced t;
    std::memcpy(t.size, size, sizeof(t.size));
    unsigned char handles[3 * 32];
    void *data = nullptr;
    const auto start = std::chrono::steady_clock::now();
    ok = ok &&
         d.CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, cache, 1, &create, nullptr, &t.pipeline) ==
             VK_SUCCESS &&
         d.GetRayTracingShaderGroupHandlesKHR(device, t.pipeline, 0, 3, sizeof(handles), handles) == VK_SUCCESS &&
         make_table(d, 2 * kRecordSize, t.records, &data);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (auto &stage : stages)
        if (stage.module) d.DestroyShaderModule(device, stage.module, nullptr);
    if (ok) {
        std::memcpy(data, handles, 32);
        std::memcpy(static_cast<char *>(data) + kRecordSize, handles + 32, 32);
        const std::string hit(reinterpret_cast<const char *>(handles) + 64, 32);
        std::lock_guard<std::mutex> guard(g_lock);
        Buffer &table = g_rays[key(device)].tables[hit];
        if (!table.address) {
            void *records = nullptr;
            ok = make_table(d, VkDeviceSize(kRecords) * kRecordSize, table, &records);
            for (uint32_t k = 0; ok && k < kRecords; k++) {
                char *record = static_cast<char *>(records) + size_t(k) * kRecordSize;
                std::memcpy(record, hit.data(), 32);
                std::memcpy(record + 32, &k, 4);
            }
        }
        t.hits = table.address;
        if (ok) g_rays[key(device)].traced[compute] = t;
    }
    if (ok) {
        d.log("NVIDIA version of a ray shader: OK in %.1f s (%u OK so far)", seconds, count(true));
        return;
    }
    d.log("NVIDIA version of a ray shader: FAILED (%u failed so far)", count(false));
    if (t.pipeline) d.destroy_pipeline(device, t.pipeline, nullptr);
    Buffer records = t.records;
    free_buffer(d, records);
}
