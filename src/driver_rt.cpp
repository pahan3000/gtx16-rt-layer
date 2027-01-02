#include "driver_rt.h"
#include "scenes.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "rt_spv.h"
#include "stable.h"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef VK_EXT_descriptor_heap
#include "shader_store.h"
namespace {
// One hit record for each shader table offset an object can have (64 bytes each).
const uint32_t kRecords = 65536, kRecordSize = 64;
const uint32_t kSlots = 4096;  // indirect sizes: used in turn
// Without our own scene, a small table laid out like the end of our scene buffer: the mark of
// the main scene, 4 entries (address, mark), then the heap's address.
const uint32_t kTableBytes = 5 * 16, kHeapBytes = 16;

#define CALLS(X) \
    X(CreatePipelineCache) X(DestroyPipelineCache) X(GetPipelineCacheData) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateRayTracingPipelinesKHR) \
    X(CreateComputePipelines) X(DestroyPipeline) X(GetRayTracingShaderGroupHandlesKHR) \
    X(GetRayTracingShaderGroupStackSizeKHR) \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) \
    X(BindBufferMemory) X(MapMemory) X(GetBufferDeviceAddress) X(CmdBindPipeline) X(CmdDispatch) \
    X(CmdPushDataEXT) X(CmdPipelineBarrier) X(CmdUpdateBuffer) X(CmdBindResourceHeapEXT) X(GetAccelerationStructureDeviceAddressKHR) \
    X(CmdBuildAccelerationStructuresKHR) X(CmdTraceRaysKHR) X(CmdTraceRaysIndirectKHR)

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
struct Bound {
    VkPipeline compute = VK_NULL_HANDLE, rays = VK_NULL_HANDLE;
    std::vector<char> data;  // the program's push data
};
// What is needed to make one ray tracing version later: after vkCreateComputePipelines returns,
// the program may free everything its pointers led to, so own() copies it.
struct Job {
    VkPipeline compute = VK_NULL_HANDLE;
    uint64_t id = 0;  // handles get reused: says if this is still the same pipeline
    std::vector<uint32_t> code;
    uint32_t size[3] = {};
    VkPipelineShaderStageCreateInfo stage{};
    VkShaderDescriptorSetAndBindingMappingInfoEXT mapping{};
    bool mapped = false;
    std::string name;
    VkSpecializationInfo special{};
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<char> values;
    std::vector<VkDescriptorSetAndBindingMappingEXT> mappings;
    std::deque<VkSamplerCreateInfo> samplers;
};

struct Device {
    VkDevice handle = VK_NULL_HANDLE;
    DriverLog log = nullptr;
    PFN_vkGetDeviceProcAddr get = nullptr;
    VkPhysicalDeviceMemoryProperties memory{};
#define FIELD(n) PFN_vk##n n = nullptr;
    CALLS(FIELD)
#undef FIELD
    // The next one in line for the program's own calls.
    PFN_vkBeginCommandBuffer begin = nullptr;
    PFN_vkCmdBindPipeline bind = nullptr;
    PFN_vkCmdPushDataEXT push = nullptr;
    PFN_vkCmdDispatch dispatch = nullptr;
    PFN_vkCmdDispatchIndirect indirect = nullptr;
#ifdef VK_KHR_device_address_commands
    PFN_vkCmdDispatchIndirect2KHR indirect2 = nullptr;
#endif
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkCmdBindResourceHeapEXT bind_heap = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR build = nullptr;
    SceneList scenes;      // what the program built, as written to the table
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkDestroyPipeline destroy_pipeline = nullptr;

    VkShaderModule hit = VK_NULL_HANDLE, seen = VK_NULL_HANDLE, miss = VK_NULL_HANDLE;
    VkPipeline groups = VK_NULL_HANDLE;
    Buffer sizes, heap;  // heap: only without our own scene
    uint32_t slot = 0;
    // Hit tables by the handle in them: pipelines with the same handle share one.
    std::unordered_map<std::string, Buffer> tables;
    std::unordered_map<VkPipeline, Traced> traced;
    std::unordered_map<VkCommandBuffer, Bound> bound;
    std::unordered_set<VkBuffer> addressable;
    unsigned made = 0, failed = 0;
    // Built shaders, kept in a file: the driver did not reuse them by itself.
    VkPipelineCache cache = VK_NULL_HANDLE;
    unsigned saved = 0, reused = 0;  // made when last saved; how many the cache had
    double busy = 0;               // seconds the driver spent building them
#ifdef VK_KHR_pipeline_binary
    ShaderStore store;
    bool own_save = false;
#endif
    // Making them in the background.
    std::deque<std::unique_ptr<Job>> queue;
    std::unordered_map<VkPipeline, uint64_t> pending;  // not ready yet: the job's id
    uint64_t jobs = 0;
    uint64_t print = 0;  // of all rewritten shaders: equal in two runs if they are the same
    unsigned workers = 0;
    bool stopping = false;
    std::chrono::steady_clock::time_point since;  // when the first worker started
    unsigned long long early = 0;  // dispatches that did not wait for their version
    unsigned long long direct = 0, from_buffer = 0, kept = 0;
};

const unsigned kWorkers = 2;  // leaves most of the processor to the program
// The device lets us ask for a pipeline only if it needs no compiling.
std::atomic<bool> g_can_ask{false};
std::atomic<bool> g_binaries{false};  // VK_KHR_pipeline_binary is on

std::mutex g_lock;  // protects everything below
std::condition_variable g_idle;  // a worker ended
std::unordered_map<void *, Device> g_devices;

void *key(const void *handle) { return *static_cast<void *const *>(handle); }
Device *find(const void *handle) {
    const auto found = g_devices.find(key(handle));
    return found == g_devices.end() ? nullptr : &found->second;
}

bool make_buffer(Device &d, VkDeviceSize size, VkBufferUsageFlags usage, bool mapped, Buffer &out,
                 void **data, Stable *stable = nullptr) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if ((stable ? stable->create(d.CreateBuffer, d.handle, info, &out.buffer)
                : d.CreateBuffer(d.handle, &info, nullptr, &out.buffer)) != VK_SUCCESS)
        return false;
    VkMemoryRequirements need;
    d.GetBufferMemoryRequirements(d.handle, out.buffer, &need);
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags, need.size, 0};
    // The graphics card reads these while tracing, so video memory first, also for the ones we
    // write from here. That part of video memory is small: if it is full, use normal memory.
    const VkMemoryPropertyFlags wanted[2] = {
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | (mapped ? host : 0),
        mapped ? host : VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    bool given = false;
    for (int pass = 0; pass < 2 && !given; pass++)
        for (uint32_t i = 0; i < d.memory.memoryTypeCount && !given; i++) {
            if (!(need.memoryTypeBits >> i & 1) ||
                (d.memory.memoryTypes[i].propertyFlags & wanted[pass]) != wanted[pass])
                continue;
            allocate.memoryTypeIndex = i;
            given = (stable ? stable->allocate(d.AllocateMemory, d.handle, allocate, flags, &out.memory)
                            : d.AllocateMemory(d.handle, &allocate, nullptr, &out.memory)) == VK_SUCCESS;
        }
    if (given && size >= kRecords * kRecordSize)
        d.log("driver ray tracing: hit table in %s memory",
              d.memory.memoryTypes[allocate.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                  ? "video" : "normal");
    if (!given ||
        d.BindBufferMemory(d.handle, out.buffer, out.memory, 0) != VK_SUCCESS ||
        (mapped && d.MapMemory(d.handle, out.memory, 0, size, 0, data) != VK_SUCCESS))
        return false;
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out.buffer};
    out.address = d.GetBufferDeviceAddress(d.handle, &address);
    return out.address != 0;
}

void free_buffer(Device &d, Buffer &b) {
    if (b.buffer) d.DestroyBuffer(d.handle, b.buffer, nullptr);
    if (b.memory) d.FreeMemory(d.handle, b.memory, nullptr);
    b = Buffer{};
}

VkShaderModule make_module(Device &d, const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = bytes;
    info.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    return d.CreateShaderModule(d.handle, &info, nullptr, &module) == VK_SUCCESS ? module : VK_NULL_HANDLE;
}

void barrier(const Device &d, VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to) {
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    d.CmdPipelineBarrier(cmd, from, to, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

// The ray tracing version of the bound compute pipeline, or null. Call with g_lock held.
const Traced *wanted(Device &d, VkCommandBuffer cmd) {
    if (g_rays_off) return nullptr;
    const auto bound = d.bound.find(cmd);
    if (bound == d.bound.end()) return nullptr;
    const auto found = d.traced.find(bound->second.compute);
    if (found != d.traced.end()) return &found->second;
    if (d.pending.count(bound->second.compute)) d.early++;
    return nullptr;
}

// indirect = 0: trace x * y * z groups. Otherwise the group counts are at that address.
void trace(Device &d, VkCommandBuffer cmd, const Traced &t, uint32_t x, uint32_t y, uint32_t z,
           VkDeviceAddress indirect) {
    Bound &b = d.bound[cmd];
    static bool said = false;
    if (!said) d.log("driver ray tracing: first dispatch traced (%s)", indirect ? "indirect" : "direct");
    said = true;
    VkDeviceAddress size_at = 0;
    if (indirect) {
        const uint32_t at = d.slot++ % kSlots * 16;
        size_at = d.sizes.address + at;
        struct { uint64_t from, to; uint32_t size[3]; } push{indirect, size_at, {t.size[0], t.size[1], t.size[2]}};
        VkPushDataInfoEXT info{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        info.data.address = &push;
        info.data.size = 28;
        barrier(d, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        d.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.groups);
        d.CmdPushDataEXT(cmd, &info);
        d.CmdDispatch(cmd, 1, 1, 1);
        // Put the program's pipeline and push data back.
        d.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b.compute);
        if (!b.data.empty()) {
            info.data.address = b.data.data();
            info.data.size = b.data.size() & ~size_t(3);
            d.CmdPushDataEXT(cmd, &info);
        }
    }
    // The program's barriers only speak of compute shaders, so wait for everything.
    barrier(d, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    d.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, t.pipeline);
    const VkStridedDeviceAddressRegionKHR raygen{t.records.address, kRecordSize, kRecordSize},
        miss{t.records.address + kRecordSize, kRecordSize, kRecordSize},
        hit{t.hits, kRecordSize, VkDeviceSize(kRecords) * kRecordSize}, none{};
    if (indirect)
        d.CmdTraceRaysIndirectKHR(cmd, &raygen, &miss, &hit, &none, size_at);
    else
        d.CmdTraceRaysKHR(cmd, &raygen, &miss, &hit, &none, x * t.size[0], y * t.size[1], z * t.size[2]);
    barrier(d, cmd, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    if (b.rays) d.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, b.rays);
}

VKAPI_ATTR VkResult VKAPI_CALL BeginCommandBuffer(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
    PFN_vkBeginCommandBuffer next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(cmd);
        d.bound.erase(cmd);
        next = d.begin;
    }
    return next(cmd, info);
}

VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    PFN_vkCmdBindPipeline next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(cmd);
        if (point == VK_PIPELINE_BIND_POINT_COMPUTE) d.bound[cmd].compute = pipeline;
        if (point == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) d.bound[cmd].rays = pipeline;
        next = d.bind;
    }
    next(cmd, point, pipeline);
}

VKAPI_ATTR void VKAPI_CALL CmdPushDataEXT(VkCommandBuffer cmd, const VkPushDataInfoEXT *info) {
    PFN_vkCmdPushDataEXT next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(cmd);
        std::vector<char> &data = d.bound[cmd].data;
        if (data.size() < info->offset + info->data.size) data.resize(info->offset + info->data.size);
        std::memcpy(data.data() + info->offset, info->data.address, info->data.size);
        next = d.push;
    }
    next(cmd, info);
}

VKAPI_ATTR void VKAPI_CALL CmdBindResourceHeapEXT(VkCommandBuffer cmd, const VkBindHeapInfoEXT *info) {
    std::lock_guard<std::mutex> guard(g_lock);
    Device &d = *find(cmd);
    d.bind_heap(cmd, info);
    if (!d.heap.buffer) return;
    barrier(d, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    const uint64_t address = info->heapRange.address;
    d.CmdUpdateBuffer(cmd, d.heap.buffer, kTableBytes, sizeof(address), &address);
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

// Remembers the program's scenes, so each ray searches the one its shader asks for.
VKAPI_ATTR void VKAPI_CALL CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cmd, uint32_t count, const VkAccelerationStructureBuildGeometryInfoKHR *infos,
    const VkAccelerationStructureBuildRangeInfoKHR *const *ranges) {
    std::lock_guard<std::mutex> guard(g_lock);
    Device &d = *find(cmd);
    d.build(cmd, count, infos, ranges);
    if (!d.heap.buffer) return;
    for (uint32_t i = 0; i < count; i++) {
        if (infos[i].type != VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR || !infos[i].geometryCount)
            continue;
        const uint32_t objects = ranges[i][0].primitiveCount;
        VkAccelerationStructureDeviceAddressInfoKHR where{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr,
            infos[i].dstAccelerationStructure};
        const uint64_t address = d.GetAccelerationStructureDeviceAddressKHR(d.handle, &where);
        if (!address) continue;
        const bool had_main = d.scenes.main >= 0;
        const bool another = d.scenes.add(address, objects);
        if (!had_main && d.scenes.main >= 0)
            d.log("driver ray tracing: found the program's scene, %u objects", objects);
        if (another)
            d.log("driver ray tracing: scenes kept now: %d (the new one has %u objects)", d.scenes.count(), objects);
        uint32_t table[SceneList::kWords];
        static_assert(sizeof(table) == kTableBytes, "the table of scenes");
        d.scenes.table(table);
        barrier(d, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        d.CmdUpdateBuffer(cmd, d.heap.buffer, 0, sizeof(table), table);
        barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
}

VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    PFN_vkCmdDispatch next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(cmd);
        if (const Traced *t = wanted(d, cmd)) {
            d.direct++;
            trace(d, cmd, *t, x, y, z, 0);
            return;
        }
        next = d.dispatch;
    }
    next(cmd, x, y, z);
}

VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize at) {
    PFN_vkCmdDispatchIndirect next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(cmd);
        if (const Traced *t = wanted(d, cmd)) {
            if (d.addressable.count(buffer)) {
                VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buffer};
                d.from_buffer++;
                trace(d, cmd, *t, 0, 0, 0, d.GetBufferDeviceAddress(d.handle, &info) + at);
                return;
            }
            d.kept++;
        }
        next = d.indirect;
    }
    next(cmd, buffer, at);
}

#ifdef VK_KHR_device_address_commands
VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect2KHR(VkCommandBuffer cmd, const VkDispatchIndirect2InfoKHR *info) {
    PFN_vkCmdDispatchIndirect2KHR next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(cmd);
        if (const Traced *t = wanted(d, cmd)) {
            d.from_buffer++;
            trace(d, cmd, *t, 0, 0, 0, info->addressRange.address);
            return;
        }
        next = d.indirect2;
    }
    next(cmd, info);
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL CreateBuffer(VkDevice device, const VkBufferCreateInfo *info,
                                            const VkAllocationCallbacks *alloc, VkBuffer *out) {
    PFN_vkCreateBuffer next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = find(device)->create_buffer;
    }
    const VkResult result = next(device, info, alloc, out);
    VkBufferUsageFlags2 usage = info->usage;
    for (auto *s = (const VkBaseInStructure *)info->pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO)
            usage = ((const VkBufferUsageFlags2CreateInfo *)s)->usage;
    if (result == VK_SUCCESS && (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) &&
        (usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)) {
        std::lock_guard<std::mutex> guard(g_lock);
        find(device)->addressable.insert(*out);
    }
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *alloc) {
    PFN_vkDestroyBuffer next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(device);
        d.addressable.erase(buffer);
        next = d.destroy_buffer;
    }
    next(device, buffer, alloc);
}

VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks *alloc) {
    PFN_vkDestroyPipeline next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        Device &d = *find(device);
        d.pending.erase(pipeline);  // a version still being made is thrown away
        const auto found = d.traced.find(pipeline);
        if (found != d.traced.end()) {
            d.DestroyPipeline(device, found->second.pipeline, nullptr);
            free_buffer(d, found->second.records);
            d.traced.erase(found);
        }
        next = d.destroy_pipeline;
    }
    next(device, pipeline, alloc);
}

// Where a mapping's sampler pointer is, or null if this kind has none. False: unknown kind.
bool sampler_of(VkDescriptorSetAndBindingMappingEXT &m, const VkSamplerCreateInfo **&out) {
    out = nullptr;
    switch (m.source) {
    case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT:
        out = &m.sourceData.constantOffset.pEmbeddedSampler;
        return true;
    case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT:
        out = &m.sourceData.pushIndex.pEmbeddedSampler;
        return true;
    case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT:
        out = &m.sourceData.indirectIndex.pEmbeddedSampler;
        return true;
    case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_ARRAY_EXT:
        out = &m.sourceData.indirectIndexArray.pEmbeddedSampler;
        return true;
    case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_SHADER_RECORD_INDEX_EXT:
        out = &m.sourceData.shaderRecordIndex.pEmbeddedSampler;
        return true;
    case VK_DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA_EXT:
    case VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT:
    case VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT:
    case VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT:
    case VK_DESCRIPTOR_MAPPING_SOURCE_SHADER_RECORD_DATA_EXT:
    case VK_DESCRIPTOR_MAPPING_SOURCE_SHADER_RECORD_ADDRESS_EXT:
        return true;
    default:
        return false;
    }
}

// Copies all the job points to. False, with the job unchanged: there is something we do not
// know how to copy, so it has to be made while the program's pointers are still good.
bool own(Job &job) {
    std::vector<VkDescriptorSetAndBindingMappingEXT> mappings;
    if (job.mapped)
        mappings.assign(job.mapping.pMappings, job.mapping.pMappings + job.mapping.mappingCount);
    for (auto &m : mappings) {
        const VkSamplerCreateInfo **sampler;
        if (m.pNext || !sampler_of(m, sampler) || (sampler && *sampler && (*sampler)->pNext)) return false;
    }
    job.mappings = std::move(mappings);
    for (auto &m : job.mappings) {
        const VkSamplerCreateInfo **sampler;
        sampler_of(m, sampler);
        if (sampler && *sampler) {
            job.samplers.push_back(**sampler);
            *sampler = &job.samplers.back();
        }
    }
    if (job.mapped) job.mapping.pMappings = job.mappings.data();
    job.name = job.stage.pName;
    job.stage.pName = job.name.c_str();
    if (const VkSpecializationInfo *given = job.stage.pSpecializationInfo) {
        job.entries.assign(given->pMapEntries, given->pMapEntries + given->mapEntryCount);
        const char *values = static_cast<const char *>(given->pData);
        job.values.assign(values, values + given->dataSize);
        job.special = {given->mapEntryCount, job.entries.data(), job.values.size(), job.values.data()};
        job.stage.pSpecializationInfo = &job.special;
    }
    return true;
}

#ifdef VK_KHR_pipeline_binary
// The name of a shader's file, from everything that goes into its pipeline. NVIDIA's own
// vkGetPipelineKeyKHR gave every shader the same all-zero name.
uint64_t shader_name(const Job &job) {
    uint64_t h = 1469598103934665603ull;  // FNV-1a
    auto add = [&h](const void *data, size_t size) {
        for (size_t i = 0; i < size; i++) h = (h ^ static_cast<const unsigned char *>(data)[i]) * 1099511628211ull;
    };
    add(job.code.data(), job.code.size() * 4);
    add(kHitSpv, sizeof(kHitSpv)), add(kSeenSpv, sizeof(kSeenSpv)), add(kMissSpv, sizeof(kMissSpv));
    add(job.stage.pName, std::strlen(job.stage.pName));
    if (const VkSpecializationInfo *s = job.stage.pSpecializationInfo) {
        for (uint32_t i = 0; i < s->mapEntryCount; i++) {
            const VkSpecializationMapEntry &e = s->pMapEntries[i];
            add(&e.constantID, 4), add(&e.offset, 4), add(&e.size, sizeof(e.size));
        }
        add(s->pData, s->dataSize);
    }
    for (uint32_t i = 0; job.mapped && i < job.mapping.mappingCount; i++) {
        VkDescriptorSetAndBindingMappingEXT m = job.mapping.pMappings[i];
        add(&m.descriptorSet, 4), add(&m.firstBinding, 4), add(&m.bindingCount, 4);
        add(&m.resourceMask, sizeof(m.resourceMask)), add(&m.source, sizeof(m.source));
        // A sampler is hashed by what it holds: its address differs every run.
        const VkSamplerCreateInfo **sampler = nullptr;
        if (sampler_of(m, sampler) && sampler && *sampler) {
            const size_t from = offsetof(VkSamplerCreateInfo, flags);
            const size_t to = offsetof(VkSamplerCreateInfo, unnormalizedCoordinates) + sizeof(VkBool32);
            add(reinterpret_cast<const char *>(*sampler) + from, to - from);
            *sampler = nullptr;
        }
        const auto &u = m.sourceData;
        size_t size = sizeof(u);
        switch (m.source) {
        case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT: size = sizeof(u.constantOffset); break;
        case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT: size = sizeof(u.pushIndex); break;
        case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT: size = sizeof(u.indirectIndex); break;
        case VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT: size = sizeof(u.pushDataOffset); break;
        case VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT: size = sizeof(u.pushAddressOffset); break;
        case VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT: size = sizeof(u.indirectAddress); break;
        default: break;
        }
        add(&u, size);
    }
    return h;
}
#endif

std::mutex g_file;  // one writer of the cache file at a time

std::string cache_file() {
    const char *dir = std::getenv("LOCALAPPDATA");
    if (!dir) dir = std::getenv("TMPDIR");
    return std::string(dir ? dir : ".") + "/gtx16_pipelines.bin";
}

// A file from another driver is ignored by the driver itself.
void load_cache(Device &d) {
    std::vector<char> data;
    if (FILE *f = std::fopen(cache_file().c_str(), "rb")) {
        char part[65536];
        for (size_t n; (n = std::fread(part, 1, sizeof(part), f)) > 0;)
            data.insert(data.end(), part, part + n);
        std::fclose(f);
    }
    VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    info.initialDataSize = data.size();
    info.pInitialData = data.data();
    if (d.CreatePipelineCache(d.handle, &info, nullptr, &d.cache) != VK_SUCCESS) d.cache = VK_NULL_HANDLE;
    d.log("driver ray tracing: saved shaders loaded, %zu bytes", data.size());
}

// Call without g_lock. Written beside the old file first: the game is often force closed.
void save_cache(Device &d) {
    std::lock_guard<std::mutex> guard(g_file);
    size_t size = 0;
    if (!d.cache || d.GetPipelineCacheData(d.handle, d.cache, &size, nullptr) != VK_SUCCESS || !size) return;
    std::vector<char> data(size);
    if (d.GetPipelineCacheData(d.handle, d.cache, &size, data.data()) != VK_SUCCESS) return;
    const std::string file = cache_file(), next = file + ".new";
    FILE *f = std::fopen(next.c_str(), "wb");
    bool ok = f && std::fwrite(data.data(), 1, size, f) == size;
    if (f) ok &= std::fclose(f) == 0;
    if (ok) {
        std::remove(file.c_str());  // Windows does not rename onto a file
        ok = std::rename(next.c_str(), file.c_str()) == 0;
    }
    d.log(ok ? "driver ray tracing: shaders saved, %zu bytes" : "driver ray tracing: could NOT save shaders (%zu bytes)",
          size);
}

// Makes one ray tracing version. Call without g_lock: the driver can take seconds.
void build(Device &d, Job &job) {
    const VkDevice device = d.handle;
    Traced t;
    std::memcpy(t.size, job.size, sizeof(t.size));
    bool ok = false;
    unsigned char handles[3 * 32];
    void *data = nullptr;
    VkShaderModule raygen = make_module(d, job.code.data(), job.code.size() * 4);
    if (raygen) {
        VkPipelineShaderStageCreateInfo stages[4];
        stages[0] = job.stage;
        stages[0].module = raygen;
        stages[0].pNext = job.mapped ? &job.mapping : nullptr;
        stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[1].stage = VK_SHADER_STAGE_MISS_BIT_KHR;
        stages[1].module = d.miss;
        stages[1].pName = "main";
        stages[2] = stages[1];
        stages[2].stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
        stages[2].module = d.hit;
        stages[3] = stages[1];
        stages[3].stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
        stages[3].module = d.seen;
        VkRayTracingShaderGroupCreateInfoKHR groups[3];
        for (uint32_t k = 0; k < 3; k++) {
            groups[k] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
            groups[k].type = k < 2 ? VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR
                                   : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
            groups[k].generalShader = k < 2 ? k : VK_SHADER_UNUSED_KHR;
            groups[k].closestHitShader = k < 2 ? VK_SHADER_UNUSED_KHR : k;
            groups[k].anyHitShader = k < 2 ? VK_SHADER_UNUSED_KHR : 3;
            groups[k].intersectionShader = VK_SHADER_UNUSED_KHR;
        }
        VkPipelineCreateFlags2CreateInfo flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
        flags.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
        VkRayTracingPipelineCreateInfoKHR create{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &flags};
        create.stageCount = 4;
        create.groupCount = 3;
        create.pStages = stages;
        create.pGroups = groups;
        create.maxPipelineRayRecursionDepth = 1;
        VkPipelineCreationFeedback feedback{}, each[4]{};
        VkPipelineCreationFeedbackCreateInfo asked{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
                                                   nullptr, &feedback, 4, each};
        flags.pNext = &asked;
        const auto from = std::chrono::steady_clock::now();
        // First only if it needs no compiling: this tells whether saving shaders works.
        bool asks = g_can_ask;
        bool stored = false;
        std::string why;
        VkResult result = VK_PIPELINE_COMPILE_REQUIRED;
#ifdef VK_KHR_pipeline_binary
        if (d.own_save && store_pipeline(d.store, shader_name(job), create, t.pipeline, stored, why)) {
            result = VK_SUCCESS;
            asks = true;  // we know whether it was compiled
        }
#endif
        if (result != VK_SUCCESS && asks) {
            flags.flags |= VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
            result = d.CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, d.cache, 1, &create, nullptr,
                                                    &t.pipeline);
            flags.flags &= ~VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
            stored = result == VK_SUCCESS;
        }
        if (result != VK_SUCCESS)
            result = d.CreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, d.cache, 1, &create, nullptr,
                                                    &t.pipeline);
        ok = result == VK_SUCCESS &&
             d.GetRayTracingShaderGroupHandlesKHR(device, t.pipeline, 0, 3, sizeof(handles), handles) == VK_SUCCESS &&
             make_buffer(d, 2 * kRecordSize, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR, true, t.records, &data);
        d.DestroyShaderModule(device, raygen, nullptr);
        if (ok) {
            const std::chrono::duration<double> took = std::chrono::steady_clock::now() - from;
            uint64_t print = 1469598103934665603ull;  // FNV-1a, to compare one shader between runs
            for (const uint32_t word : job.code) print = (print ^ word) * 1099511628211ull;
            std::lock_guard<std::mutex> guard(g_lock);
            if (stored) d.reused++;
#ifdef VK_KHR_pipeline_binary
            if (!why.empty()) d.log("driver ray tracing: the driver did not take a saved shader (%s)", why.c_str());
#endif
            // Memory one ray needs in each part. The driver keeps that much for every thread of the card.
            if (d.GetRayTracingShaderGroupStackSizeKHR) {
                auto stack = [&](uint32_t group, VkShaderGroupShaderKHR part) {
                    return (unsigned long long)d.GetRayTracingShaderGroupStackSizeKHR(device, t.pipeline, group, part);
                };
                d.log("driver ray tracing: shader %016llx stack: start %llu, miss %llu, hit %llu, any hit %llu bytes",
                      (unsigned long long)print, stack(0, VK_SHADER_GROUP_SHADER_GENERAL_KHR),
                      stack(1, VK_SHADER_GROUP_SHADER_GENERAL_KHR), stack(2, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR),
                      stack(2, VK_SHADER_GROUP_SHADER_ANY_HIT_KHR));
            }
            d.log("driver ray tracing: shader %016llx ready in %.2f s, without compiling: %s",
                  (unsigned long long)print, took.count(), !asks ? "not asked" : stored ? "yes" : "no");
        }
    }

    std::lock_guard<std::mutex> guard(g_lock);
    const auto waiting = d.pending.find(job.compute);
    // The program destroyed the pipeline meanwhile, or the device is going away.
    const bool gone = d.stopping || waiting == d.pending.end() || waiting->second != job.id;
    if (!gone) d.pending.erase(waiting);
    if (ok && !gone) {
        std::memcpy(data, handles, 32);
        std::memcpy((char *)data + kRecordSize, handles + 32, 32);
        const std::string hit((const char *)handles + 64, 32);
        Buffer &table = d.tables[hit];
        if (!table.address) {
            void *records = nullptr;
            ok = make_buffer(d, VkDeviceSize(kRecords) * kRecordSize, VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR,
                             true, table, &records);
            for (uint32_t k = 0; ok && k < kRecords; k++) {
                char *record = (char *)records + size_t(k) * kRecordSize;
                std::memcpy(record, hit.data(), 32);
                std::memcpy(record + 32, &k, 4);
            }
        }
        t.hits = table.address;
    }
    if (!ok || gone) {
        if (t.pipeline) d.DestroyPipeline(device, t.pipeline, nullptr);
        free_buffer(d, t.records);
        if (!ok && !gone) {
            d.failed++;
            d.log("driver ray tracing: a pipeline FAILED, it keeps our search (%u so far)", d.failed);
        }
        return;
    }
    d.traced[job.compute] = t;
    if (++d.made <= 5 || d.made % 20 == 0) d.log("driver ray tracing: %u pipelines made", d.made);
}

void work(Device &d) {
#ifdef _WIN32
    // The game gets the processor first, so building shaders disturbs it less.
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
    std::unique_lock<std::mutex> lock(g_lock);
    while (!d.stopping && !d.queue.empty()) {
        const std::unique_ptr<Job> job = std::move(d.queue.front());
        d.queue.pop_front();
        const auto waiting = d.pending.find(job->compute);
        if (waiting == d.pending.end() || waiting->second != job->id) continue;  // destroyed
        lock.unlock();
        const auto from = std::chrono::steady_clock::now();
        build(d, *job);
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - from;
        lock.lock();
        d.busy += took.count();
        // Save every 10, and when the queue is empty.
        if (d.made > d.saved && (d.queue.empty() || d.made >= d.saved + 10)) {
            d.saved = d.made;
            lock.unlock();
            save_cache(d);
            lock.lock();
        }
    }
    if (--d.workers == 0 && !d.stopping)
        d.log("driver ray tracing: background done, %u pipelines ready after %.1f s, %llu dispatches did not wait, "
              "shader fingerprint %llx, %u needed no compiling, %.1f s of building",
              d.made, std::chrono::duration<double>(std::chrono::steady_clock::now() - d.since).count(), d.early,
              (unsigned long long)d.print, d.reused, d.busy);
    g_idle.notify_all();
}
}  // namespace

bool drv_features(const VkDeviceCreateInfo &info) {
    const char *on = std::getenv("GTX16_DRIVER_RT");
    const char *skip = std::getenv("GTX16_SKIP_DRIVER");  // the driver then has no scene to search
    if ((on && *on == '0') || (skip && *skip == '1')) return false;
    g_can_ask = false;
    for (auto *s = (VkBaseOutStructure *)info.pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) {
            g_can_ask = ((VkPhysicalDeviceVulkan13Features *)s)->pipelineCreationCacheControl == VK_TRUE;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES) {
            g_can_ask = ((VkPhysicalDevicePipelineCreationCacheControlFeatures *)s)->pipelineCreationCacheControl == VK_TRUE;
        }
    }
    for (auto *s = (VkBaseOutStructure *)info.pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR) {
            auto *f = (VkPhysicalDeviceRayTracingPipelineFeaturesKHR *)s;
            f->rayTracingPipeline = VK_TRUE;
            f->rayTracingPipelineTraceRaysIndirect = VK_TRUE;
            return true;
        }
    return false;
}

void drv_save_features(VkDeviceCreateInfo &info, const std::vector<VkExtensionProperties> &has,
                       std::vector<const char *> &names) {
    g_binaries = false;
#ifdef VK_KHR_pipeline_binary
    const char *on = std::getenv("GTX16_OWN_SAVE");
    bool card = false;
    for (const auto &e : has) card |= !std::strcmp(e.extensionName, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
    if ((on && *on == '0') || !card) return;
    static VkPhysicalDevicePipelineBinaryFeaturesKHR feature;
    for (auto *s = (VkBaseOutStructure *)info.pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR) {
            g_binaries = ((VkPhysicalDevicePipelineBinaryFeaturesKHR *)s)->pipelineBinaries == VK_TRUE;
            return;  // the program set it up itself
        }
    names.assign(info.ppEnabledExtensionNames, info.ppEnabledExtensionNames + info.enabledExtensionCount);
    for (const char *want : {VK_KHR_MAINTENANCE_5_EXTENSION_NAME, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME}) {
        bool listed = false, offered = false;
        for (const char *n : names) listed |= !std::strcmp(n, want);
        for (const auto &e : has) offered |= !std::strcmp(e.extensionName, want);
        if (!listed && offered) names.push_back(want);
    }
    info.enabledExtensionCount = (uint32_t)names.size();
    info.ppEnabledExtensionNames = names.data();
    feature = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, (void *)info.pNext, VK_TRUE};
    info.pNext = &feature;
    g_binaries = true;
#endif
}

void drv_device(VkDevice device, VkPhysicalDevice, PFN_vkGetDeviceProcAddr gdpa,
                const VkPhysicalDeviceMemoryProperties &memory, DriverLog log) {
    Device d;
    d.handle = device;
    d.log = log;
    d.get = gdpa;
    d.memory = memory;
    bool ok = true;
#define LOAD(n) ok &= (d.n = (PFN_vk##n)gdpa(device, "vk" #n)) != nullptr;
    CALLS(LOAD)
#undef LOAD
    if (!ok) {
        log("driver ray tracing: off (no descriptor heap or a function is missing)");
        return;
    }
    d.hit = make_module(d, kHitSpv, sizeof(kHitSpv));
    d.seen = make_module(d, kSeenSpv, sizeof(kSeenSpv));
    d.miss = make_module(d, kMissSpv, sizeof(kMissSpv));
    // The small compute shader for indirect sizes.
    VkPipelineCreateFlags2CreateInfo flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    flags.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, &flags};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = make_module(d, kGroupsSpv, sizeof(kGroupsSpv));
    info.stage.pName = "main";
    void *unused;
    ok = d.hit && d.seen && d.miss && info.stage.module &&
         d.CreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &d.groups) == VK_SUCCESS &&
         make_buffer(d, kSlots * 16, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, false, d.sizes, &unused);
    if (info.stage.module) d.DestroyShaderModule(device, info.stage.module, nullptr);
    if (!ok) {
        log("driver ray tracing: off (could not make its helpers)");
        return;
    }
    log("driver ray tracing: on");
    load_cache(d);
#ifdef VK_KHR_pipeline_binary
    if (g_binaries) {
        std::string folder = cache_file();
        folder.replace(folder.rfind('/') + 1, std::string::npos, "gtx16_shaders");
        d.own_save = store_open(d.store, device, gdpa, folder);
    }
    log("driver ray tracing: shaders saved %s", d.own_save ? "by the layer" : "in the driver's pipeline cache");
#endif
    std::lock_guard<std::mutex> guard(g_lock);
    g_devices[key(device)] = std::move(d);
}

uint64_t drv_heap_slot(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    Device *d = find(device);
    void *data = nullptr;
    Stable stable("driver");
    if (!d || !make_buffer(*d, kTableBytes + kHeapBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, d->heap, &data,
                           &stable))
        return 0;
    stable.save(d->get, device, d->heap.buffer, d->heap.memory, d->log);
    std::memset(data, 0, kTableBytes + kHeapBytes);
    return d->heap.address + kTableBytes - kHeapOffset;
}

void drv_destroy(VkDevice device) {
    std::unique_lock<std::mutex> lock(g_lock);
    Device *d = find(device);
    if (!d) return;
    d->stopping = true;
    d->queue.clear();
    g_idle.wait(lock, [d] { return !d->workers; });
    for (auto &t : d->traced) {
        d->DestroyPipeline(device, t.second.pipeline, nullptr);
        free_buffer(*d, t.second.records);
    }
    for (auto &t : d->tables) free_buffer(*d, t.second);
    free_buffer(*d, d->sizes);
    free_buffer(*d, d->heap);
    if (d->cache) d->DestroyPipelineCache(device, d->cache, nullptr);
    d->DestroyPipeline(device, d->groups, nullptr);
    d->DestroyShaderModule(device, d->hit, nullptr);
    d->DestroyShaderModule(device, d->miss, nullptr);
    d->DestroyShaderModule(device, d->seen, nullptr);
    g_devices.erase(key(device));
}

bool drv_on(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    return find(device) != nullptr;
}

void drv_pipeline(VkDevice device, VkPipeline compute, const VkComputePipelineCreateInfo &info,
                  const std::vector<uint32_t> &code, const uint32_t size[3]) {
    // Only pipelines that use the descriptor heap: push data and heaps then work for both.
    bool heap = false;
    for (auto *s = (const VkBaseInStructure *)info.pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO)
            heap = ((const VkPipelineCreateFlags2CreateInfo *)s)->flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

    auto job = std::make_unique<Job>();
    job->compute = compute;
    job->code = code;
    std::memcpy(job->size, size, sizeof(job->size));
    job->stage = info.stage;
    job->stage.stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    job->stage.flags = 0;
    // Keep only where the bindings come from: a ray generation shader has no group size.
    for (auto *s = (const VkBaseInStructure *)info.stage.pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT) {
            job->mapping = *(const VkShaderDescriptorSetAndBindingMappingInfoEXT *)s;
            job->mapping.pNext = nullptr;
            job->mapped = true;
        }

    const char *wait = std::getenv("GTX16_DRIVER_WAIT");  // 1: the program waits, as before
    const bool later = !(wait && *wait == '1') && own(*job);
    Device *d;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        d = find(device);
        if (!d) return;
        if (!heap) {
            d->log("driver ray tracing: a pipeline without the descriptor heap keeps our search");
            return;
        }
        job->id = ++d->jobs;
        uint64_t one = 1469598103934665603ull;  // FNV-1a
        for (const uint32_t word : code) one = (one ^ word) * 1099511628211ull;
        d->print += one;  // a sum: the order they come in may differ
        d->pending[compute] = job->id;
        if (later) {
            d->queue.push_back(std::move(job));
            if (d->workers < kWorkers) {
                if (!d->workers) d->since = std::chrono::steady_clock::now();
                d->workers++;
                std::thread(work, std::ref(*d)).detach();
            }
            return;
        }
    }
    build(*d, *job);
    // No background worker saves this one.
    bool fresh;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        fresh = d->made > d->saved;
        if (fresh) d->saved = d->made;
    }
    if (fresh) save_cache(*d);
}

PFN_vkVoidFunction drv_hook(VkDevice device, const char *name, PFN_vkVoidFunction below) {
    if (!below) return below;
    std::lock_guard<std::mutex> guard(g_lock);
    Device *d = find(device);
    if (!d) return below;
#define TRACK(fn, field)                  \
    if (!std::strcmp(name, "vk" #fn)) {   \
        d->field = (PFN_vk##fn)below;     \
        return (PFN_vkVoidFunction)fn;    \
    }
    TRACK(BeginCommandBuffer, begin)
    TRACK(CmdBindPipeline, bind)
    TRACK(CmdPushDataEXT, push)
    TRACK(CmdDispatch, dispatch)
    TRACK(CmdDispatchIndirect, indirect)
#ifdef VK_KHR_device_address_commands
    TRACK(CmdDispatchIndirect2KHR, indirect2)
#endif
    TRACK(CreateBuffer, create_buffer)
    TRACK(CmdBindResourceHeapEXT, bind_heap)
    TRACK(CmdBuildAccelerationStructuresKHR, build)
    TRACK(DestroyBuffer, destroy_buffer)
    TRACK(DestroyPipeline, destroy_pipeline)
#undef TRACK
    return below;
}

void drv_report() {
    std::lock_guard<std::mutex> guard(g_lock);
    for (auto &entry : g_devices) {
        Device &d = entry.second;
        if (!d.direct && !d.from_buffer && !d.kept) continue;
        d.log("driver ray tracing: %llu direct and %llu indirect dispatches traced, %llu indirect ones could not be",
              d.direct, d.from_buffer, d.kept);
        if (!d.pending.empty())
            d.log("driver ray tracing: %zu pipelines still being made", d.pending.size());
        d.direct = d.from_buffer = d.kept = 0;
    }
}
#else  // old Vulkan headers: this path is left out
bool drv_features(const VkDeviceCreateInfo &) { return false; }
void drv_save_features(VkDeviceCreateInfo &, const std::vector<VkExtensionProperties> &, std::vector<const char *> &) {}
void drv_device(VkDevice, VkPhysicalDevice, PFN_vkGetDeviceProcAddr, const VkPhysicalDeviceMemoryProperties &, DriverLog) {}
uint64_t drv_heap_slot(VkDevice) { return 0; }
void drv_destroy(VkDevice) {}
bool drv_on(VkDevice) { return false; }
void drv_pipeline(VkDevice, VkPipeline, const VkComputePipelineCreateInfo &, const std::vector<uint32_t> &, const uint32_t *) {}
PFN_vkVoidFunction drv_hook(VkDevice, const char *, PFN_vkVoidFunction below) { return below; }
void drv_report() {}
#endif
