#include "crumbs.h"
#include "rayquery.h"

#include <chrono>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

enum Kind { BindCompute, BindGraphics, BindRays, Dispatch, DispatchIndirect, TraceRays,
            TraceRaysIndirect, Generated, SceneBuild };
const char *const kKinds[] = {"set compute shader", "set graphics shaders", "set ray tracing shaders",
                              "dispatch", "indirect dispatch", "trace rays", "indirect trace rays",
                              "generated commands", "scene build (game's and our layer's)"};

struct Crumb {
    uint64_t number;
    VkCommandBuffer cmd;
    uint32_t pipeline;  // index into g_names
    Kind kind;
};
constexpr size_t kRing = 1 << 18;  // the newest markers that can still be named

struct Device {
    LogFn log = nullptr;
    PFN_vkCmdSetCheckpointNV set = nullptr;
    PFN_vkGetQueueCheckpointDataNV get = nullptr;
    std::vector<VkQueue> queues;
    PFN_vkCmdBindPipeline bind = nullptr;
    PFN_vkCmdDispatch dispatch = nullptr;
    PFN_vkCmdDispatchIndirect indirect = nullptr;
    PFN_vkCmdTraceRaysKHR rays = nullptr;
    PFN_vkCmdTraceRaysIndirectKHR rays_indirect = nullptr;
    PFN_vkCmdExecuteGeneratedCommandsEXT generated = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR build = nullptr;
    // Calls that can be the first to say the card is lost.
    PFN_vkQueueSubmit submit = nullptr;
    PFN_vkQueueSubmit2 submit2 = nullptr;
    PFN_vkQueueBindSparse sparse = nullptr;
    PFN_vkQueueWaitIdle queue_idle = nullptr;
    PFN_vkDeviceWaitIdle device_idle = nullptr;
    PFN_vkGetFenceStatus fence = nullptr;
    PFN_vkGetSemaphoreCounterValue counter = nullptr;
    bool reported = false;
};

struct Bound {
    uint32_t compute = 0, graphics = 0, rays = 0;
};

std::mutex g_lock;  // protects everything below
std::unordered_map<void *, Device> g_devices;
std::unordered_map<VkShaderModule, std::string> g_shaders;
std::unordered_map<VkPipeline, uint32_t> g_pipelines;
std::vector<std::string> g_names{"(unknown)"};
std::vector<uint32_t> g_traits{0};  // of the ray query shader of each pipeline, as g_names
std::unordered_map<uint32_t, uint64_t> g_runs;  // dispatches since the last report, by pipeline
std::vector<bool> g_named;                      // pipelines already written to the log
LogFn g_log = nullptr;
std::unordered_map<VkCommandBuffer, Bound> g_bound;
std::vector<Crumb> g_ring;
uint64_t g_number = 0;

// A device, its queues and its command buffers all start with the same pointer.
void *key(const void *handle) { return *static_cast<void *const *>(handle); }

Device device_of(VkCommandBuffer cmd) {
    std::lock_guard<std::mutex> guard(g_lock);
    const Device &d = g_devices[key(cmd)];
    Device out;  // without the queue list: this runs very often
    out.set = d.set, out.bind = d.bind, out.dispatch = d.dispatch, out.indirect = d.indirect;
    out.rays = d.rays, out.rays_indirect = d.rays_indirect, out.generated = d.generated;
    out.build = d.build;
    return out;
}

void mark(const Device &d, VkCommandBuffer cmd, Kind kind) {
    uint64_t number;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        const Bound &b = g_bound[cmd];
        const uint32_t pipeline = kind == BindGraphics ? b.graphics
                                  : kind == BindRays || kind == TraceRays || kind == TraceRaysIndirect ? b.rays
                                  : kind == SceneBuild || kind == Generated ? 0
                                                                            : b.compute;
        number = ++g_number;
        const uint32_t ran = kind == Generated ? b.compute : pipeline;
        if ((kind == Dispatch || kind == DispatchIndirect || kind == Generated) && g_traits[ran])
            g_runs[ran]++;
        g_ring[number % kRing] = {number, cmd, kind == Generated ? b.compute : pipeline, kind};
    }
    d.set(cmd, reinterpret_cast<const void *>((uintptr_t)number));
}

VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point,
                                           VkPipeline pipeline) {
    const Device d = device_of(cmd);
    d.bind(cmd, point, pipeline);
    Kind kind;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        const auto found = g_pipelines.find(pipeline);
        const uint32_t name = found == g_pipelines.end() ? 0 : found->second;
        Bound &b = g_bound[cmd];
        if (point == VK_PIPELINE_BIND_POINT_COMPUTE) b.compute = name, kind = BindCompute;
        else if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) b.graphics = name, kind = BindGraphics;
        else b.rays = name, kind = BindRays;
    }
    mark(d, cmd, kind);
}
VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    const Device d = device_of(cmd);
    mark(d, cmd, Dispatch);
    d.dispatch(cmd, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize at) {
    const Device d = device_of(cmd);
    mark(d, cmd, DispatchIndirect);
    d.indirect(cmd, buffer, at);
}
VKAPI_ATTR void VKAPI_CALL CmdTraceRaysKHR(
    VkCommandBuffer cmd, const VkStridedDeviceAddressRegionKHR *a,
    const VkStridedDeviceAddressRegionKHR *b, const VkStridedDeviceAddressRegionKHR *c,
    const VkStridedDeviceAddressRegionKHR *e, uint32_t w, uint32_t h, uint32_t depth) {
    const Device d = device_of(cmd);
    mark(d, cmd, TraceRays);
    d.rays(cmd, a, b, c, e, w, h, depth);
}
VKAPI_ATTR void VKAPI_CALL CmdTraceRaysIndirectKHR(
    VkCommandBuffer cmd, const VkStridedDeviceAddressRegionKHR *a,
    const VkStridedDeviceAddressRegionKHR *b, const VkStridedDeviceAddressRegionKHR *c,
    const VkStridedDeviceAddressRegionKHR *e, VkDeviceAddress at) {
    const Device d = device_of(cmd);
    mark(d, cmd, TraceRaysIndirect);
    d.rays_indirect(cmd, a, b, c, e, at);
}
VKAPI_ATTR void VKAPI_CALL CmdExecuteGeneratedCommandsEXT(
    VkCommandBuffer cmd, VkBool32 preprocessed, const VkGeneratedCommandsInfoEXT *info) {
    const Device d = device_of(cmd);
    mark(d, cmd, Generated);
    d.generated(cmd, preprocessed, info);
}
VKAPI_ATTR void VKAPI_CALL CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cmd, uint32_t count, const VkAccelerationStructureBuildGeometryInfoKHR *infos,
    const VkAccelerationStructureBuildRangeInfoKHR *const *ranges) {
    const Device d = device_of(cmd);
    mark(d, cmd, SceneBuild);
    d.build(cmd, count, infos, ranges);
}

template <typename T> Device watched(T handle) {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_devices[key(handle)];
}

template <typename T> VkResult seen(T handle, VkResult result, const char *call) {
    if (result == VK_ERROR_DEVICE_LOST) crumbs_lost(handle, call);
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *i, VkFence f) {
    return seen(q, watched(q).submit(q, n, i, f), "vkQueueSubmit");
}
VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2 *i, VkFence f) {
    return seen(q, watched(q).submit2(q, n, i, f), "vkQueueSubmit2");
}
VKAPI_ATTR VkResult VKAPI_CALL QueueBindSparse(VkQueue q, uint32_t n, const VkBindSparseInfo *i,
                                               VkFence f) {
    return seen(q, watched(q).sparse(q, n, i, f), "vkQueueBindSparse");
}
VKAPI_ATTR VkResult VKAPI_CALL QueueWaitIdle(VkQueue q) {
    return seen(q, watched(q).queue_idle(q), "vkQueueWaitIdle");
}
VKAPI_ATTR VkResult VKAPI_CALL DeviceWaitIdle(VkDevice d) {
    return seen(d, watched(d).device_idle(d), "vkDeviceWaitIdle");
}
VKAPI_ATTR VkResult VKAPI_CALL GetFenceStatus(VkDevice d, VkFence f) {
    return seen(d, watched(d).fence(d, f), "vkGetFenceStatus");
}
VKAPI_ATTR VkResult VKAPI_CALL GetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t *v) {
    return seen(d, watched(d).counter(d, s, v), "vkGetSemaphoreCounterValue");
}

std::string code_name(const uint32_t *code, size_t bytes, bool ray) {
    uint64_t hash = 1469598103934665603ull;  // FNV-1a: the same shader keeps the same name
    for (size_t i = 0; code && i < bytes / 4; i++) hash = (hash ^ code[i]) * 1099511628211ull;
    char text[96];
    std::snprintf(text, sizeof(text), "shader %016llx (%u bytes%s)", (unsigned long long)hash,
                  (unsigned)bytes, ray ? ", RAY QUERY" : "");
    return text;
}

void report_one(LogFn log, const char *label, uint64_t number) {
    const Crumb &c = g_ring[number % kRing];
    if (c.number != number) log("crumb:   %s: marker %llu is too old to name", label, (unsigned long long)number);
    else log("crumb:   %s: marker %llu, %s, %s", label, (unsigned long long)number, kKinds[c.kind],
             g_names[c.pipeline].c_str());
}

}  // namespace

void crumbs_device(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, LogFn log) {
    Device d;
    d.log = log;
    d.set = (PFN_vkCmdSetCheckpointNV)gdpa(device, "vkCmdSetCheckpointNV");
    d.get = (PFN_vkGetQueueCheckpointDataNV)gdpa(device, "vkGetQueueCheckpointDataNV");
    if (!d.set || !d.get) return;
    std::lock_guard<std::mutex> guard(g_lock);
    g_ring.resize(kRing);
    g_devices[key(device)] = d;
    g_log = log;
    log("crumb: crash tracking is on");
}

void crumbs_forget_device(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    g_devices.erase(key(device));
    g_bound.clear();
}

void crumbs_queue(VkDevice device, VkQueue queue) {
    std::lock_guard<std::mutex> guard(g_lock);
    const auto found = g_devices.find(key(device));
    if (found == g_devices.end() || !queue) return;
    for (VkQueue q : found->second.queues)
        if (q == queue) return;
    found->second.queues.push_back(queue);
}

void crumbs_shader(VkShaderModule module, const uint32_t *code, size_t bytes, bool ray) {
    const std::string name = code_name(code, bytes, ray);
    std::lock_guard<std::mutex> guard(g_lock);
    g_shaders[module] = name;
}

void crumbs_forget_shader(VkShaderModule module) {
    std::lock_guard<std::mutex> guard(g_lock);
    g_shaders.erase(module);
}

std::string crumbs_stage(const VkPipelineShaderStageCreateInfo &stage) {
    if (stage.module) {
        std::lock_guard<std::mutex> guard(g_lock);
        const auto found = g_shaders.find(stage.module);
        return found == g_shaders.end() ? "shader (unknown)" : found->second;
    }
    for (auto *s = (const VkBaseInStructure *)stage.pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            auto *info = (const VkShaderModuleCreateInfo *)s;
            bool ray = false;  // OpCapability RayQueryKHR
            for (size_t i = 5; i + 1 < info->codeSize / 4 && (info->pCode[i] & 0xffff) == 17 &&
                               (info->pCode[i] >> 16) == 2; i += 2)
                ray |= info->pCode[i + 1] == 4472;
            return code_name(info->pCode, info->codeSize, ray);
        }
    return "shader (no code)";
}

void crumbs_report() {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last = Clock::now();
    std::lock_guard<std::mutex> guard(g_lock);
    if (!g_log || Clock::now() - last < std::chrono::seconds(5)) return;
    last = Clock::now();
    const uint32_t blocked = kNotCompute | kSharedMemory | kGroupBarrier;
    unsigned made = 0, movable = 0;
    for (uint32_t t : g_traits) {
        if (!t) continue;
        made++;
        movable += !(t & blocked);
    }
    uint64_t total = 0, can = 0, shared = 0, other = 0, hits = 0, waves = 0;
    g_named.resize(g_names.size());
    unsigned shown = 0;
    for (const auto &run : g_runs) {
        const uint32_t t = g_traits[run.first];
        total += run.second;
        if (t & kNotCompute) other += run.second;
        else if (t & blocked) shared += run.second;
        else {
            can += run.second;
            if (t & kDecidesHits) hits += run.second;
            if (t & kWaveOps) waves += run.second;
        }
        if (g_named[run.first] || shown >= 40) continue;
        g_named[run.first] = true;
        shown++;
        g_log("convert check: runs: %s:%s%s%s%s%s%s", g_names[run.first].c_str(),
              t & blocked ? "" : " can move", t & kNotCompute ? " not compute" : "",
              t & kSharedMemory ? " shared memory" : "", t & kGroupBarrier ? " barrier" : "",
              t & kDecidesHits ? " decides hits" : "", t & kWaveOps ? " wave operations" : "");
    }
    g_log("convert check: %u ray query pipelines made, %u can move", made, movable);
    g_log("convert check: ray query dispatches in the last 5 s: %llu; can move %llu (of those: %llu "
          "decide hits, %llu use waves); shared memory or barrier %llu; not compute %llu",
          (unsigned long long)total, (unsigned long long)can, (unsigned long long)hits,
          (unsigned long long)waves, (unsigned long long)shared, (unsigned long long)other);
    g_runs.clear();
}

void crumbs_pipeline(VkPipeline pipeline, const std::string &what, uint32_t traits) {
    if (!pipeline) return;
    std::lock_guard<std::mutex> guard(g_lock);
    g_pipelines[pipeline] = (uint32_t)g_names.size();
    g_names.push_back(what);
    g_traits.push_back(traits);
}

PFN_vkVoidFunction crumbs_hook(VkDevice device, const char *name, PFN_vkVoidFunction below) {
    if (!below) return below;
    std::lock_guard<std::mutex> guard(g_lock);
    const auto found = g_devices.find(key(device));
    if (found == g_devices.end()) return below;
    Device &d = found->second;
#define TRACK(fn, field)                         \
    if (!std::strcmp(name, "vk" #fn)) {          \
        d.field = (PFN_vk##fn)below;             \
        return (PFN_vkVoidFunction)fn;           \
    }
    TRACK(CmdBindPipeline, bind)
    TRACK(CmdDispatch, dispatch)
    TRACK(CmdDispatchIndirect, indirect)
    TRACK(CmdTraceRaysKHR, rays)
    TRACK(CmdTraceRaysIndirectKHR, rays_indirect)
    TRACK(CmdExecuteGeneratedCommandsEXT, generated)
    TRACK(CmdBuildAccelerationStructuresKHR, build)
    TRACK(QueueSubmit, submit)
    TRACK(QueueSubmit2, submit2)
    TRACK(QueueBindSparse, sparse)
    TRACK(QueueWaitIdle, queue_idle)
    TRACK(DeviceWaitIdle, device_idle)
    TRACK(GetFenceStatus, fence)
    TRACK(GetSemaphoreCounterValue, counter)
#undef TRACK
    if (!std::strcmp(name, "vkQueueSubmit2KHR")) {
        d.submit2 = (PFN_vkQueueSubmit2)below;
        return (PFN_vkVoidFunction)QueueSubmit2;
    }
    if (!std::strcmp(name, "vkGetSemaphoreCounterValueKHR")) {
        d.counter = (PFN_vkGetSemaphoreCounterValue)below;
        return (PFN_vkVoidFunction)GetSemaphoreCounterValue;
    }
    return below;
}

void crumbs_lost(const void *handle, const char *call) {
    std::lock_guard<std::mutex> guard(g_lock);
    const auto found = g_devices.find(key(handle));
    if (found == g_devices.end() || found->second.reported) return;  // only the first time
    Device &d = found->second;
    d.reported = true;
    d.log("crumb: ---- card lost, seen in %s; what it was doing ----", call);
    for (size_t q = 0; q < d.queues.size(); q++) {
        uint32_t count = 0;
        d.get(d.queues[q], &count, nullptr);
        std::vector<VkCheckpointDataNV> data(count, {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
        if (count) d.get(d.queues[q], &count, data.data());
        uint64_t started = 0, finished = 0;
        for (uint32_t i = 0; i < count; i++) {
            const uint64_t number = (uintptr_t)data[i].pCheckpointMarker;
            if (data[i].stage == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) started = number;
            if (data[i].stage == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT) finished = number;
        }
        d.log("crumb: queue %u: %u markers", (unsigned)q, count);
        if (finished) report_one(d.log, "last finished", finished);
        if (started) report_one(d.log, "last started", started);
        // Everything in between in the same command list may still have been running.
        if (!started || !finished || started <= finished) continue;
        const Crumb &last = g_ring[started % kRing];
        if (last.number != started) continue;
        unsigned shown = 0;
        for (uint64_t n = started - 1; n > finished && shown < 12 && started - n < kRing; n--)
            if (g_ring[n % kRing].number == n && g_ring[n % kRing].cmd == last.cmd) {
                report_one(d.log, "maybe running", n);
                shown++;
            }
    }
}
