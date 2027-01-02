// Stage 3: report VK_KHR_ray_query on GPUs without it; every ray query answers "no hit".
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include "capture.h"
#include "crumbs.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
#include "driver_rt.h"
#include "stages.h"
#include "stable.h"
#include "vram.h"
#include "rayquery.h"

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

std::atomic<bool> g_rays_off{false};

namespace {

const char *const kLayerName = "VK_LAYER_GTX16_rt";

std::mutex g_lock;      // protects the two maps
std::mutex g_log_lock;  // protects the log file

void logf(const char *fmt, ...) {
    std::lock_guard<std::mutex> guard(g_log_lock);
    const char *path = std::getenv("GTX16_LOG");
    const char *name = path && *path ? path : "gtx16_layer.log";
    // Opening the file for every line was slow: keep it open, and flush so a crash loses nothing.
    static FILE *f = nullptr;
    static std::string opened;
    if (!f || opened != name) {
        if (f) std::fclose(f);
        f = std::fopen(name, "a");
        opened = name;
    }
    if (!f) return;
    // Seconds since the first line, to see what happened just before a crash.
    static const auto start = std::chrono::steady_clock::now();
    std::fprintf(f, "[%8.2f] ", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    va_list args;
    va_start(args, fmt);
    std::vfprintf(f, fmt, args);
    va_end(args);
    std::fputc('\n', f);
    std::fflush(f);
}

struct InstanceData {
    VkInstance instance;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance destroy;
    PFN_vkEnumerateDeviceExtensionProperties enum_ext;
    PFN_vkGetPhysicalDeviceProperties props;
    PFN_vkGetPhysicalDeviceMemoryProperties memory;
    PFN_vkGetPhysicalDeviceFeatures2 features2;
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory2;
    bool own_rays = false;  // this game uses the driver's ray tracing by itself: leave it alone
};

// The thread that keeps asking a device if it is still alive.
struct Watch {
    std::atomic<bool> stop{false}, done{false};
};
std::atomic<long long> g_last_picture{0};  // milliseconds; 0: none shown yet

long long now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct DeviceData {
    std::shared_ptr<Watch> watch;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyDevice destroy;
    PFN_vkCreateShaderModule create_shader;
    PFN_vkDestroyShaderModule destroy_shader;
    PFN_vkCreateComputePipelines create_compute;
    bool try_rays = false;  // a native game: build NVIDIA versions of its ray shaders
    PFN_vkCreateGraphicsPipelines create_graphics;
    PFN_vkCreateRayTracingPipelinesKHR create_ray_tracing;
    VkDevice handle = VK_NULL_HANDLE;
    bool fake = false;  // this device was given our fake ray query
    Capture *capture = nullptr;  // reads the program's triangles
    uint64_t scene = 0;          // address of their BVH; 0: every ray misses
    bool driver_only = false;    // no BVH of our own: what the driver cannot trace misses
    uint64_t own_scene() const { return driver_only ? 0 : scene; }
    unsigned shaders = 0;
    unsigned ray_query_shaders = 0;
    // For the crash log.
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    PFN_vkGetPhysicalDeviceMemoryProperties2 memory2 = nullptr;  // null: no memory report
    PFN_vkAllocateMemory allocate = nullptr;
    PFN_vkWaitSemaphores wait_semaphores = nullptr;
    PFN_vkWaitForFences wait_fences = nullptr;
    PFN_vkQueuePresentKHR present = nullptr;
};

std::unordered_map<void *, InstanceData> g_instances;
std::unordered_map<void *, DeviceData> g_devices;

// Vulkan objects of one instance/device share the same first pointer.
template <typename T> void *key(T handle) { return *reinterpret_cast<void **>(handle); }

bool uses_ray_query(const uint32_t *code, size_t bytes) {
    const size_t words = bytes / 4;
    if (!code || words < 5 || code[0] != 0x07230203u) return false;
    for (size_t i = 5; i < words;) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        if (op != 17 /* OpCapability: always first in a module */ || count < 2 || i + 1 >= words)
            break;
        if (code[i + 1] == 4472 /* RayQueryKHR */) return true;
        i += count;
    }
    return false;
}

// Games known to have their own way to use the driver's ray tracing pipelines. Adding ray query
// only makes them slower (Quake II RTX: 36 instead of 44 FPS on a GTX 1660 Ti). Not for the
// OURS, HIT and MISS modes (GTX16_DRIVER_RT=0), which test our own search on them.
bool has_own_rays(const VkApplicationInfo *app) {
    const char *ours = std::getenv("GTX16_DRIVER_RT"), *force = std::getenv("GTX16_FORCE");
    if ((ours && *ours == '0') || (force && *force == '1')) return false;
    return app && app->pEngineName && !std::strcmp(app->pEngineName, "vkpt");  // Quake II RTX
}

// True if we must pretend that this GPU has ray query.
// GTX16_FORCE=1 also does it on GPUs that have it (for testing).
bool needs_fake(const InstanceData &data, VkPhysicalDevice gpu) {
    uint32_t n = 0;
    data.enum_ext(gpu, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    data.enum_ext(gpu, nullptr, &n, exts.data());
    bool query = false, pipeline = false, structure = false;
    for (const auto &e : exts) {
        query |= !std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME);
        pipeline |= !std::strcmp(e.extensionName, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        structure |= !std::strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    }
    const char *force = std::getenv("GTX16_FORCE");
    return pipeline && structure && !data.own_rays && (!query || (force && *force == '1'));
}

InstanceData instance_of(VkPhysicalDevice gpu) {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_instances[key(gpu)];
}

InstanceData instance_of_handle(VkInstance instance) {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_instances[key(instance)];
}

DeviceData device_of(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_devices[key(device)];
}

// GTX16_TRIANGLE=1: trace against the program's triangles instead of always missing.
bool triangle_mode() {
    const char *on = std::getenv("GTX16_TRIANGLE");
    return on && *on == '1';
}

void count_rewrite(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    const unsigned n = ++g_devices[key(device)].ray_query_shaders;
    if (n <= 20 || n % 100 == 0) logf("ray query shader rewritten (%u so far)", n);
}

// The game's own shaders given to the driver since the last "load" line.
std::atomic<unsigned> g_built{0};
std::atomic<long long> g_built_us{0};  // time of all threads added up

struct BuildTimer {
    unsigned count;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~BuildTimer() {
        g_built += count;
        g_built_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
    }
};

// Once a second, also while no picture is shown: what keeps the PC busy.
void log_load() {
    static std::mutex lock;  // every device has its own watch thread
    static long long last = 0;
    std::lock_guard<std::mutex> guard(lock);
    if (now_ms() - last < 1000) return;
    last = now_ms();
    const unsigned built = g_built.exchange(0);
    const double work = g_built_us.exchange(0) / 1e6;
#ifdef _WIN32
    static unsigned long long old_game = 0, old_idle = 0, old_all = 0, old_read = 0;
    static DWORD old_faults = 0;
    auto ticks = [](const FILETIME &t) { return (unsigned long long)t.dwHighDateTime << 32 | t.dwLowDateTime; };
    FILETIME created, exited, kernel, user, idle, system_kernel, system_user;
    IO_COUNTERS io{};
    PROCESS_MEMORY_COUNTERS own{};
    MEMORYSTATUSEX ram{};
    ram.dwLength = sizeof ram;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user) ||
        !GetSystemTimes(&idle, &system_kernel, &system_user) || !GlobalMemoryStatusEx(&ram))
        return;
    GetProcessIoCounters(GetCurrentProcess(), &io);
    GetProcessMemoryInfo(GetCurrentProcess(), &own, sizeof own);
    const unsigned long long game = ticks(kernel) + ticks(user);
    const unsigned long long all = ticks(system_kernel) + ticks(system_user);  // kernel includes idle
    const unsigned long long rest = ticks(idle);
    if (old_all && all > old_all) {
        const double total = (double)(all - old_all);
        logf("load: CPU game %.0f%%, whole PC %.0f%% | free RAM %u of %u MB | game read %u MB, page faults %lu"
             " | game shaders built %u (%.1f s of work)",
             100 * (game - old_game) / total, 100 * (1 - (rest - old_idle) / total),
             (unsigned)(ram.ullAvailPhys >> 20), (unsigned)(ram.ullTotalPhys >> 20),
             (unsigned)((io.ReadTransferCount - old_read) >> 20), (unsigned long)(own.PageFaultCount - old_faults),
             built, work);
    }
    old_game = game;
    old_all = all;
    old_idle = rest;
    old_read = io.ReadTransferCount;
    old_faults = own.PageFaultCount;
#else
    if (built) logf("load: game shaders built %u (%.1f s of work)", built, work);
#endif
}

// How much graphics card memory the program uses, and how much Windows lets it have.
void log_memory(const DeviceData &data) {
    if (!data.memory2) return;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                             &budget};
    data.memory2(data.gpu, &memory);
    const auto &m = memory.memoryProperties;
    for (uint32_t i = 0; i < m.memoryHeapCount; i++)
        if (m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            logf("memory: heap %u uses %u MB, Windows budget %u MB", i, (unsigned)(budget.heapUsage[i] >> 20),
                 (unsigned)(budget.heapBudget[i] >> 20));
            // Only the large heap is the video memory that runs out.
            if (m.memoryHeaps[i].size > (1ull << 30)) vram_report(logf, m, i, budget.heapUsage[i]);
        }
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX own{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&own, sizeof own))
        logf("memory: the game's RAM + page file use is %u MB", (unsigned)(own.PrivateUsage >> 20));
#endif
}

// Called once a second. Says so once, in the log, when the program has used more
// video memory than Windows allows for 5 seconds in a row.
void check_memory_limit(const DeviceData &data) {
    static int seconds = 0;  // log_speed holds its lock
    static bool said = false;
    if (said || !data.memory2) return;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                             &budget};
    data.memory2(data.gpu, &memory);
    const auto &m = memory.memoryProperties;
    bool over = false;
    for (uint32_t i = 0; i < m.memoryHeapCount; i++)
        if (m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            // Only the large heap: the small one the processor can write to is often over.
            if (m.memoryHeaps[i].size > (1ull << 30) && budget.heapBudget[i] &&
                budget.heapUsage[i] > budget.heapBudget[i])
                over = true;
    seconds = over ? seconds + 1 : 0;
    if (seconds < 5) return;
    said = true;
    logf("WARNING: video memory is over the limit; lower the texture quality");
}

// Only the first time: after that every call fails the same way.
void check_lost(VkDevice device, const DeviceData &data, VkResult result, const char *call) {
    static std::atomic<bool> said{false};
    if (result != VK_ERROR_DEVICE_LOST || said.exchange(true)) return;
    logf("GRAPHICS CARD LOST, first seen in %s (shader modules: %u, ray query rewritten: %u)", call,
         data.shaders, data.ray_query_shaders);
    log_memory(data);
    crumbs_lost(device, call);
}

// The game can close before any of its own calls says "card lost". So ask all the time: the
// status of a fence that is never signalled changes only when the card is lost.
void start_watch(VkDevice device, DeviceData &data) {
    auto create = (PFN_vkCreateFence)data.gdpa(device, "vkCreateFence");
    auto status = (PFN_vkGetFenceStatus)data.gdpa(device, "vkGetFenceStatus");
    auto destroy = (PFN_vkDestroyFence)data.gdpa(device, "vkDestroyFence");
    const VkFenceCreateInfo info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    if (!create || !status || !destroy || create(device, &info, nullptr, &fence) != VK_SUCCESS) return;
    data.watch = std::make_shared<Watch>();
    // Detached: the game may end without destroying the device.
    std::thread([device, fence, status, destroy, watch = data.watch, copy = data] {
        long long said = 0;  // the picture after which we already reported a stall
        while (!watch->stop) {
            log_load();
            const VkResult result = status(device, fence);
            if (result == VK_ERROR_DEVICE_LOST) {
                check_lost(device, copy, result, "the layer's own watch");
                break;
            }
            const long long last = g_last_picture;
            if (last && last != said && now_ms() - last > 2000) {
                said = last;
                logf("no new picture for 2 seconds");
                log_memory(copy);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        destroy(device, fence, nullptr);
        watch->done = true;
    }).detach();
}

void stop_watch(const DeviceData &data) {
    if (!data.watch) return;
    data.watch->stop = true;
    for (int i = 0; i < 100 && !data.watch->done; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

void check_pipeline(VkDevice device, const DeviceData &data, VkResult result, const char *kind) {
    static std::atomic<unsigned> failed{0};
    check_lost(device, data, result, kind);
    if (result < 0 && ++failed <= 20) logf("%s pipeline FAILED: %d", kind, (int)result);
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info,
                                              const VkAllocationCallbacks *alloc,
                                              VkDeviceMemory *out) {
    const DeviceData data = device_of(device);
    const VkResult result = data.allocate(device, info, alloc, out);
    static std::atomic<unsigned> failed{0};
    if (result != VK_SUCCESS && ++failed <= 20) {
        logf("memory allocation FAILED: %d, %u MB, type %u", (int)result,
             (unsigned)(info->allocationSize >> 20), info->memoryTypeIndex);
        log_memory(data);
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL WaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *info,
                                              uint64_t timeout) {
    const DeviceData data = device_of(device);
    const VkResult result = data.wait_semaphores(device, info, timeout);
    check_lost(device, data, result, "vkWaitSemaphores");
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL WaitForFences(VkDevice device, uint32_t count, const VkFence *fences,
                                             VkBool32 all, uint64_t timeout) {
    const DeviceData data = device_of(device);
    const VkResult result = data.wait_fences(device, count, fences, all, timeout);
    check_lost(device, data, result, "vkWaitForFences");
    return result;
}

// Once a second, while pictures are shown: the speed of the last second and the memory use.
void log_speed(const DeviceData &data) {
    using Clock = std::chrono::steady_clock;
    static std::mutex lock;
    static Clock::time_point start, last;
    static unsigned frames = 0;
    static double slowest = 0;
    std::lock_guard<std::mutex> guard(lock);
    const Clock::time_point now = Clock::now();
    if (start == Clock::time_point{}) {
        start = last = now;
        log_memory(data);
        return;
    }
    const double frame = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    frames++;
    if (frame > slowest) slowest = frame;
    const double seconds = std::chrono::duration<double>(now - start).count();
    if (seconds < 1) return;
    logf("speed: %.1f fps, average frame %.1f ms, slowest %.1f ms", frames / seconds,
         seconds * 1000 / frames, slowest);
    log_memory(data);
    check_memory_limit(data);
    capture_report(data.capture);
    drv_report();
    crumbs_report();
    start = now;
    frames = 0;
    slowest = 0;
}

// F8 turns the ray tracing off and on while playing, to see whether a picture bug comes from
// it.
void check_ray_key() {
#ifdef _WIN32
    static std::atomic<bool> was_down{false};
    const bool down = (GetAsyncKeyState(VK_F8) & 0x8000) != 0;
    if (was_down.exchange(down) || !down) return;
    const bool off = !g_rays_off;
    g_rays_off = off;
    logf("F8: ray tracing %s", off ? "OFF" : "ON");
#endif
}

VKAPI_ATTR VkResult VKAPI_CALL QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *info) {
    DeviceData data;
    VkDevice device = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        data = g_devices[key(queue)];
        device = data.handle;
    }
    const VkResult result = data.present(queue, info);
    check_lost(device, data, result, "vkQueuePresentKHR");
    g_last_picture = now_ms();
    log_speed(data);
    check_ray_key();
    return result;
}

// The original code of ray query modules: a pipeline may need it rewritten differently.
std::unordered_map<VkShaderModule, std::vector<uint32_t>> g_ray_code;  // guarded by g_lock

#ifdef VK_EXT_descriptor_heap
// Following a descriptor table needs to know what a scene's descriptor holds on this card.
// Logs the first few next to the address they were made from.
VKAPI_ATTR VkResult VKAPI_CALL WriteResourceDescriptorsEXT(
    VkDevice device, uint32_t count, const VkResourceDescriptorInfoEXT *resources,
    const VkHostAddressRangeEXT *descriptors) {
    PFN_vkGetDeviceProcAddr gdpa;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        gdpa = g_devices[key(device)].gdpa;
    }
    auto next = (PFN_vkWriteResourceDescriptorsEXT)gdpa(device, "vkWriteResourceDescriptorsEXT");
    const VkResult result = next(device, count, resources, descriptors);
    static std::atomic<int> shown{0};
    for (uint32_t i = 0; result == VK_SUCCESS && i < count; i++) {
        if (resources[i].type != VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) continue;
        const VkDeviceAddressRangeEXT *range = resources[i].data.pAddressRange;
        if (!range || !range->address || shown++ >= 8) continue;
        uint64_t held[2] = {};
        std::memcpy(held, descriptors[i].address, descriptors[i].size < 16 ? descriptors[i].size : 16);
        logf("scene descriptor: address %llx, %u bytes, holds %llx %llx",
             (unsigned long long)range->address, (unsigned)descriptors[i].size,
             (unsigned long long)held[0], (unsigned long long)held[1]);
    }
    return result;
}
#endif

// What the ray query shader of this stage would need to move to the driver's ray tracing.
// Asked before the stage is changed.
uint32_t stage_traits(const VkPipelineShaderStageCreateInfo &stage) {
    if (stage.module) {
        std::lock_guard<std::mutex> guard(g_lock);
        const auto found = g_ray_code.find(stage.module);
        return found == g_ray_code.end()
                   ? 0
                   : ray_query_traits(found->second.data(), found->second.size() * 4);
    }
    for (auto *s = (const VkBaseInStructure *)stage.pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            auto *info = (const VkShaderModuleCreateInfo *)s;
            return ray_query_traits(info->pCode, info->codeSize);
        }
    return 0;
}

// Which scene bindings does this stage fill with an address from its push data? That is how
// vkd3d-proton passes a DirectX 12 root parameter when it uses the descriptor heap.
std::vector<PushScene> pushed_scenes(const VkPipelineShaderStageCreateInfo &stage) {
    std::vector<PushScene> found;
    bool ray;  // only shaders with ray query are worth a line in the log
    {
        std::lock_guard<std::mutex> guard(g_lock);
        ray = g_ray_code.count(stage.module) != 0;
    }
    for (auto *s = (const VkBaseInStructure *)stage.pNext; s && !ray; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            auto *info = (const VkShaderModuleCreateInfo *)s;
            ray = uses_ray_query(info->pCode, info->codeSize);
        }
#ifdef VK_EXT_descriptor_heap
    for (auto *s = (const VkBaseInStructure *)stage.pNext; s; s = s->pNext) {
        if (s->sType != VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT) continue;
        auto *info = (const VkShaderDescriptorSetAndBindingMappingInfoEXT *)s;
        for (uint32_t i = 0; i < info->mappingCount; i++) {
            const auto &m = info->pMappings[i];
            if (!(m.resourceMask & VK_SPIRV_RESOURCE_TYPE_ACCELERATION_STRUCTURE_BIT_EXT)) continue;
            const auto &d = m.sourceData.pushIndex;
            const bool table = m.source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT;
            if (!table && m.source != VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT) {
                if (ray)
                    logf("scene binding %u.%u comes from descriptor source %d: not followed yet",
                         m.descriptorSet, m.firstBinding, (int)m.source);
                continue;
            }
            if (ray && table)
                logf("scene binding %u.%u comes from a descriptor table (heap offset %u, push "
                     "offset %u, stride %u)", m.descriptorSet, m.firstBinding, d.heapOffset,
                     d.pushOffset, d.heapIndexStride);
            for (uint32_t k = 0; k < m.bindingCount && k < 16; k++)
                found.push_back(
                    table ? PushScene{m.descriptorSet, m.firstBinding + k, d.pushOffset,
                                      d.heapOffset + k * d.heapArrayStride, d.heapIndexStride}
                          : PushScene{m.descriptorSet, m.firstBinding + k,
                                      m.sourceData.pushAddressOffset});
        }
    }
#endif
    return found;
}

// The ray generation version of a compute shader, if it can be moved to the driver's ray
// tracing. Made from the program's own code, so call it before the stage is changed.
bool raygen_code(VkDevice device, uint64_t scene, const VkPipelineShaderStageCreateInfo &stage,
                 std::vector<uint32_t> &out, uint32_t size[3]) {
    std::vector<uint32_t> original;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        const auto found = g_ray_code.find(stage.module);
        if (stage.module && found != g_ray_code.end()) original = found->second;
    }
    for (auto *s = (const VkBaseInStructure *)stage.pNext; s && original.empty(); s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            auto *info = (const VkShaderModuleCreateInfo *)s;
            original.assign(info->pCode, info->pCode + info->codeSize / 4);
        }
    const uint32_t traits = ray_query_traits(original.data(), original.size() * 4);
    if (!traits || (traits & (kNotCompute | kSharedMemory | kGroupBarrier | kWaveOps))) return false;
    return remove_ray_query(original.data(), original.size() * 4, out, scene, pushed_scenes(stage), true) &&
           make_raygen(out, size);
}

// Some programs put the shader code inside the pipeline instead of a shader module.
// This swaps in the new code for one call and puts the old code back afterwards.
struct InlineShaders {
    struct Saved {
        VkShaderModuleCreateInfo *info;
        const uint32_t *code;
        size_t size;
    };
    std::vector<Saved> saved;
    std::vector<std::vector<uint32_t>> code;
    std::vector<std::pair<VkPipelineShaderStageCreateInfo *, VkShaderModule>> swapped;
    std::vector<VkShaderModule> temporary;  // made for this one call
    VkDevice owner = VK_NULL_HANDLE;
    PFN_vkDestroyShaderModule destroy = nullptr;

    void patch(VkDevice device, uint64_t scene, const VkPipelineShaderStageCreateInfo &stage) {
        const std::vector<PushScene> pushed = pushed_scenes(stage);
        if (stage.module && !pushed.empty()) remake(device, scene, stage, pushed);
        for (auto *s = (const VkBaseInStructure *)stage.pNext; s; s = s->pNext) {
            if (s->sType != VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) continue;
            auto *info = (VkShaderModuleCreateInfo *)s;
            std::vector<uint32_t> changed;
            if (!remove_ray_query(info->pCode, info->codeSize, changed, scene, pushed)) continue;
            saved.push_back({info, info->pCode, info->codeSize});
            code.push_back(std::move(changed));
            info->pCode = code.back().data();  // moving the outer vector keeps this address
            info->codeSize = code.back().size() * 4;
            count_rewrite(device);
        }
    }
    // A module was made without knowing about the mapping: make one that follows it.
    void remake(VkDevice device, uint64_t scene, const VkPipelineShaderStageCreateInfo &stage,
                const std::vector<PushScene> &pushed) {
        std::vector<uint32_t> original, changed;
        PFN_vkCreateShaderModule create;
        PFN_vkGetDeviceProcAddr gdpa;
        {
            std::lock_guard<std::mutex> guard(g_lock);
            const auto found = g_ray_code.find(stage.module);
            if (found == g_ray_code.end()) return;
            original = found->second;
            create = g_devices[key(device)].create_shader;
            gdpa = g_devices[key(device)].gdpa;
        }
        if (!remove_ray_query(original.data(), original.size() * 4, changed, scene, pushed)) return;
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = changed.size() * 4;
        info.pCode = changed.data();
        VkShaderModule made = VK_NULL_HANDLE;
        if (create(device, &info, nullptr, &made) != VK_SUCCESS) return;
        owner = device;
        destroy = (PFN_vkDestroyShaderModule)gdpa(device, "vkDestroyShaderModule");
        auto *writable = const_cast<VkPipelineShaderStageCreateInfo *>(&stage);
        swapped.push_back({writable, stage.module});
        writable->module = made;
        temporary.push_back(made);
    }
    ~InlineShaders() {
        for (size_t i = swapped.size(); i--;) swapped[i].first->module = swapped[i].second;
        for (VkShaderModule module : temporary) destroy(owner, module, nullptr);
        for (size_t i = saved.size(); i--;) {
            saved[i].info->pCode = saved[i].code;
            saved[i].info->codeSize = saved[i].size;
        }
    }
};

VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(
    VkDevice device, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo *infos,
    const VkAllocationCallbacks *alloc, VkPipeline *out) {
    const DeviceData data = device_of(device);
    std::vector<std::string> names(count);
    std::vector<uint32_t> traits(count);
    for (uint32_t i = 0; i < count; i++) names[i] = "compute " + crumbs_stage(infos[i].stage);
    for (uint32_t i = 0; i < count; i++) traits[i] = stage_traits(infos[i].stage);
    std::vector<std::vector<uint32_t>> raygen(count);
    std::vector<uint32_t> sizes(count * 3);
    if (data.fake && data.scene && drv_on(device))
        for (uint32_t i = 0; i < count; i++)
            if (!raygen_code(device, data.scene, infos[i].stage, raygen[i], &sizes[i * 3])) raygen[i].clear();
    // Made now: the code below is the program's own only until the stages are changed.
    std::vector<std::vector<uint32_t>> trial(count);
    std::vector<bool> tried(count);
    std::vector<uint32_t> group(count * 3);
    if (data.try_rays && data.scene)
        for (uint32_t i = 0; i < count; i++) {
            tried[i] = traits[i] != 0;
            if (tried[i] && !raygen_code(device, data.scene, infos[i].stage, trial[i], &group[i * 3])) trial[i].clear();
        }
    InlineShaders shaders;
    if (data.fake)
        for (uint32_t i = 0; i < count; i++) shaders.patch(device, data.own_scene(), infos[i].stage);
    VkResult result;
    {
        BuildTimer timer{count};
        result = data.create_compute(device, cache, count, infos, alloc, out);
    }
    for (uint32_t i = 0; result >= 0 && i < count; i++) crumbs_pipeline(out[i], names[i], traits[i]);
    for (uint32_t i = 0; result >= 0 && i < count; i++)
        if (out[i] && !raygen[i].empty()) drv_pipeline(device, out[i], infos[i], raygen[i], &sizes[i * 3]);
    for (uint32_t i = 0; result >= 0 && i < count; i++)
        if (out[i] && tried[i]) stages_raygen(device, out[i], cache, infos[i], trial[i], &group[i * 3]);
    check_pipeline(device, data, result, "compute");
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateGraphicsPipelines(
    VkDevice device, VkPipelineCache cache, uint32_t count, const VkGraphicsPipelineCreateInfo *infos,
    const VkAllocationCallbacks *alloc, VkPipeline *out) {
    const DeviceData data = device_of(device);
    std::vector<std::string> names(count, "graphics");
    for (uint32_t i = 0; i < count; i++)
        for (uint32_t j = 0; infos[i].pStages && j < infos[i].stageCount; j++)
            names[i] += " " + crumbs_stage(infos[i].pStages[j]);
    InlineShaders shaders;
    if (data.fake)
        for (uint32_t i = 0; i < count; i++)
            for (uint32_t j = 0; infos[i].pStages && j < infos[i].stageCount; j++)
                shaders.patch(device, data.own_scene(), infos[i].pStages[j]);
    VkResult result;
    {
        BuildTimer timer{count};
        result = data.create_graphics(device, cache, count, infos, alloc, out);
    }
    for (uint32_t i = 0; result >= 0 && i < count; i++) crumbs_pipeline(out[i], names[i]);
    check_pipeline(device, data, result, "graphics");
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateRayTracingPipelinesKHR(
    VkDevice device, VkDeferredOperationKHR deferred, VkPipelineCache cache, uint32_t count,
    const VkRayTracingPipelineCreateInfoKHR *infos, const VkAllocationCallbacks *alloc,
    VkPipeline *out) {
    const DeviceData data = device_of(device);
    // With a deferred operation the driver reads the code later, so it cannot be swapped here.
    std::vector<std::string> names(count, "ray tracing");
    for (uint32_t i = 0; i < count; i++)
        for (uint32_t j = 0; j < infos[i].stageCount && j < 8; j++)
            names[i] += " " + crumbs_stage(infos[i].pStages[j]);
    InlineShaders shaders;
    if (data.fake && !deferred)
        for (uint32_t i = 0; i < count; i++)
            for (uint32_t j = 0; j < infos[i].stageCount; j++)
                shaders.patch(device, data.own_scene(), infos[i].pStages[j]);
    const VkResult result =
        data.create_ray_tracing(device, deferred, cache, count, infos, alloc, out);
    for (uint32_t i = 0; result >= 0 && !deferred && i < count; i++) crumbs_pipeline(out[i], names[i]);
    check_pipeline(device, data, result, "ray tracing");
    return result;
}

VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceFeatures2(VkPhysicalDevice gpu,
                                                      VkPhysicalDeviceFeatures2 *features) {
    const InstanceData data = instance_of(gpu);
    data.features2(gpu, features);
    if (!needs_fake(data, gpu)) return;
    for (auto *s = (VkBaseOutStructure *)features->pNext; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
            ((VkPhysicalDeviceRayQueryFeaturesKHR *)s)->rayQuery = VK_TRUE;
        // With module identifiers, vkd3d-proton builds cached pipelines without giving us
        // the shader code, so there is nothing to rewrite.
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT)
            ((VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT *)s)->shaderModuleIdentifier =
                VK_FALSE;
    }
}

void log_gpu(const InstanceData &data, VkPhysicalDevice gpu) {
    VkPhysicalDeviceProperties p{};
    data.props(gpu, &p);
    logf("GPU: %s (vendor 0x%04x, Vulkan %u.%u.%u)", p.deviceName, p.vendorID,
         VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
         VK_API_VERSION_PATCH(p.apiVersion));

    uint32_t n = 0;
    data.enum_ext(gpu, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    data.enum_ext(gpu, nullptr, &n, exts.data());
    auto has = [&](const char *name) {
        for (const auto &e : exts)
            if (!std::strcmp(e.extensionName, name)) return true;
        return false;
    };

    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rq{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    auto chain = [&](void *s) {
        auto *base = static_cast<VkBaseOutStructure *>(s);
        base->pNext = static_cast<VkBaseOutStructure *>(f2.pNext);
        f2.pNext = base;
    };
    if (has("VK_KHR_acceleration_structure")) chain(&as);
    if (has("VK_KHR_ray_tracing_pipeline")) chain(&rt);
    if (has("VK_KHR_ray_query")) chain(&rq);
    if (!data.features2) {
        logf("  cannot read ray tracing features");
        return;
    }
    data.features2(gpu, &f2);
    logf("  accelerationStructure: %u", as.accelerationStructure);
    logf("  rayTracingPipeline: %u", rt.rayTracingPipeline);
    logf("  rayTraversalPrimitiveCulling: %u", rt.rayTraversalPrimitiveCulling);
    logf("  rayQuery: %u", rq.rayQuery);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo *info,
                                              const VkAllocationCallbacks *alloc,
                                              VkInstance *out) {
    auto *link = (VkLayerInstanceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerInstanceCreateInfo *)link->pNext;
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;  // move on for the next layer
    auto create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = create(info, alloc, out);
    if (result != VK_SUCCESS) return result;

    InstanceData data{};
    data.instance = *out;
    data.gipa = gipa;
#define GET(field, name) data.field = (PFN_##name)gipa(*out, #name)
    GET(destroy, vkDestroyInstance);
    GET(enum_ext, vkEnumerateDeviceExtensionProperties);
    GET(props, vkGetPhysicalDeviceProperties);
    GET(memory, vkGetPhysicalDeviceMemoryProperties);
    GET(features2, vkGetPhysicalDeviceFeatures2);
    GET(memory2, vkGetPhysicalDeviceMemoryProperties2);
#undef GET
    if (!data.memory2)
        data.memory2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(*out, "vkGetPhysicalDeviceMemoryProperties2KHR");
    if (!data.features2)
        data.features2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*out, "vkGetPhysicalDeviceFeatures2KHR");
    const VkApplicationInfo *app = info->pApplicationInfo;
    data.own_rays = has_own_rays(app);
    {
        std::lock_guard<std::mutex> guard(g_lock);
        g_instances[key(*out)] = data;
    }
    logf("--- layer loaded, instance created ---");
    logf("app: %s", app && app->pApplicationName ? app->pApplicationName : "(none)");
    logf("engine: %s", app && app->pEngineName ? app->pEngineName : "(none)");
    if (data.own_rays)
        logf("stepping aside: this game has its own ray tracing, so ray query is not added");
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance instance, const VkAllocationCallbacks *alloc) {
    if (!instance) return;
    InstanceData data;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        data = g_instances[key(instance)];
        g_instances.erase(key(instance));
    }
    logf("instance destroyed");
    data.destroy(instance, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice gpu, const VkDeviceCreateInfo *info,
                                            const VkAllocationCallbacks *alloc, VkDevice *out) {
    auto *link = (VkLayerDeviceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerDeviceCreateInfo *)link->pNext;
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;

    InstanceData inst;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        inst = g_instances[key(gpu)];
    }
    // For the queue and command buffer we make ourselves.
    PFN_vkSetDeviceLoaderData set_loader_data = nullptr;
    for (auto *s = (const VkLayerDeviceCreateInfo *)info->pNext; s;
         s = (const VkLayerDeviceCreateInfo *)s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
            s->function == VK_LOADER_DATA_CALLBACK)
            set_loader_data = s->u.pfnSetDeviceLoaderData;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = (PFN_vkCreateDevice)gipa(inst.instance, "vkCreateDevice");
    if (!create) return VK_ERROR_INITIALIZATION_FAILED;

    log_gpu(inst, gpu);
    logf("device extensions asked for: %u", info->enabledExtensionCount);
    for (uint32_t i = 0; i < info->enabledExtensionCount; i++)
        logf("  %s", info->ppEnabledExtensionNames[i]);

    // The driver does not know our fake extension: take it out of the request.
    VkDeviceCreateInfo changed = *info;
    std::vector<const char *> names;
    bool fake = false;
    const bool can_fake = needs_fake(inst, gpu);
    for (uint32_t i = 0; i < info->enabledExtensionCount; i++) {
        if (can_fake && !std::strcmp(info->ppEnabledExtensionNames[i], VK_KHR_RAY_QUERY_EXTENSION_NAME))
            fake = true;
        else
            names.push_back(info->ppEnabledExtensionNames[i]);
    }
    VkBaseOutStructure *before = nullptr, *removed = nullptr;
    if (fake) {
        changed.enabledExtensionCount = (uint32_t)names.size();
        changed.ppEnabledExtensionNames = names.data();
        for (auto *s = (VkBaseOutStructure *)changed.pNext, *prev = (VkBaseOutStructure *)nullptr; s;
             prev = s, s = s->pNext) {
            if (s->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR) continue;
            before = prev;
            removed = s;
            if (prev) prev->pNext = s->pNext;
            else changed.pNext = s->pNext;
            break;
        }
        logf("ray query: faked (%s)", triangle_mode() ? "program's triangles" : "every ray misses");
    }

    // Crash tracking needs an NVIDIA extension: add it if the card has it.
    uint32_t n = 0;
    inst.enum_ext(gpu, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    inst.enum_ext(gpu, nullptr, &n, exts.data());
    bool crumbs = false;
    const char *off = std::getenv("GTX16_CRUMBS");
    for (const auto &e : exts)
        if (!std::strcmp(e.extensionName, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME))
            crumbs = !off || *off != '0';
    if (crumbs) {
        bool asked = false;
        for (const char *name : names)
            asked |= !std::strcmp(name, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
        if (!asked) names.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
        changed.enabledExtensionCount = (uint32_t)names.size();
        changed.ppEnabledExtensionNames = names.data();
    }

    // Our scene buffer is read through its address, so that feature must be on.
    VkPhysicalDeviceBufferDeviceAddressFeatures address{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkBool32 *flag = nullptr, old = VK_FALSE;
    if (fake && triangle_mode()) {
        for (auto *s = (VkBaseOutStructure *)changed.pNext; s && !flag; s = s->pNext) {
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
                flag = &((VkPhysicalDeviceVulkan12Features *)s)->bufferDeviceAddress;
            else if (s->sType == address.sType)
                flag = &((VkPhysicalDeviceBufferDeviceAddressFeatures *)s)->bufferDeviceAddress;
        }
        if (flag) {
            old = *flag;
            *flag = VK_TRUE;
        } else {
            address.bufferDeviceAddress = VK_TRUE;
            address.pNext = (void *)changed.pNext;
            changed.pNext = &address;
        }
    }

    // Also the feature that lets the next run get the same address, if the card has it.
    VkBool32 *replay = nullptr, old_replay = VK_FALSE;
    if (fake && triangle_mode()) {
        VkPhysicalDeviceBufferDeviceAddressFeatures can{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
        VkPhysicalDeviceFeatures2 all{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &can};
        if (inst.features2) inst.features2(gpu, &all);
        for (auto *s = (VkBaseOutStructure *)changed.pNext; s && !replay; s = s->pNext) {
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
                replay = &((VkPhysicalDeviceVulkan12Features *)s)->bufferDeviceAddressCaptureReplay;
            else if (s->sType == address.sType)
                replay = &((VkPhysicalDeviceBufferDeviceAddressFeatures *)s)->bufferDeviceAddressCaptureReplay;
        }
        g_stable = replay && can.bufferDeviceAddressCaptureReplay;
        if (replay) {
            old_replay = *replay;
            if (g_stable) *replay = VK_TRUE;
        }
    }

    const bool driver = fake && triangle_mode() && drv_features(changed);
    std::vector<const char *> with_saving;
    if (driver) drv_save_features(changed, exts, with_saving);
    // First step towards NVIDIA's search for games that only ask for ray query (native Vulkan
    // games): turn ray tracing pipelines on for them. Nothing uses it yet.
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR pipelines{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    std::vector<const char *> with_pipelines;
    bool turned_on = false;
    const char *wish = std::getenv("GTX16_DRIVER_RT");
    if (fake && !driver && triangle_mode() && (!wish || *wish != '0')) {
        bool has = false, structures = false, asked = false, feature = false;
        for (const auto &e : exts) has |= !std::strcmp(e.extensionName, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
        for (uint32_t i = 0; i < changed.enabledExtensionCount; i++) {
            const char *name = changed.ppEnabledExtensionNames[i];
            structures |= !std::strcmp(name, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            asked |= !std::strcmp(name, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
            with_pipelines.push_back(name);
        }
        for (auto *s = (const VkBaseInStructure *)changed.pNext; s; s = s->pNext)
            feature |= s->sType == pipelines.sType;
        if (has && structures && !asked && !feature) {
            with_pipelines.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
            changed.enabledExtensionCount = (uint32_t)with_pipelines.size();
            changed.ppEnabledExtensionNames = with_pipelines.data();
            pipelines.rayTracingPipeline = VK_TRUE;
            pipelines.pNext = (void *)changed.pNext;
            changed.pNext = &pipelines;
            turned_on = true;
            logf("ray tracing pipelines: turned on by the layer (not used yet)");
        } else {
            logf("ray tracing pipelines: left as the program asked (card has them: %d)", (int)has);
        }
    }
    if (fake) {
        // Says which layer file runs and why, so a wrong one is easy to spot.
        auto set = [](const char *name) { const char *v = std::getenv(name); return v ? v : "not set"; };
        char file[512] = "unknown";
#ifdef _WIN32
        HMODULE self = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(&ray_query_traits), &self))
            GetModuleFileNameA(self, file, sizeof(file));
#endif
        logf("layer file: %s", file);
        logf("NVIDIA ray tracing wanted: %s (GTX16_DRIVER_RT %s, GTX16_SKIP_DRIVER %s, GTX16_NO_OWN_SCENE %s)",
             driver ? "yes" : "no", set("GTX16_DRIVER_RT"), set("GTX16_SKIP_DRIVER"), set("GTX16_NO_OWN_SCENE"));
    }
    VkResult result = create(gpu, &changed, alloc, out);
    if (replay) *replay = old_replay;
    if (flag) *flag = old;
    if (before) before->pNext = removed;  // give the program its list back
    logf("vkCreateDevice result: %d", (int)result);
    if (result != VK_SUCCESS) return result;

    if (turned_on && inst.memory) {
        VkPhysicalDeviceMemoryProperties memory;
        inst.memory(gpu, &memory);
        stages_device(*out, gdpa, memory, logf);
    }

    DeviceData data{};
    data.gdpa = gdpa;
    data.destroy = (PFN_vkDestroyDevice)gdpa(*out, "vkDestroyDevice");
    data.create_shader = (PFN_vkCreateShaderModule)gdpa(*out, "vkCreateShaderModule");
    data.destroy_shader = (PFN_vkDestroyShaderModule)gdpa(*out, "vkDestroyShaderModule");
    data.create_compute = (PFN_vkCreateComputePipelines)gdpa(*out, "vkCreateComputePipelines");
    data.create_graphics = (PFN_vkCreateGraphicsPipelines)gdpa(*out, "vkCreateGraphicsPipelines");
    data.create_ray_tracing =
        (PFN_vkCreateRayTracingPipelinesKHR)gdpa(*out, "vkCreateRayTracingPipelinesKHR");
    data.handle = *out;
    data.fake = fake;
    data.gpu = gpu;
    data.try_rays = turned_on;
    if (crumbs) crumbs_device(*out, gdpa, logf);
    for (const auto &e : exts)
        if (!std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) data.memory2 = inst.memory2;
    data.allocate = (PFN_vkAllocateMemory)gdpa(*out, "vkAllocateMemory");
    data.wait_semaphores = (PFN_vkWaitSemaphores)gdpa(*out, "vkWaitSemaphores");
    if (!data.wait_semaphores)
        data.wait_semaphores = (PFN_vkWaitSemaphores)gdpa(*out, "vkWaitSemaphoresKHR");
    data.wait_fences = (PFN_vkWaitForFences)gdpa(*out, "vkWaitForFences");
    data.present = (PFN_vkQueuePresentKHR)gdpa(*out, "vkQueuePresentKHR");
    if (fake && triangle_mode() && inst.memory) {
        VkPhysicalDeviceMemoryProperties memory;
        inst.memory(gpu, &memory);
        VkPhysicalDeviceProperties about{};
        if (inst.props) inst.props(gpu, &about);
        // One of the program's queue families that can clear a buffer.
        auto families_of = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(
            inst.instance, "vkGetPhysicalDeviceQueueFamilyProperties");
        uint32_t count = 0;
        families_of(gpu, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        families_of(gpu, &count, families.data());
        const VkQueueFlags can =
            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        uint32_t family = UINT32_MAX;
        for (uint32_t i = 0; i < info->queueCreateInfoCount && family == UINT32_MAX; i++) {
            const auto &q = info->pQueueCreateInfos[i];
            if (!q.flags && q.queueFamilyIndex < count && (families[q.queueFamilyIndex].queueFlags & can))
                family = q.queueFamilyIndex;
        }
        // GTX16_NO_OWN_SCENE=1: only the driver traces. Saves building and keeping our BVH.
        const char *slim = std::getenv("GTX16_NO_OWN_SCENE");
        if (driver && slim && *slim == '1') {
            drv_device(*out, gpu, gdpa, memory, logf);
            const uint64_t slot = drv_heap_slot(*out);
            if (slot) {
                data.driver_only = true;
                data.scene = slot;  // the shaders read the heap's address and the scene there
                logf("our own scene is OFF: jobs the driver cannot trace hit nothing");
            }
        }
        if (!data.driver_only && set_loader_data && family != UINT32_MAX) {
            data.capture = capture_create(*out, gdpa, memory, about.limits.timestampPeriod, logf,
                                          family, set_loader_data);
            data.scene = capture_address(data.capture);
            if (data.scene) capture_keep_address(data.capture, gdpa);
        }
        if (!data.scene) logf("could not make the scene buffer: every ray misses");
        if (data.scene && driver && !drv_on(*out)) drv_device(*out, gpu, gdpa, memory, logf);
    }
    std::lock_guard<std::mutex> guard(g_lock);
    start_watch(*out, data);
    g_devices[key(*out)] = data;
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc) {
    if (!device) return;
    DeviceData data;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        data = g_devices[key(device)];
        g_devices.erase(key(device));
    }
    logf("device destroyed (shader modules: %u, ray query shaders rewritten: %u)", data.shaders,
         data.ray_query_shaders);
    log_memory(data);
    stop_watch(data);
    drv_destroy(device);
    stages_destroy(device);
    capture_destroy(data.capture);
    crumbs_forget_device(device);
    data.destroy(device, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateShaderModule(VkDevice device,
                                                  const VkShaderModuleCreateInfo *info,
                                                  const VkAllocationCallbacks *alloc,
                                                  VkShaderModule *out) {
    const bool ray = uses_ray_query(info->pCode, info->codeSize);
    PFN_vkCreateShaderModule next;
    unsigned number;
    bool fake;
    uint64_t scene;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        DeviceData &data = g_devices[key(device)];
        next = data.create_shader;
        number = ++data.shaders;
        fake = data.fake;
        scene = data.own_scene();
    }
    // E-Day diagnostics: report the SPIR-V header and capabilities for every
    // early module, and for every ray query module. This distinguishes "no ray-query capability" from a
    // detector/parser problem without changing the shader sent to the driver.
    if (ray || number <= 120) {
        const uint32_t *words = info->pCode;
        const size_t word_count = info->codeSize / sizeof(uint32_t);
        if (words && word_count >= 5 && words[0] == 0x07230203u) {
            char capabilities[192] = {};
            size_t used = 0;
            for (size_t i = 5; i < word_count;) {
                const uint32_t count = words[i] >> 16;
                const uint32_t op = words[i] & 0xffff;
                if (!count || i + count > word_count) break;
                if (op != 17 /* OpCapability */) break;
                for (uint32_t j = 1; j < count && used + 16 < sizeof(capabilities); ++j) {
                    const int written = std::snprintf(capabilities + used,
                        sizeof(capabilities) - used, "%s%u", used ? "," : "", words[i + j]);
                    if (written < 0) break;
                    used += (size_t)written;
                }
                i += count;
            }
            logf("shader module #%u: %u bytes, SPIR-V %u.%u, bound %u, ray query: %s, capabilities: [%s]",
                 number, (unsigned)info->codeSize, (words[1] >> 16) & 0xff,
                 (words[1] >> 8) & 0xff, words[3], ray ? "YES" : "no", capabilities);
        } else {
            logf("shader module #%u: %u bytes, non-SPIR-V or invalid header, magic=%08x, ray query: %s",
                 number, (unsigned)info->codeSize, words && word_count ? words[0] : 0,
                 ray ? "YES" : "no");
        }
    }
    std::vector<uint32_t> changed;
    if (!fake || !remove_ray_query(info->pCode, info->codeSize, changed, scene)) {
        if (fake && ray) logf("ray query shader #%u NOT rewritten: the driver gets it as it is", number);
        const VkResult result = next(device, info, alloc, out);
        if (result == VK_SUCCESS) crumbs_shader(*out, info->pCode, info->codeSize, ray);
        if (result == VK_SUCCESS) {  // the handle may have belonged to a ray query module
            std::lock_guard<std::mutex> guard(g_lock);
            g_ray_code.erase(*out);
        }
        return result;
    }
    count_rewrite(device);
    VkShaderModuleCreateInfo copy = *info;
    copy.pCode = changed.data();
    copy.codeSize = changed.size() * 4;
    const VkResult result = next(device, &copy, alloc, out);
    if (result == VK_SUCCESS) crumbs_shader(*out, info->pCode, info->codeSize, ray);
    if (result == VK_SUCCESS) {  // replaces what an old module with this handle had
        std::lock_guard<std::mutex> guard(g_lock);
        g_ray_code[*out].assign(info->pCode, info->pCode + info->codeSize / 4);
    }
    return result;
}

// The driver reuses handles: a destroyed module's code must not be taken for a new one's.
VKAPI_ATTR void VKAPI_CALL DestroyShaderModule(VkDevice device, VkShaderModule module,
                                               const VkAllocationCallbacks *alloc) {
    PFN_vkDestroyShaderModule next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_devices[key(device)].destroy_shader;
        g_ray_code.erase(module);
    }
    crumbs_forget_shader(module);
    next(device, module, alloc);
}

// The queues are needed to ask what they were doing when the card was lost.
VKAPI_ATTR void VKAPI_CALL GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index,
                                          VkQueue *out) {
    auto next = (PFN_vkGetDeviceQueue)device_of(device).gdpa(device, "vkGetDeviceQueue");
    next(device, family, index, out);
    crumbs_queue(device, *out);
}

VKAPI_ATTR void VKAPI_CALL GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2 *info,
                                           VkQueue *out) {
    auto next = (PFN_vkGetDeviceQueue2)device_of(device).gdpa(device, "vkGetDeviceQueue2");
    next(device, info, out);
    crumbs_queue(device, *out);
}

VKAPI_ATTR VkResult VKAPI_CALL EnumerateInstanceLayerProperties(uint32_t *count,
                                                                VkLayerProperties *props) {
    if (!props) {
        *count = 1;
        return VK_SUCCESS;
    }
    if (*count < 1) return VK_INCOMPLETE;
    *count = 1;
    std::memset(props, 0, sizeof(*props));
    std::strcpy(props->layerName, kLayerName);
    std::strcpy(props->description, "GTX 16 ray tracing layer");
    props->specVersion = VK_API_VERSION_1_3;
    props->implementationVersion = 1;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL EnumerateInstanceExtensionProperties(const char *layer,
                                                                    uint32_t *count,
                                                                    VkExtensionProperties *) {
    if (!layer || std::strcmp(layer, kLayerName)) return VK_ERROR_LAYER_NOT_PRESENT;
    *count = 0;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL EnumerateDeviceExtensionProperties(VkPhysicalDevice gpu,
                                                                  const char *layer,
                                                                  uint32_t *count,
                                                                  VkExtensionProperties *props) {
    if (layer && !std::strcmp(layer, kLayerName)) {
        *count = 0;
        return VK_SUCCESS;
    }
    const InstanceData data = instance_of(gpu);
    if (layer || !needs_fake(data, gpu)) return data.enum_ext(gpu, layer, count, props);

    uint32_t n = 0;
    VkResult result = data.enum_ext(gpu, nullptr, &n, nullptr);
    if (result != VK_SUCCESS) return result;
    std::vector<VkExtensionProperties> all(n);
    result = data.enum_ext(gpu, nullptr, &n, all.data());
    if (result != VK_SUCCESS) return result;
    all.resize(n);
    bool listed = false;
    for (const auto &e : all)
        listed |= !std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    if (!listed)
        all.push_back({VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_RAY_QUERY_SPEC_VERSION});
    const uint32_t total = (uint32_t)all.size();
    if (!props) {
        *count = total;
        return VK_SUCCESS;
    }
    const uint32_t given = *count < total ? *count : total;
    std::memcpy(props, all.data(), given * sizeof(*props));
    *count = given;
    return given < total ? VK_INCOMPLETE : VK_SUCCESS;
}

// The test program calls this to prove the layer is active.
VKAPI_ATTR uint32_t VKAPI_CALL Gtx16Stage() { return 4; }
// Only found by the test program when rays really are traced against the test scene.
VKAPI_ATTR uint32_t VKAPI_CALL Gtx16Triangle() { return 1; }

#define HOOK(name, fn) \
    if (!std::strcmp(wanted, name)) return (PFN_vkVoidFunction)fn

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char *wanted);

PFN_vkVoidFunction device_function(VkDevice device, const char *wanted) {
    PFN_vkGetDeviceProcAddr next;
    bool capturing;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_devices[key(device)].gdpa;
        capturing = g_devices[key(device)].capture != nullptr;
    }
    PFN_vkVoidFunction hook = capturing ? capture_hook(wanted) : nullptr;
    // Crash tracking goes on top of the scene capture, or straight on the driver.
    PFN_vkVoidFunction below = next(device, wanted);
    if (hook && below) below = hook;
    const PFN_vkVoidFunction ours = drv_hook(device, wanted, below);
    const PFN_vkVoidFunction tracked = crumbs_hook(device, wanted, ours);
    if (tracked != below) return tracked;
    if (hook) return below;
    HOOK("vkGetDeviceQueue", GetDeviceQueue);
    HOOK("vkGetDeviceQueue2", GetDeviceQueue2);
    HOOK("vkGetDeviceProcAddr", GetDeviceProcAddr);
    HOOK("vkDestroyDevice", DestroyDevice);
    HOOK("vkCreateShaderModule", CreateShaderModule);
    HOOK("vkDestroyShaderModule", DestroyShaderModule);
    HOOK("vkGtx16Stage", Gtx16Stage);
    HOOK("vkCreateComputePipelines", CreateComputePipelines);
    if (!std::strcmp(wanted, "vkGtx16Triangle")) {
        std::lock_guard<std::mutex> guard(g_lock);
        return g_devices[key(device)].fake && triangle_mode() ? (PFN_vkVoidFunction)Gtx16Triangle
                                                              : nullptr;
    }
    HOOK("vkCreateGraphicsPipelines", CreateGraphicsPipelines);
#ifdef VK_EXT_descriptor_heap
    if (!std::strcmp(wanted, "vkWriteResourceDescriptorsEXT"))  // only if the card has it
        return next(device, wanted) ? (PFN_vkVoidFunction)WriteResourceDescriptorsEXT : nullptr;
#endif
    HOOK("vkAllocateMemory", AllocateMemory);
    if (!std::strcmp(wanted, "vkWaitForFences")) return (PFN_vkVoidFunction)WaitForFences;
    if (!std::strcmp(wanted, "vkWaitSemaphores") || !std::strcmp(wanted, "vkWaitSemaphoresKHR"))
        return next(device, wanted) ? (PFN_vkVoidFunction)WaitSemaphores : nullptr;
    if (!std::strcmp(wanted, "vkQueuePresentKHR"))
        return next(device, wanted) ? (PFN_vkVoidFunction)QueuePresentKHR : nullptr;
    if (!std::strcmp(wanted, "vkCreateRayTracingPipelinesKHR"))
        return next(device, wanted) ? (PFN_vkVoidFunction)CreateRayTracingPipelinesKHR : nullptr;
    return next(device, wanted);
}

// The settings changes go on top of everything else.
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char *wanted) {
    PFN_vkGetDeviceProcAddr next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_devices[key(device)].gdpa;
    }
    return stages_hook(device, wanted, vram_hook(device, wanted, device_function(device, wanted), next));
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance,
                                                             const char *wanted) {
    HOOK("vkGetInstanceProcAddr", GetInstanceProcAddr);
    HOOK("vkCreateInstance", CreateInstance);
    HOOK("vkEnumerateInstanceLayerProperties", EnumerateInstanceLayerProperties);
    HOOK("vkEnumerateInstanceExtensionProperties", EnumerateInstanceExtensionProperties);
    if (!instance) return nullptr;
    HOOK("vkDestroyInstance", DestroyInstance);
    HOOK("vkCreateDevice", CreateDevice);
    HOOK("vkEnumerateDeviceExtensionProperties", EnumerateDeviceExtensionProperties);
    HOOK("vkGetDeviceProcAddr", GetDeviceProcAddr);
    HOOK("vkDestroyDevice", DestroyDevice);
    HOOK("vkCreateShaderModule", CreateShaderModule);
    HOOK("vkDestroyShaderModule", DestroyShaderModule);
    HOOK("vkGtx16Stage", Gtx16Stage);
    if (!std::strcmp(wanted, "vkGetPhysicalDeviceFeatures2") ||
        !std::strcmp(wanted, "vkGetPhysicalDeviceFeatures2KHR"))
        return instance_of_handle(instance).features2 ? (PFN_vkVoidFunction)GetPhysicalDeviceFeatures2
                                                      : nullptr;
    PFN_vkGetInstanceProcAddr next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_instances[key(instance)].gipa;
    }
    return next ? next(instance, wanted) : nullptr;
}

}  // namespace

// Exported through gtx16_layer.def on Windows. The Vulkan headers already declare it.
extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v) {
    if (!v || v->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = GetInstanceProcAddr;
    v->pfnGetDeviceProcAddr = GetDeviceProcAddr;
    v->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
