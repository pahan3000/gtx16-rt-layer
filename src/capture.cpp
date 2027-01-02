#include "capture.h"
#include "stable.h"
#include "build_shader.h"
#include "sort_shader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Watched functions.
#define CALLS(X)                                                                              \
    X(BeginCommandBuffer) X(CmdBuildAccelerationStructuresKHR)                                \
    X(GetAccelerationStructureDeviceAddressKHR) X(DestroyAccelerationStructureKHR)            \
    X(CmdCopyAccelerationStructureKHR)

namespace {

const uint32_t kMaxTriangles = 3 << 19;  // 1.5 million  // as in build.comp and sort.comp
// Header, at most one node per triangle (2 vec4 each), 4 vec4 per triangle (see trace.comp).
// After the room for the triangles: two 3x4 matrices for each placed object.
const uint32_t kMaxMatrices = 65536;
const VkDeviceSize kMatricesAt = 1 + VkDeviceSize(kMaxTriangles) * 8;  // in vec4
const VkDeviceSize kSceneBytes = (kMatricesAt + VkDeviceSize(kMaxMatrices) * 6) * 16;
// Several scenes: up to this many buffers. Only the first has the table trace.comp reads
// after its matrices (the scene built last, then one entry for each buffer).
const uint32_t kScenes = 4;
const VkDeviceSize kTableAt = kSceneBytes, kTableBytes = (3 + kScenes) * 16;  // the last two: heap, counters
const VkDeviceSize kHeapAt = kTableAt + (1 + kScenes) * 16;
const VkDeviceSize kCountAt = kHeapAt + 16;  // where the ray counters are
struct Scene {
    VkAccelerationStructureKHR of = VK_NULL_HANDLE;  // whose scene this is
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t address = 0, used = 0;
    uint32_t placed = 0;  // objects placed by its last build
};

struct Geometry {
    VkAccelerationStructureGeometryTrianglesDataKHR data;
    VkAccelerationStructureBuildRangeInfoKHR range;
    bool opaque;
};
// One object or scene the program builds.
struct Build {
    VkAccelerationStructureKHR to = VK_NULL_HANDLE;
    std::vector<Geometry> geometry;  // object
    VkDeviceAddress instances = 0;   // scene: where the list of placed objects is
    uint32_t count = 0;
    bool pointers = false;  // the list holds addresses of instances
};

// What the program has set for compute, so we can put it back after our own work.
struct Pushed {
    VkPipelineLayout layout;
    VkShaderStageFlags stages;
    uint32_t offset;
    std::vector<char> bytes;
};
struct Bound {
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::vector<Pushed> pushed;
#ifdef VK_EXT_descriptor_heap
    // With a descriptor heap: the heaps and the push data.
    VkBindHeapInfoEXT heaps[2] = {};  // resources, samplers; sType 0: not bound
    std::vector<char> data;
#endif
};
struct BuildPush {  // as in build.comp
    uint64_t scene, work, vertices, indices, instances;
    uint32_t count, stride, index_bytes, first, step, to, objects;
};
struct Kept {  // where an object's triangles are in the work buffer
    uint32_t first, count;
};
// The GPU build: at most this many placed objects, objects, and triangles kept of all objects.
const uint32_t kMaxPlaced = kMaxMatrices, kMaxObjects = 16384, kMaxKept = kMaxTriangles;
// The work buffer: sizes of later steps, objects, placed objects, kept triangles.
const VkDeviceSize kObjectsAt = 128, kPlacedAt = kObjectsAt + kMaxObjects * 16,
                   kStoreAt = kPlacedAt + kMaxPlaced * 16, kSortAt = kStoreAt + kMaxKept * 48,
                   // Joining the groups: its state and work sizes, sums, and each group's choice.
                   kTreeAt = kSortAt + VkDeviceSize(kMaxTriangles) * 8,
                   kNearAt = kTreeAt + 64 + (192 + 12288) * 4,
                   kWorkBytes = kNearAt + VkDeviceSize(kMaxTriangles) * 4;
const uint32_t kRounds = 46;  // of joining, as in build.comp

// GTX16_TIMES=1: what one command buffer's builds spend their time on.
enum Part { kDriver, kKeep, kPlace, kSort, kBoxes, kParts };
const uint32_t kStamps = 256;  // two for every timed piece
struct Times {
    VkQueryPool pool = VK_NULL_HANDLE;
    std::vector<Part> pieces;
    uint32_t triangles = 0;  // kept by these builds
};

}  // namespace

struct Capture {
    VkDevice device;
    LogFn log;
    VkPhysicalDeviceMemoryProperties types;
#define FIELD(n) PFN_vk##n n = nullptr;
    CALLS(FIELD)
    FIELD(AllocateMemory) FIELD(FreeMemory) FIELD(CreateBuffer)
    FIELD(DestroyBuffer) FIELD(BindBufferMemory) FIELD(GetBufferDeviceAddress)
    FIELD(GetBufferMemoryRequirements) FIELD(CmdPipelineBarrier)
    FIELD(CreateShaderModule) FIELD(DestroyShaderModule)
    FIELD(CreatePipelineLayout) FIELD(DestroyPipelineLayout) FIELD(CreateComputePipelines)
    FIELD(DestroyPipeline) FIELD(CmdDispatch) FIELD(CmdDispatchIndirect) FIELD(CmdUpdateBuffer)
    FIELD(CmdBindPipeline) FIELD(CmdPushConstants)
#ifdef VK_EXT_descriptor_heap
    PFN_vkCmdBindResourceHeapEXT CmdBindResourceHeapEXT = nullptr;
    PFN_vkCmdBindSamplerHeapEXT CmdBindSamplerHeapEXT = nullptr;
    PFN_vkCmdPushDataEXT CmdPushDataEXT = nullptr;
#endif
    FIELD(CmdPushConstants2KHR)
    FIELD(CreateQueryPool) FIELD(DestroyQueryPool) FIELD(CmdResetQueryPool)
    FIELD(CmdWriteTimestamp) FIELD(GetQueryPoolResults)
#undef FIELD
    std::unordered_set<VkAccelerationStructureKHR> unbuilt;  // the driver never built these
    bool skip_said = false;
    std::unordered_map<VkCommandBuffer, Times> times;
    float tick = 0;  // nanoseconds per timestamp
    unsigned times_logged = 0;
    std::chrono::steady_clock::time_point scene_timed{};
    VkPipeline builder = VK_NULL_HANDLE;  // builds the BVH on the GPU
    VkPipeline sorter = VK_NULL_HANDLE;
    VkPipelineLayout builder_layout = VK_NULL_HANDLE;
    std::unordered_map<VkCommandBuffer, Bound> bound;
    std::unordered_map<VkAccelerationStructureKHR, Kept> kept;  // each object's triangles
    // Objects left out, by reason, since the start. Reported at most once a second.
    uint64_t no_slot = 0, no_triangles = 0, removed = 0;
    std::chrono::steady_clock::time_point dropped_said{};
    VkBuffer work_buffer = VK_NULL_HANDLE;
    VkDeviceMemory work_memory = VK_NULL_HANDLE;
    uint64_t work = 0;
    unsigned gpu_builds = 0;
    std::mutex lock;
    std::unordered_map<uint64_t, VkAccelerationStructureKHR> objects;  // by device address
    Scene scenes[kScenes];  // the first is made with the device, the rest when needed
    uint64_t scene_builds = 0;
    // Ray counters the shaders add to, read by us.
    VkBuffer count_buffer = VK_NULL_HANDLE;
    VkDeviceMemory count_memory = VK_NULL_HANDLE;
    uint64_t count_address = 0;
    const volatile uint32_t *counts = nullptr;
    uint32_t counted[7] = {};  // as last reported
};

namespace {

std::mutex g_lock;
std::unordered_map<void *, Capture *> g_captures;

// A device and its queues and command buffers share the same first pointer.
template <typename T> void *key(T handle) { return *reinterpret_cast<void **>(handle); }
template <typename T> Capture &of(T handle) {
    std::lock_guard<std::mutex> guard(g_lock);
    return *g_captures[key(handle)];
}

// GTX16_SKIP_DRIVER=1: leave out the driver's own builds, which our
// rays do not use. NOT safe for programs that also use ray tracing pipelines.
bool skip_mode() {
    const char *on = std::getenv("GTX16_SKIP_DRIVER");
    return on && *on == '1';
}

void full_barrier(Capture &c, VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags wrote,
                  VkPipelineStageFlags to, VkAccessFlags reads) {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = wrote;
    barrier.dstAccessMask = reads;
    c.CmdPipelineBarrier(cmd, from, to, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// Finds room for an object's triangles among those already kept. False if there is none.
bool room(const Capture &c, uint32_t count, uint32_t &first) {
    std::vector<std::pair<uint32_t, uint32_t>> used;
    for (const auto &entry : c.kept) used.push_back({entry.second.first, entry.second.count});
    std::sort(used.begin(), used.end());
    first = 0;
    for (const auto &u : used) {
        if (u.first >= first && u.first - first >= count) break;
        first = std::max(first, u.first + u.second);
    }
    return count <= kMaxKept - first;
}

// Starts timing a piece of work. Null if we do not time, or there is no room.
Times *time_start(Capture &c, VkCommandBuffer cmd, Part part) {
    const char *on = std::getenv("GTX16_TIMES");
    if (!c.builder || !on || *on != '1') return nullptr;
    Times &t = c.times[cmd];
    if (!t.pool) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = kStamps;
        if (c.CreateQueryPool(c.device, &info, nullptr, &t.pool) != VK_SUCCESS) return nullptr;
    }
    if (t.pieces.empty()) c.CmdResetQueryPool(cmd, t.pool, 0, kStamps);
    if (t.pieces.size() >= kStamps / 2) return nullptr;
    c.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t.pool,
                        (uint32_t)t.pieces.size() * 2);
    t.pieces.push_back(part);
    return &t;
}

void time_end(Capture &c, VkCommandBuffer cmd, Times *t) {
    if (t)
        c.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t->pool,
                            (uint32_t)t->pieces.size() * 2 - 1);
}

// Writes the times of one command buffer's last run to the log: the first 20, and after
// that one with a whole scene build every 2 seconds.
void log_times(Capture &c, const Times &t) {
    const uint32_t count = (uint32_t)t.pieces.size() * 2;
    std::vector<uint64_t> at(count);
    unsigned scenes = 0;
    for (Part part : t.pieces) scenes += part == kBoxes;
    const auto now = std::chrono::steady_clock::now();
    const bool due = scenes && now - c.scene_timed >= std::chrono::seconds(2);
    if (!count || (c.times_logged >= 20 && !due) ||
        c.GetQueryPoolResults(c.device, t.pool, 0, count, count * 8, at.data(), 8,
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return;
    double ms[kParts] = {};
    for (uint32_t i = 0; i < count; i += 2)
        ms[t.pieces[i / 2]] += double(at[i + 1] - at[i]) * c.tick / 1e6;
    c.times_logged++;
    if (due) c.scene_timed = now;
    c.log("build times for %u triangles: driver %.2f ms, copy %.2f ms, place %.2f ms, "
          "sort %.2f ms, boxes %.2f ms (%u scene builds)",
          t.triangles, ms[kDriver], ms[kKeep], ms[kPlace], ms[kSort], ms[kBoxes], scenes);
}

void report_times(Capture &c) {
    for (const auto &entry : c.times) {
        log_times(c, entry.second);
        c.DestroyQueryPool(c.device, entry.second.pool, nullptr);
    }
    c.times.clear();
}

// One step of the GPU work, and the wait for what it wrote.
void step(Capture &c, VkCommandBuffer cmd, BuildPush &push, uint32_t number, uint32_t items,
          VkDeviceSize indirect = 0) {
    push.step = number;
    c.CmdPushConstants(cmd, c.builder_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    if (number < 3 || number == 10 || number == 15 || number == 17)
        c.CmdDispatch(cmd, (items + 63) / 64, 1, 1);
    else  // an earlier step wrote how much work this is
        c.CmdDispatchIndirect(cmd, c.work_buffer, indirect);
    full_barrier(c, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
}

// Joins neighbouring triangles, then neighbouring groups, into the tree (see build.comp).
// Every round is recorded; once one group is left, the rounds have no work.
void join_tree(Capture &c, VkCommandBuffer cmd, BuildPush &push) {
    step(c, cmd, push, 9, 0, 0);   // the leaves, and the list of them
    step(c, cmd, push, 10, 1);     // the count and the work sizes
    const VkDeviceSize groups = kTreeAt + 16, blocks = kTreeAt + 32, sums = kTreeAt + 48;
    for (push.objects = 0; push.objects < kRounds; push.objects++) {  // in these steps: the round
        step(c, cmd, push, 11, 0, groups);  // which neighbour suits each group best
        step(c, cmd, push, 12, 0, groups);  // join those that chose each other
        step(c, cmd, push, 13, 0, blocks);  // close up the list
        step(c, cmd, push, 14, 0, sums);
        step(c, cmd, push, 15, 1);
        step(c, cmd, push, 16, 0, blocks);
        step(c, cmd, push, 17, 1);
    }
}

// One pass of sort.comp. Its work size is in the third record of the work buffer.
void sort_pass(Capture &c, VkCommandBuffer cmd, BuildPush &push, uint32_t mode, uint32_t height) {
    push.step = mode;
    push.count = height;
    c.CmdPushConstants(cmd, c.builder_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    c.CmdDispatchIndirect(cmd, c.work_buffer, 32);
    full_barrier(c, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

// Sorts up to kMaxTriangles (key, triangle) pairs: blocks of 1024 first, then merges them.
void sort_triangles(Capture &c, VkCommandBuffer cmd, BuildPush push) {
    c.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.sorter);
    sort_pass(c, cmd, push, 0, 0);
    for (uint32_t height = 2048; height / 2 < kMaxTriangles; height *= 2) {
        sort_pass(c, cmd, push, 1, height);
        for (uint32_t h = height / 2; h > 1024;) {
            const bool two = h / 2 > 1024;  // do two sizes in one pass
            sort_pass(c, cmd, push, two ? 4 : 2, h);
            h /= two ? 4 : 2;
        }
        sort_pass(c, cmd, push, 3, 0);
    }
    c.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.builder);
}

// Puts the program's own pipeline and constants back.
void restore(Capture &c, VkCommandBuffer cmd) {
    full_barrier(c, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT);
    const Bound &was = c.bound[cmd];
    if (was.pipeline) c.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, was.pipeline);
    for (const Pushed &p : was.pushed)
        c.CmdPushConstants(cmd, p.layout, p.stages, p.offset, (uint32_t)p.bytes.size(), p.bytes.data());
#ifdef VK_EXT_descriptor_heap
    // Our own push constants made the program's heaps and push data invalid: give them back.
    if (was.heaps[0].sType) c.CmdBindResourceHeapEXT(cmd, &was.heaps[0]);
    if (was.heaps[1].sType) c.CmdBindSamplerHeapEXT(cmd, &was.heaps[1]);
    if (!was.data.empty()) {
        VkPushDataInfoEXT info{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
        info.data.address = was.data.data();
        info.data.size = was.data.size();
        c.CmdPushDataEXT(cmd, &info);
    }
#endif
}

// Says how full the room for objects is. One line for every object left out was too slow.
void report_dropped(Capture &c) {
    const auto now = std::chrono::steady_clock::now();
    if (now - c.dropped_said < std::chrono::seconds(1)) return;
    c.dropped_said = now;
    uint64_t triangles = 0;
    std::unordered_set<uint32_t> counted;  // a copy shares its triangles: count them once
    for (const auto &entry : c.kept)
        if (counted.insert(entry.second.first).second) triangles += entry.second.count;
    c.log("GPU scene full: left out so far: %llu (object limit), %llu (triangle limit); "
          "kept %u of %u objects, %llu of %u triangles; objects removed so far: %llu",
          (unsigned long long)c.no_slot, (unsigned long long)c.no_triangles,
          (unsigned)c.kept.size(), kMaxObjects, (unsigned long long)triangles, kMaxKept,
          (unsigned long long)c.removed);
}

// Records the GPU work that keeps the triangles of one object.
void gpu_object(Capture &c, VkCommandBuffer cmd, const Build &build) {
    c.kept.erase(build.to);
    uint32_t total = 0, first = 0;
    for (const Geometry &g : build.geometry) {
        const auto &d = g.data;
        const char *why = nullptr;
        if (d.vertexFormat != VK_FORMAT_R32G32B32_SFLOAT &&
            d.vertexFormat != VK_FORMAT_R32G32B32A32_SFLOAT)
            why = "this vertex format is not supported yet";
        if (d.indexType != VK_INDEX_TYPE_NONE_KHR && d.indexType != VK_INDEX_TYPE_UINT16 &&
            d.indexType != VK_INDEX_TYPE_UINT32)
            why = "this index type is not supported yet";
        if (!why && g.range.primitiveCount > kMaxKept - total) {
            c.no_triangles++;
            report_dropped(c);
            return;
        }
        if (why) {
            c.log("GPU scene: object not kept: %s", why);
            return;
        }
        total += g.range.primitiveCount;
    }
    if (!total) return;
    const bool slots_full = c.kept.size() >= kMaxObjects;
    if (slots_full || !room(c, total, first)) {
        (slots_full ? c.no_slot : c.no_triangles)++;
        report_dropped(c);
        return;
    }
    c.kept[build.to] = {first, total};

    full_barrier(c, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    Times *timed = time_start(c, cmd, kKeep);
    if (timed) timed->triangles += total;
    c.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.builder);
    BuildPush push{};
    push.work = c.work;
    push.to = first;
    for (uint32_t number = 0; number < build.geometry.size(); number++) {
        const Geometry &g = build.geometry[number];
        const auto &d = g.data;
        if (!g.range.primitiveCount) continue;
        push.objects = number * 2 + g.opaque;  // in this step: which geometry, opaque
        push.vertices = d.vertexData.deviceAddress;
        push.count = g.range.primitiveCount;
        push.stride = (uint32_t)d.vertexStride;
        push.first = g.range.firstVertex;
        push.instances = d.transformData.deviceAddress  // in this step: the geometry's matrix
                             ? d.transformData.deviceAddress + g.range.transformOffset
                             : 0;
        push.index_bytes = 0;
        if (d.indexType == VK_INDEX_TYPE_NONE_KHR) {
            push.vertices += g.range.primitiveOffset;
        } else {
            push.index_bytes = d.indexType == VK_INDEX_TYPE_UINT32 ? 4 : 2;
            push.indices = d.indexData.deviceAddress + g.range.primitiveOffset;
        }
        step(c, cmd, push, 0, push.count);
        push.to += push.count;
    }
    time_end(c, cmd, timed);
    restore(c, cmd);
}

// A buffer for one scene, in normal graphics card memory. Not the small part the CPU can also
// see: a game may have no room left there. Any other memory only if this fails.
bool make_scene(Capture &c, Scene &scene, VkDeviceSize bytes) {
    const VkPhysicalDeviceMemoryProperties &memory = c.types;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    // Only the first scene: its address is the one in the shaders.
    const bool keep = &scene == &c.scenes[0];
    Stable stable("scene");
    if (!c.GetBufferDeviceAddress ||
        (keep ? stable.create(c.CreateBuffer, c.device, info, &scene.buffer)
              : c.CreateBuffer(c.device, &info, nullptr, &scene.buffer)) != VK_SUCCESS)
        return false;
    VkMemoryRequirements need;
    c.GetBufferMemoryRequirements(c.device, scene.buffer, &need);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocate.allocationSize = need.size;
    auto find = [&](VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags unwanted) {
        uint32_t type = 0;
        while (type < memory.memoryTypeCount &&
               !((need.memoryTypeBits >> type & 1) &&
                 (memory.memoryTypes[type].propertyFlags & wanted) == wanted &&
                 !(memory.memoryTypes[type].propertyFlags & unwanted)))
            type++;
        return type;
    };
    auto take = [&](uint32_t type) {
        allocate.memoryTypeIndex = type;
        return type < memory.memoryTypeCount &&
               (keep ? stable.allocate(c.AllocateMemory, c.device, allocate, flags, &scene.memory)
                     : c.AllocateMemory(c.device, &allocate, nullptr, &scene.memory)) == VK_SUCCESS;
    };
    const bool local = take(find(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ||
                       take(find(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0));  // e.g. shared memory
    const bool allocated = local || take(find(0, 0));
    c.log(local ? "scene is in graphics card memory"
                : "scene did NOT fit in graphics card memory: this will be slow");
    if (!allocated || c.BindBufferMemory(c.device, scene.buffer, scene.memory, 0) != VK_SUCCESS) {
        c.DestroyBuffer(c.device, scene.buffer, nullptr);
        if (allocated) c.FreeMemory(c.device, scene.memory, nullptr);
        scene.buffer = VK_NULL_HANDLE;
        scene.memory = VK_NULL_HANDLE;
        return false;
    }
    const uint32_t type = allocate.memoryTypeIndex;
    c.log("GPU scene buffer: %.1f MiB, memory type %u, heap %u, flags 0x%x",
          double(need.size) / (1024.0 * 1024.0), type, memory.memoryTypes[type].heapIndex,
          memory.memoryTypes[type].propertyFlags);
    VkBufferDeviceAddressInfo where{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    where.buffer = scene.buffer;
    scene.address = c.GetBufferDeviceAddress(c.device, &where);
    return true;
}

// A small buffer in memory that both sides see. Without it nothing is counted.
void make_counters(Capture &c, PFN_vkGetDeviceProcAddr gdpa) {
    const auto map = (PFN_vkMapMemory)gdpa(c.device, "vkMapMemory");
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = 64;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!map || c.CreateBuffer(c.device, &info, nullptr, &c.count_buffer) != VK_SUCCESS) return;
    VkMemoryRequirements need;
    c.GetBufferMemoryRequirements(c.device, c.count_buffer, &need);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocate.allocationSize = need.size;
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t &type = allocate.memoryTypeIndex;
    while (type < c.types.memoryTypeCount &&
           !((need.memoryTypeBits >> type & 1) &&
             (c.types.memoryTypes[type].propertyFlags & wanted) == wanted))
        type++;
    void *seen = nullptr;
    if (type >= c.types.memoryTypeCount ||
        c.AllocateMemory(c.device, &allocate, nullptr, &c.count_memory) != VK_SUCCESS ||
        c.BindBufferMemory(c.device, c.count_buffer, c.count_memory, 0) != VK_SUCCESS ||
        map(c.device, c.count_memory, 0, VK_WHOLE_SIZE, 0, &seen) != VK_SUCCESS)
        return;
    std::memset(seen, 0, 64);
    c.counts = static_cast<uint32_t *>(seen);
    VkBufferDeviceAddressInfo where{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    where.buffer = c.count_buffer;
    c.count_address = c.GetBufferDeviceAddress(c.device, &where);
}

// The buffer for the scene the program builds into `to`: the one it had, a free one, or the
// one not built for the longest time. The first buffer if no more can be made.
uint32_t scene_for(Capture &c, VkAccelerationStructureKHR to) {
    uint32_t pick = kScenes;
    for (uint32_t i = 0; i < kScenes; i++)
        if (c.scenes[i].of == to) return i;
    for (uint32_t i = 0; i < kScenes && pick == kScenes; i++)
        if (!c.scenes[i].of) pick = i;
    if (pick == kScenes) {
        pick = 0;
        for (uint32_t i = 1; i < kScenes; i++)
            if (c.scenes[i].used < c.scenes[pick].used) pick = i;
    }
    if (!c.scenes[pick].address && !make_scene(c, c.scenes[pick], kSceneBytes)) pick = 0;
    c.scenes[pick].of = to;
    return pick;
}

// Records the GPU work that places the objects and builds the tree over all their triangles.
void gpu_scene(Capture &c, VkCommandBuffer cmd, const Build &build) {
    if (build.count > kMaxPlaced) {
        c.log("GPU scene not built: too many placed objects (%u)", build.count);
        return;
    }
    struct Object {
        uint64_t address;
        Kept kept;
    };
    std::vector<Object> objects;
    for (const auto &entry : c.objects) {
        auto found = c.kept.find(entry.second);
        if (found != c.kept.end() && objects.size() < kMaxObjects)
            objects.push_back({entry.first, found->second});
    }
    std::sort(objects.begin(), objects.end(),
              [](const Object &x, const Object &y) { return x.address < y.address; });

    full_barrier(c, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    for (size_t i = 0; i < objects.size(); i += 4096)  // 65536 bytes a time, Vulkan's limit
        c.CmdUpdateBuffer(cmd, c.work_buffer, kObjectsAt + i * sizeof(Object),
                          std::min<size_t>(objects.size() - i, 4096) * sizeof(Object), &objects[i]);
    full_barrier(c, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    c.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.builder);
    BuildPush push{};
    const uint32_t slot = scene_for(c, build.to);
    Scene &scene = c.scenes[slot];
    scene.used = ++c.scene_builds;
    scene.placed = build.count;
    push.scene = scene.address;
    push.work = c.work;
    push.instances = build.instances;
    push.stride = build.pointers;  // in these steps: the list holds addresses
    push.count = build.count;
    push.objects = (uint32_t)objects.size();
    Times *timed = time_start(c, cmd, kPlace);
    step(c, cmd, push, 1, build.count);  // which object is each
    step(c, cmd, push, 2, 1);            // where its triangles go
    step(c, cmd, push, 6, 0, 0);         // the box around all triangles
    step(c, cmd, push, 7, 0, 0);         // a sort key for every triangle
    time_end(c, cmd, timed);
    const char *unsorted = std::getenv("GTX16_NO_SORT");  // to measure what sorting gives
    const bool sorted = !unsorted || *unsorted != '1';
    if (sorted) {
        timed = time_start(c, cmd, kSort);
        sort_triangles(c, cmd, push);
        time_end(c, cmd, timed);
    }
    timed = time_start(c, cmd, kPlace);
    step(c, cmd, push, 3, 0, 0);         // place the triangles, in sorted order
    time_end(c, cmd, timed);
    timed = time_start(c, cmd, kBoxes);
    // GTX16_OLD_TREE=1: the quicker to build, slower to search tree, to compare.
    const char *old_tree = std::getenv("GTX16_OLD_TREE");
    if (!old_tree || *old_tree != '1') {
        join_tree(c, cmd, push);
    } else {
        push.objects = sorted;               // in these steps: whether the keys are in order
        step(c, cmd, push, 4, 0, 16);        // the nodes, and the boxes of the leaves
        // Boxes around every 8, 64, ... leaves (8^6 covers the most there can be), then each
        // node's box from those.
        for (push.objects = 1; push.objects <= 6; push.objects++) step(c, cmd, push, 5, 0, 16);
        step(c, cmd, push, 8, 0, 16);
    }
    time_end(c, cmd, timed);
    // Tell the shaders where the scene of this acceleration structure is.
    VkAccelerationStructureDeviceAddressInfoKHR where{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    where.accelerationStructure = build.to;
    const uint64_t latest[2] = {scene.address, 0},
                   entry[2] = {c.GetAccelerationStructureDeviceAddressKHR(c.device, &where),
                               scene.address};
    full_barrier(c, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    // Rays whose scene we cannot tell use the last big one. An empty or small scene must not take
    // its place: Quake II RTX builds one for its effects (shots, sparks) with 1 or 2 objects, and
    // rays searching that one go through the walls and show the sky.
    uint32_t biggest = build.count;  // among the scenes built lately
    for (const Scene &other : c.scenes)
        if (other.of && other.used + 2 * kScenes >= c.scene_builds)
            biggest = std::max(biggest, other.placed);
    if (build.count && build.count >= biggest / 4) c.CmdUpdateBuffer(cmd, c.scenes[0].buffer, kTableAt, 16, latest);
    c.CmdUpdateBuffer(cmd, c.scenes[0].buffer, kTableAt + (1 + slot) * 16, 16, entry);
    full_barrier(c, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT);
    restore(c, cmd);
    if (++c.gpu_builds <= 10)
        c.log("scene built on the GPU: %u placed objects, %u kept objects", build.count,
              (unsigned)objects.size());
}

void pushed(Capture &c, VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages,
            uint32_t offset, uint32_t size, const void *values) {
    std::lock_guard<std::mutex> guard(c.lock);
    auto &list = c.bound[cmd].pushed;
    for (auto i = list.begin(); i != list.end(); ++i)
        if (i->offset == offset && i->stages == stages && i->bytes.size() == size) {
            list.erase(i);
            break;
        }
    list.push_back({layout, stages, offset, {(const char *)values, (const char *)values + size}});
}

#define HOOK(ret, name) VKAPI_ATTR ret VKAPI_CALL name

HOOK(VkResult, BeginCommandBuffer)(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
    Capture &c = of(cmd);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        c.bound.erase(cmd);
        auto timed = c.times.find(cmd);
        if (timed != c.times.end()) {
            log_times(c, timed->second);
            timed->second.pieces.clear();
            timed->second.triangles = 0;
        }
    }
    return c.BeginCommandBuffer(cmd, info);
}
HOOK(void, CmdBindPipeline)(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    Capture &c = of(cmd);
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        std::lock_guard<std::mutex> guard(c.lock);
        c.bound[cmd].pipeline = pipeline;
    }
    c.CmdBindPipeline(cmd, point, pipeline);
}
HOOK(void, CmdPushConstants)(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages,
                             uint32_t offset, uint32_t size, const void *values) {
    Capture &c = of(cmd);
    pushed(c, cmd, layout, stages, offset, size, values);
    c.CmdPushConstants(cmd, layout, stages, offset, size, values);
}
HOOK(void, CmdPushConstants2KHR)(VkCommandBuffer cmd, const VkPushConstantsInfoKHR *info) {
    Capture &c = of(cmd);
    pushed(c, cmd, info->layout, info->stageFlags, info->offset, info->size, info->pValues);
    c.CmdPushConstants2KHR(cmd, info);
}
#ifdef VK_EXT_descriptor_heap
// A shader that gets its scene from a descriptor table reads it out of the descriptor heap, so
// it needs to know where the heap is. vkd3d-proton binds it in every command buffer that uses it.
HOOK(void, CmdBindResourceHeapEXT)(VkCommandBuffer cmd, const VkBindHeapInfoEXT *info) {
    Capture &c = of(cmd);
    c.CmdBindResourceHeapEXT(cmd, info);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        VkBindHeapInfoEXT &kept = c.bound[cmd].heaps[0];
        kept = *info;
        kept.pNext = nullptr;
    }
    // The second number: 1 turns on the HIT test in the shaders (src/trace.comp).
    const char *hit = std::getenv("GTX16_HIT");
    const uint64_t heap[2] = {info->heapRange.address, hit && *hit == '1' ? 1u : 0u};
    full_barrier(c, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    c.CmdUpdateBuffer(cmd, c.scenes[0].buffer, kHeapAt, 16, heap);
    full_barrier(c, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT);
}

HOOK(void, CmdBindSamplerHeapEXT)(VkCommandBuffer cmd, const VkBindHeapInfoEXT *info) {
    Capture &c = of(cmd);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        VkBindHeapInfoEXT &kept = c.bound[cmd].heaps[1];
        kept = *info;
        kept.pNext = nullptr;
    }
    c.CmdBindSamplerHeapEXT(cmd, info);
}
HOOK(void, CmdPushDataEXT)(VkCommandBuffer cmd, const VkPushDataInfoEXT *info) {
    Capture &c = of(cmd);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        std::vector<char> &data = c.bound[cmd].data;
        if (data.size() < info->offset + info->data.size) data.resize(info->offset + info->data.size);
        std::memcpy(data.data() + info->offset, info->data.address, info->data.size);
    }
    c.CmdPushDataEXT(cmd, info);
}
#endif
HOOK(VkDeviceAddress, GetAccelerationStructureDeviceAddressKHR)(
    VkDevice device, const VkAccelerationStructureDeviceAddressInfoKHR *info) {
    Capture &c = of(device);
    const VkDeviceAddress address = c.GetAccelerationStructureDeviceAddressKHR(device, info);
    std::lock_guard<std::mutex> guard(c.lock);
    c.objects[address] = info->accelerationStructure;
    return address;
}
HOOK(void, DestroyAccelerationStructureKHR)(VkDevice device, VkAccelerationStructureKHR object,
                                            const VkAllocationCallbacks *alloc) {
    Capture &c = of(device);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        c.removed += c.kept.erase(object);
        c.unbuilt.erase(object);
        for (Scene &scene : c.scenes)
            if (scene.of == object) scene.of = VK_NULL_HANDLE;
        for (auto i = c.objects.begin(); i != c.objects.end();)
            i = i->second == object ? c.objects.erase(i) : std::next(i);
    }
    c.DestroyAccelerationStructureKHR(device, object, alloc);
}
HOOK(void, CmdCopyAccelerationStructureKHR)(VkCommandBuffer cmd,
                                            const VkCopyAccelerationStructureInfoKHR *info) {
    Capture &c = of(cmd);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        auto kept = c.kept.find(info->src);  // the copy shares the kept triangles
        if (kept != c.kept.end()) {
            const Kept shared = kept->second;
            c.kept[info->dst] = shared;
        }
        if (c.unbuilt.count(info->src)) {  // the driver has nothing to copy
            c.unbuilt.insert(info->dst);
            return;
        }
        c.unbuilt.erase(info->dst);
    }
    c.CmdCopyAccelerationStructureKHR(cmd, info);
}
HOOK(void, CmdBuildAccelerationStructuresKHR)(
    VkCommandBuffer cmd, uint32_t count, const VkAccelerationStructureBuildGeometryInfoKHR *infos,
    const VkAccelerationStructureBuildRangeInfoKHR *const *ranges) {
    Capture &c = of(cmd);
    // What the driver still has to build.
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> left;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR *> left_ranges;
    for (uint32_t i = 0; i < count; i++) {
        const bool top = infos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        Build build;
        build.to = infos[i].dstAccelerationStructure;
        for (uint32_t j = 0; j < infos[i].geometryCount; j++) {
            const auto &g = infos[i].pGeometries ? infos[i].pGeometries[j] : *infos[i].ppGeometries[j];
            if (!top && g.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                build.geometry.push_back({g.geometry.triangles, ranges[i][j],
                                          (g.flags & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0});
            } else if (top && g.geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
                build.instances =
                    g.geometry.instances.data.deviceAddress + ranges[i][j].primitiveOffset;
                build.count = ranges[i][j].primitiveCount;
                build.pointers = g.geometry.instances.arrayOfPointers;
            }
        }
        std::lock_guard<std::mutex> guard(c.lock);
        if (c.builder) {
            if (top)
                gpu_scene(c, cmd, build);
            else
                gpu_object(c, cmd, build);
        }
        // A program that wants to compact an object asks the driver how big it is, so
        // the driver has to build that one.
        if (c.builder && skip_mode() &&
            !(infos[i].flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)) {
            c.unbuilt.insert(build.to);
            if (!c.skip_said) c.log("the driver's own builds are skipped");
            c.skip_said = true;
        } else {
            c.unbuilt.erase(build.to);
            left.push_back(infos[i]);
            left_ranges.push_back(ranges[i]);
        }
    }
    if (left.empty()) return;
    Times *timed;
    {
        std::lock_guard<std::mutex> guard(c.lock);
        timed = time_start(c, cmd, kDriver);
    }
    c.CmdBuildAccelerationStructuresKHR(cmd, (uint32_t)left.size(), left.data(),
                                        left_ranges.data());
    std::lock_guard<std::mutex> guard(c.lock);
    time_end(c, cmd, timed);
}
}  // namespace

// The scene is in memory the CPU cannot see, so the GPU clears its header: no triangles yet,
// every ray misses. Sent once, before the program has the device.
static bool clear_scene(Capture &c, PFN_vkGetDeviceProcAddr gdpa, uint32_t family,
                        PFN_vkSetDeviceLoaderData set_loader_data) {
#define GET(n) const auto n = (PFN_vk##n)gdpa(c.device, "vk" #n)
    GET(GetDeviceQueue);
    GET(CreateCommandPool);
    GET(DestroyCommandPool);
    GET(AllocateCommandBuffers);
    GET(BeginCommandBuffer);
    GET(EndCommandBuffer);
    GET(CmdFillBuffer);
    GET(QueueSubmit);
    GET(QueueWaitIdle);
#undef GET
    VkQueue queue = VK_NULL_HANDLE;
    GetDeviceQueue(c.device, family, 0, &queue);
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = family;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (!queue || set_loader_data(c.device, queue) != VK_SUCCESS ||
        CreateCommandPool(c.device, &pool_info, nullptr, &pool) != VK_SUCCESS)
        return false;
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok = AllocateCommandBuffers(c.device, &allocate, &cmd) == VK_SUCCESS &&
              set_loader_data(c.device, cmd) == VK_SUCCESS &&
              BeginCommandBuffer(cmd, &begin) == VK_SUCCESS;
    if (ok) {
        // The first scene is empty, and it is what the table points at.
        CmdFillBuffer(cmd, c.scenes[0].buffer, 0, 16, 0);
        CmdFillBuffer(cmd, c.scenes[0].buffer, kTableAt, kTableBytes, 0);
        CmdFillBuffer(cmd, c.scenes[0].buffer, kTableAt, 4, (uint32_t)c.scenes[0].address);
        CmdFillBuffer(cmd, c.scenes[0].buffer, kTableAt + 4, 4, (uint32_t)(c.scenes[0].address >> 32));
        CmdFillBuffer(cmd, c.scenes[0].buffer, kCountAt, 4, (uint32_t)c.count_address);
        CmdFillBuffer(cmd, c.scenes[0].buffer, kCountAt + 4, 4, (uint32_t)(c.count_address >> 32));
        full_barrier(c, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        ok = EndCommandBuffer(cmd) == VK_SUCCESS &&
             QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
             QueueWaitIdle(queue) == VK_SUCCESS;
    }
    DestroyCommandPool(c.device, pool, nullptr);
    return ok;
}

PFN_vkVoidFunction capture_hook(const char *name) {
    // To put the program's state back after our own GPU work.
    if (!std::strcmp(name, "vkCmdBindPipeline")) return (PFN_vkVoidFunction)CmdBindPipeline;
    if (!std::strcmp(name, "vkCmdPushConstants")) return (PFN_vkVoidFunction)CmdPushConstants;
    if (!std::strcmp(name, "vkCmdPushConstants2") || !std::strcmp(name, "vkCmdPushConstants2KHR"))
        return (PFN_vkVoidFunction)CmdPushConstants2KHR;
#ifdef VK_EXT_descriptor_heap
    if (!std::strcmp(name, "vkCmdBindResourceHeapEXT"))
        return (PFN_vkVoidFunction)CmdBindResourceHeapEXT;
    if (!std::strcmp(name, "vkCmdBindSamplerHeapEXT"))
        return (PFN_vkVoidFunction)CmdBindSamplerHeapEXT;
    if (!std::strcmp(name, "vkCmdPushDataEXT")) return (PFN_vkVoidFunction)CmdPushDataEXT;
#endif
#define MATCH(n, fn) \
    if (!std::strcmp(name, "vk" n)) return (PFN_vkVoidFunction)fn;
#define SAME(n) MATCH(#n, n)
    CALLS(SAME)
    return nullptr;
}

Capture *capture_create(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                        const VkPhysicalDeviceMemoryProperties &memory, float tick, LogFn log,
                        uint32_t family, PFN_vkSetDeviceLoaderData set_loader_data) {
    auto *c = new Capture;
    c->device = device;
    c->log = log;
    c->types = memory;
    c->tick = tick;
#define LOAD(n) c->n = (PFN_vk##n)gdpa(device, "vk" #n);
    CALLS(LOAD)
    LOAD(AllocateMemory) LOAD(FreeMemory) LOAD(CreateBuffer)
    LOAD(DestroyBuffer) LOAD(BindBufferMemory) LOAD(GetBufferDeviceAddress)
    LOAD(GetBufferMemoryRequirements) LOAD(CmdPipelineBarrier)
    LOAD(CreateShaderModule) LOAD(DestroyShaderModule)
    LOAD(CreatePipelineLayout) LOAD(DestroyPipelineLayout) LOAD(CreateComputePipelines)
    LOAD(DestroyPipeline) LOAD(CmdDispatch) LOAD(CmdDispatchIndirect) LOAD(CmdUpdateBuffer)
    LOAD(CmdBindPipeline) LOAD(CmdPushConstants)
#ifdef VK_EXT_descriptor_heap
    LOAD(CmdBindResourceHeapEXT) LOAD(CmdBindSamplerHeapEXT) LOAD(CmdPushDataEXT)
#endif
    LOAD(CmdPushConstants2KHR)
    LOAD(CreateQueryPool) LOAD(DestroyQueryPool) LOAD(CmdResetQueryPool)
    LOAD(CmdWriteTimestamp) LOAD(GetQueryPoolResults)
#undef LOAD
    if (!c->CmdPushConstants2KHR)
        c->CmdPushConstants2KHR = (PFN_vkCmdPushConstants2KHR)gdpa(device, "vkCmdPushConstants2");
    if (!c->GetBufferDeviceAddress)
        c->GetBufferDeviceAddress =
            (PFN_vkGetBufferDeviceAddress)gdpa(device, "vkGetBufferDeviceAddressKHR");

    make_counters(*c, gdpa);
    Scene &first = c->scenes[0];
    bool ok = make_scene(*c, first, kSceneBytes + kTableBytes) &&
              clear_scene(*c, gdpa, family, set_loader_data);
    if (ok) {
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BuildPush)};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &range;
        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.pName = "main";
        if (c->CreatePipelineLayout(device, &layout, nullptr, &c->builder_layout) == VK_SUCCESS) {
            pipeline.layout = c->builder_layout;
            auto make = [&](const uint32_t *code, size_t size, VkPipeline &out) {
                module.codeSize = size;
                module.pCode = code;
                if (c->CreateShaderModule(device, &module, nullptr, &pipeline.stage.module) !=
                    VK_SUCCESS)
                    return;
                if (c->CreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr,
                                              &out) != VK_SUCCESS)
                    out = VK_NULL_HANDLE;
                c->DestroyShaderModule(device, pipeline.stage.module, nullptr);
            };
            make(kBuildShader, sizeof(kBuildShader), c->builder);
            make(kSortShader, sizeof(kSortShader), c->sorter);
            if (!c->sorter && c->builder) {
                c->DestroyPipeline(device, c->builder, nullptr);
                c->builder = VK_NULL_HANDLE;
            }
        }
        // The work buffer, in graphics card memory.
        VkBufferCreateInfo work{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        work.size = kWorkBytes;
        work.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        bool made = c->builder &&
                    c->CreateBuffer(device, &work, nullptr, &c->work_buffer) == VK_SUCCESS;
        if (made) {
            VkMemoryRequirements need;
            c->GetBufferMemoryRequirements(device, c->work_buffer, &need);
            VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
            allocate.allocationSize = need.size;
            uint32_t &type = allocate.memoryTypeIndex;
            while (type < memory.memoryTypeCount &&
                   !((need.memoryTypeBits >> type & 1) &&
                     (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
                type++;
            made = c->AllocateMemory(device, &allocate, nullptr, &c->work_memory) == VK_SUCCESS &&
                   c->BindBufferMemory(device, c->work_buffer, c->work_memory, 0) == VK_SUCCESS;
            if (made) {
                const uint32_t type = allocate.memoryTypeIndex;
                c->log("GPU work buffer: %.1f MiB, memory type %u, heap %u, flags 0x%x",
                       double(need.size) / (1024.0 * 1024.0), type,
                       memory.memoryTypes[type].heapIndex, memory.memoryTypes[type].propertyFlags);
            }
        }
        if (made) {
            VkBufferDeviceAddressInfo where{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            where.buffer = c->work_buffer;
            c->work = c->GetBufferDeviceAddress(device, &where);
        } else if (c->builder) {
            c->DestroyPipeline(device, c->builder, nullptr);
            c->builder = VK_NULL_HANDLE;
        }
        const char *old_tree = std::getenv("GTX16_OLD_TREE");
        c->log("search tree: %s", old_tree && *old_tree == '1' ? "previous (radix)" : "new (PLOC)");
        c->log(c->builder ? "GPU build is on" : "GPU build: could not be set up, so every ray misses");
    }
    std::lock_guard<std::mutex> guard(g_lock);
    g_captures[key(device)] = c;
    if (!ok) c->scenes[0].address = 0;  // the caller checks this
    return c;
}

void capture_report(Capture *c) {
    if (!c || !c->counts) return;
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t n[7];
    for (int i = 0; i < 7; i++) {
        const uint32_t now = c->counts[i];
        n[i] = now - c->counted[i];
        c->counted[i] = now;
    }
    c->log("rays (1 in 64 counted): %u, hit %u, empty scene %u, guessed scene %u (hit %u); "
           "objects placed per scene: %u %u %u %u",
           n[0], n[1], n[2], n[3], n[4], c->scenes[0].placed, c->scenes[1].placed,
           c->scenes[2].placed, c->scenes[3].placed);
    if (n[0])
        c->log("work per ray: %.1f boxes, %.1f triangles", double(n[5]) / n[0], double(n[6]) / n[0]);
}

void capture_destroy(Capture *c) {
    if (!c) return;
    report_times(*c);
    if (c->count_buffer) c->DestroyBuffer(c->device, c->count_buffer, nullptr);
    if (c->count_memory) c->FreeMemory(c->device, c->count_memory, nullptr);
    if (c->work_buffer) c->DestroyBuffer(c->device, c->work_buffer, nullptr);
    if (c->work_memory) c->FreeMemory(c->device, c->work_memory, nullptr);
    if (c->builder) c->DestroyPipeline(c->device, c->builder, nullptr);
    if (c->sorter) c->DestroyPipeline(c->device, c->sorter, nullptr);
    if (c->builder_layout) c->DestroyPipelineLayout(c->device, c->builder_layout, nullptr);
    for (Scene &scene : c->scenes) {
        if (scene.buffer) c->DestroyBuffer(c->device, scene.buffer, nullptr);
        if (scene.memory) c->FreeMemory(c->device, scene.memory, nullptr);
    }
    {
        std::lock_guard<std::mutex> guard(g_lock);
        g_captures.erase(key(c->device));
    }
    delete c;
}

uint64_t capture_address(const Capture *c) { return c->scenes[0].address; }

void capture_keep_address(const Capture *c, PFN_vkGetDeviceProcAddr gdpa) {
    // Read again before saving, to say if the address was reused.
    Stable("scene").save(gdpa, c->device, c->scenes[0].buffer, c->scenes[0].memory, c->log);
}
