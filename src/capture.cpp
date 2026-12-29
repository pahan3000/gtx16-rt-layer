#include "capture.h"
#include "build_shader.h"
#include "sort_shader.h"

#include <algorithm>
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
    X(AllocateMemory) X(FreeMemory) X(MapMemory) X(UnmapMemory) X(CreateBuffer)               \
    X(DestroyBuffer) X(BindBufferMemory) X(BindBufferMemory2)                            \
    X(GetBufferDeviceAddress) X(BeginCommandBuffer) X(QueueSubmit) X(QueueSubmit2)            \
    X(CmdBuildAccelerationStructuresKHR)          \
    X(GetAccelerationStructureDeviceAddressKHR) X(DestroyAccelerationStructureKHR)            \
    X(CmdCopyAccelerationStructureKHR) X(MapMemory2KHR) X(UnmapMemory2KHR)

namespace {

const uint32_t kMaxTriangles = 1 << 20, kLeaf = 4;  // as in build.comp and sort.comp
const VkDeviceSize kMaxCopy = 64 << 20;  // most bytes copied for one build
// Header, at most one node per triangle (2 vec4 each), 4 vec4 per triangle (see trace.comp).
// After the room for the triangles: two 3x4 matrices for each placed object.
const uint32_t kMaxMatrices = 65536;
const VkDeviceSize kMatricesAt = 1 + VkDeviceSize(kMaxTriangles) * 6;  // in vec4
const VkDeviceSize kSceneBytes = (kMatricesAt + VkDeviceSize(kMaxMatrices) * 6) * 16;

struct Buffer {
    VkDeviceSize size = 0, offset = 0;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
};
struct Memory {
    uint32_t type = 0;
    char *mapped = nullptr;  // pointer to byte 0, if the program has it mapped
    VkDeviceSize from = 0, to = 0;
};
struct Geometry {
    VkAccelerationStructureGeometryTrianglesDataKHR data;
    VkAccelerationStructureBuildRangeInfoKHR range;
    bool opaque;
};
struct Triangle {
    float p[3][3];
    uint32_t primitive, geometry;  // what the program calls this triangle
    uint32_t object, custom, offset;  // of the placed object; filled in for the scene
    float facing;  // -1: the placed object turns the facing around
    bool opaque;
    float how;     // for the scene: opaque, never culled and mask, as trace.comp reads them
};
using Mesh = std::shared_ptr<const std::vector<Triangle>>;  // the triangles of one object
// The GPU copies what the CPU cannot see into one of these, for one build.
struct Staging {
    struct Range {
        VkDeviceAddress address;  // where the bytes are in the program's buffer
        VkDeviceSize bytes, at;   // at: where they are in our copy
        VkBuffer source;
        VkDeviceSize offset;
    };
    std::vector<Range> ranges;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    char *mapped = nullptr;
    PFN_vkDestroyBuffer destroy = nullptr;
    PFN_vkFreeMemory free = nullptr;
    ~Staging() {
        if (buffer) destroy(device, buffer, nullptr);
        if (memory) free(device, memory, nullptr);
    }
};
// One thing a command buffer does with acceleration structures, done again at every submit.
struct Build {
    enum Kind { Object, Scene, Copy } kind;
    VkAccelerationStructureKHR to = VK_NULL_HANDLE, from = VK_NULL_HANDLE;
    std::vector<Geometry> geometry;  // Object
    VkDeviceAddress instances = 0;   // Scene: where the list of placed objects is
    uint32_t count = 0;
    bool pointers = false;  // the list holds addresses of instances
    std::shared_ptr<Staging> staged;  // copies of data in graphics card memory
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
                   kWorkBytes = kSortAt + VkDeviceSize(kMaxTriangles) * 8;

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
    FIELD(GetBufferMemoryRequirements) FIELD(CmdCopyBuffer) FIELD(CmdPipelineBarrier)
    FIELD(QueueWaitIdle) FIELD(CreateShaderModule) FIELD(DestroyShaderModule)
    FIELD(CreatePipelineLayout) FIELD(DestroyPipelineLayout) FIELD(CreateComputePipelines)
    FIELD(DestroyPipeline) FIELD(CmdDispatch) FIELD(CmdDispatchIndirect) FIELD(CmdUpdateBuffer)
    FIELD(CmdBindPipeline) FIELD(CmdPushConstants) FIELD(CmdPushConstants2KHR)
    FIELD(CreateQueryPool) FIELD(DestroyQueryPool) FIELD(CmdResetQueryPool)
    FIELD(CmdWriteTimestamp) FIELD(GetQueryPoolResults)
#undef FIELD
    std::unordered_set<VkAccelerationStructureKHR> unbuilt;  // the driver never built these
    bool skip_said = false;
    std::unordered_map<VkCommandBuffer, Times> times;
    float tick = 0;  // nanoseconds per timestamp
    unsigned times_logged = 0;
    VkPipeline builder = VK_NULL_HANDLE;  // builds on the GPU; only with GTX16_GPU_BUILD=1
    VkPipeline sorter = VK_NULL_HANDLE;
    VkPipelineLayout builder_layout = VK_NULL_HANDLE;
    std::unordered_map<VkCommandBuffer, Bound> bound;
    std::unordered_map<VkAccelerationStructureKHR, Kept> kept;  // objects for the GPU
    VkBuffer work_buffer = VK_NULL_HANDLE;
    VkDeviceMemory work_memory = VK_NULL_HANDLE;
    uint64_t work = 0;
    unsigned gpu_builds = 0;
    unsigned copies = 0;
    std::mutex lock;
    std::unordered_map<VkBuffer, Buffer> buffers;
    std::unordered_map<VkDeviceMemory, Memory> memories;
    std::unordered_map<VkCommandBuffer, std::vector<Build>> builds;
    std::unordered_map<VkAccelerationStructureKHR, Mesh> meshes;
    std::unordered_map<uint64_t, VkAccelerationStructureKHR> objects;  // by device address
    unsigned updates = 0;
    VkBuffer scene_buffer = VK_NULL_HANDLE;
    VkDeviceMemory scene_memory = VK_NULL_HANDLE;
    float *scene = nullptr;
    uint64_t address = 0;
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

// Copies bytes from the program's buffer at a GPU address. False if the CPU cannot see them.
bool read(Capture &c, VkDeviceAddress from, VkDeviceSize bytes, std::vector<char> &out,
          const Staging *staged) {
    if (staged)
        for (const auto &r : staged->ranges) {
            if (from < r.address || from + bytes > r.address + r.bytes) continue;
            const char *p = staged->mapped + r.at + (from - r.address);
            out.assign(p, p + bytes);
            return true;
        }
    for (const auto &entry : c.buffers) {
        const Buffer &b = entry.second;
        if (!b.address || from < b.address || from + bytes > b.address + b.size) continue;
        auto found = c.memories.find(b.memory);
        if (found == c.memories.end()) continue;
        const Memory &m = found->second;
        const VkDeviceSize at = b.offset + (from - b.address);
        out.resize(bytes);
        if (m.mapped) {
            if (at < m.from || at + bytes > m.to) return false;
            std::memcpy(out.data(), m.mapped + at, bytes);
            return true;
        }
        if (!(c.types.memoryTypes[m.type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            return false;
        void *p = nullptr;
        if (c.MapMemory(c.device, b.memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return false;
        std::memcpy(out.data(), (const char *)p + at, bytes);
        c.UnmapMemory(c.device, b.memory);
        return true;
    }
    return false;
}

// Moves a triangle by a 3x4 matrix (rotation, size and position).
Triangle moved(const Triangle &t, const float (&m)[3][4]) {
    Triangle out = t;
    for (int p = 0; p < 3; p++)
        for (int k = 0; k < 3; k++)
            out.p[p][k] = m[k][0] * t.p[p][0] + m[k][1] * t.p[p][1] + m[k][2] * t.p[p][2] + m[k][3];
    return out;
}

// Returns null when fine, else why the triangles cannot be read.
const char *read_triangles(Capture &c, const Build &build, std::vector<Triangle> &out) {
    for (uint32_t number = 0; number < build.geometry.size(); number++) {
        const Geometry &g = build.geometry[number];
        const auto &d = g.data;
        const uint32_t count = g.range.primitiveCount;
        if (!count) continue;
        if (d.vertexFormat != VK_FORMAT_R32G32B32_SFLOAT &&
            d.vertexFormat != VK_FORMAT_R32G32B32A32_SFLOAT)
            return "this vertex format is not supported yet";
        VkTransformMatrixKHR transform;
        if (d.transformData.deviceAddress) {
            std::vector<char> bytes;
            if (!read(c, d.transformData.deviceAddress + g.range.transformOffset, sizeof(transform),
                      bytes, build.staged.get()))
                return "the CPU cannot read a geometry transform";
            std::memcpy(&transform, bytes.data(), sizeof(transform));
        }
        if (count > kMaxTriangles - out.size()) return "too many triangles";
        std::vector<uint32_t> index(count * 3);
        std::vector<char> raw;
        if (d.indexType == VK_INDEX_TYPE_NONE_KHR) {
            for (uint32_t i = 0; i < count * 3; i++) index[i] = g.range.firstVertex + i;
        } else {
            const uint32_t size = d.indexType == VK_INDEX_TYPE_UINT32 ? 4
                                  : d.indexType == VK_INDEX_TYPE_UINT16 ? 2 : 0;
            if (!size) return "this index type is not supported yet";
            if (!read(c, d.indexData.deviceAddress + g.range.primitiveOffset, count * 3 * size, raw,
                      build.staged.get()))
                return "the CPU cannot read the index data";
            for (uint32_t i = 0; i < count * 3; i++) {
                uint32_t value = 0;
                std::memcpy(&value, raw.data() + i * size, size);
                index[i] = g.range.firstVertex + value;
            }
        }
        const uint32_t low = *std::min_element(index.begin(), index.end());
        const uint32_t high = *std::max_element(index.begin(), index.end());
        const VkDeviceSize skip = d.indexType == VK_INDEX_TYPE_NONE_KHR ? g.range.primitiveOffset : 0;
        if (!read(c, d.vertexData.deviceAddress + skip + low * d.vertexStride,
                  (high - low) * d.vertexStride + 12, raw, build.staged.get()))
            return "the CPU cannot read the vertex data";
        for (uint32_t i = 0; i < count; i++) {
            Triangle t{};
            t.primitive = i;
            t.geometry = number;
            t.opaque = g.opaque;
            for (int k = 0; k < 3; k++)
                std::memcpy(t.p[k], raw.data() + (index[i * 3 + k] - low) * d.vertexStride, 12);
            bool real = true;  // Vulkan uses NaN to switch a triangle off
            for (const auto &p : t.p)
                for (float x : p) real &= std::isfinite(x);
            if (real)
                out.push_back(d.transformData.deviceAddress ? moved(t, transform.matrix) : t);
        }
    }
    return nullptr;
}

// Writes an object's matrix and the matrix back (3 rows of 4 each). Returns -1 if the placed
// object turns front and back around: by mirroring, or because the program asks for it.
float write_matrices(const VkAccelerationStructureInstanceKHR &instance, float *to) {
    const auto &m = instance.transform.matrix;
    float back[3][4] = {};
    float cross[3][3];
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < 3; k++)
            cross[r][k] = m[(r + 1) % 3][(k + 1) % 3] * m[(r + 2) % 3][(k + 2) % 3] -
                          m[(r + 1) % 3][(k + 2) % 3] * m[(r + 2) % 3][(k + 1) % 3];
    const float det = m[0][0] * cross[0][0] + m[0][1] * cross[0][1] + m[0][2] * cross[0][2];
    if (det != 0.0f)
        for (int r = 0; r < 3; r++) {
            for (int k = 0; k < 3; k++) back[r][k] = cross[k][r] / det;
            back[r][3] = -(back[r][0] * m[0][3] + back[r][1] * m[1][3] + back[r][2] * m[2][3]);
        }
    std::memcpy(to, m, 48);
    std::memcpy(to + 12, back, 48);
    const bool flip = instance.flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
    return (det < 0.0f) != flip ? -1.0f : 1.0f;
}

// Writes the node for triangles [first, last) and its children. Layout: see trace.comp.
uint32_t build_node(std::vector<Triangle> &tris, uint32_t first, uint32_t last, float *nodes,
                    uint32_t &used) {
    const uint32_t me = used++;
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (uint32_t i = first; i < last; i++)
        for (int p = 0; p < 3; p++)
            for (int k = 0; k < 3; k++) {
                lo[k] = std::min(lo[k], tris[i].p[p][k]);
                hi[k] = std::max(hi[k], tris[i].p[p][k]);
            }
    float a = (float)first, b = (float)(last - first);  // leaf: first triangle, how many
    if (last - first > kLeaf) {
        int axis = 0;
        for (int k = 1; k < 3; k++)
            if (hi[k] - lo[k] > hi[axis] - lo[axis]) axis = k;
        const uint32_t half = first + (last - first) / 2;
        std::nth_element(tris.begin() + first, tris.begin() + half, tris.begin() + last,
                         [axis](const Triangle &x, const Triangle &y) {
                             return x.p[0][axis] + x.p[1][axis] + x.p[2][axis] <
                                    y.p[0][axis] + y.p[1][axis] + y.p[2][axis];
                         });
        build_node(tris, first, half, nodes, used);  // the left child is always me + 1
        a = (float)build_node(tris, half, last, nodes, used);
        b = 0;
    }
    float *n = nodes + me * 8;
    for (int k = 0; k < 3; k++) {  // a little larger, so flat boxes still count
        const float extra = 1e-4f * std::max(1.0f, std::max(-lo[k], hi[k]));
        n[k] = lo[k] - extra;
        n[4 + k] = hi[k] + extra;
    }
    n[3] = a;
    n[7] = b;
    return me;
}

// Reads the triangles of one object and keeps them for when it is placed in the scene.
void update_object(Capture &c, const Build &build) {
    auto tris = std::make_shared<std::vector<Triangle>>();
    if (const char *why = read_triangles(c, build, *tris)) {
        c.log("object not read: %s", why);
        c.meshes.erase(build.to);
        return;
    }
    c.meshes[build.to] = std::move(tris);
}

// Places every object where the program says and builds one BVH over all of them.
void update_scene(Capture &c, const Build &build) {
    if (!c.address) return;  // there is no scene buffer
    std::vector<char> list, one;
    const VkDeviceSize step = build.pointers ? 8 : sizeof(VkAccelerationStructureInstanceKHR);
    if (build.count && !read(c, build.instances, build.count * step, list, build.staged.get())) {
        c.log("scene not updated: the CPU cannot read the list of objects");
        return;
    }
    std::vector<Triangle> tris;
    uint32_t placed = 0, missing = 0;
    for (uint32_t i = 0; i < build.count; i++) {
        VkAccelerationStructureInstanceKHR instance;
        const char *source = list.data() + i * step;
        if (build.pointers) {
            VkDeviceAddress at;
            std::memcpy(&at, source, 8);
            if (!read(c, at, sizeof(instance), one, nullptr)) {
                missing++;
                continue;
            }
            source = one.data();
        }
        std::memcpy(&instance, source, sizeof(instance));
        if (!instance.mask || !instance.accelerationStructureReference) continue;  // switched off
        auto object = c.objects.find(instance.accelerationStructureReference);
        auto mesh = object == c.objects.end() ? c.meshes.end() : c.meshes.find(object->second);
        if (mesh == c.meshes.end()) {
            missing++;
            continue;
        }
        if (mesh->second->size() > kMaxTriangles - tris.size()) {
            c.log("scene not updated: too many triangles");
            return;
        }
        if (i >= kMaxMatrices) {
            missing++;
            continue;
        }
        const float facing = write_matrices(instance, c.scene + (kMatricesAt + i * 6) * 4);
        for (const Triangle &t : *mesh->second) {
            tris.push_back(moved(t, instance.transform.matrix));
            tris.back().object = i;
            tris.back().facing = facing;
            const auto flags = instance.flags;
            const bool opaque = flags & VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR ? true
                                : flags & VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR ? false
                                                                                      : t.opaque;
            const bool both = flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            tris.back().how = float((opaque ? 1 : 0) + (both ? 2 : 0) + 4 * instance.mask);
            tris.back().custom = instance.instanceCustomIndex;
            tris.back().offset = instance.instanceShaderBindingTableRecordOffset;
        }
        placed++;
    }
    uint32_t used = 0;
    if (!tris.empty()) build_node(tris, 0, (uint32_t)tris.size(), c.scene + 4, used);
    float *corner = c.scene + 4 + used * 8;
    for (const Triangle &t : tris) {
        for (int p = 0; p < 3; p++, corner += 4) {
            std::memcpy(corner, t.p[p], 12);
            corner[3] = p == 0 ? (float)t.primitive : p == 1 ? t.facing : t.how;
        }
        const float rest[4] = {(float)t.object, (float)t.custom, (float)t.offset, (float)t.geometry};
        std::memcpy(corner, rest, 16);
        corner += 4;
    }
    c.scene[0] = (float)used;
    if (++c.updates <= 20 || c.updates % 100 == 0)
        c.log("scene %u: %u objects, %u triangles, %u objects missing", c.updates, placed,
              (unsigned)tris.size(), missing);
}

// GTX16_COPY=1 copies everything, to test this on GPUs where the CPU sees all memory.
bool copy_all() {
    const char *on = std::getenv("GTX16_COPY");
    return on && *on == '1';
}

// Notes that these bytes must be copied by the GPU, if the CPU cannot see them.
void want(Capture &c, Staging &s, VkDeviceAddress from, VkDeviceSize bytes, VkDeviceSize &total) {
    for (const auto &entry : c.buffers) {
        const Buffer &b = entry.second;
        if (!b.address || from < b.address || from >= b.address + b.size) continue;
        auto found = c.memories.find(b.memory);
        if (found == c.memories.end()) continue;
        const auto flags = c.types.memoryTypes[found->second.type].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !copy_all()) return;
        bytes = std::min(bytes, b.address + b.size - from);  // never past the end
        if (!bytes || bytes > kMaxCopy - total) return;
        s.ranges.push_back({from, bytes, total, entry.first, from - b.address});
        total += (bytes + 15) & ~VkDeviceSize(15);
        return;
    }
}

// Records commands that copy the data of one build out of graphics card memory.
void stage(Capture &c, VkCommandBuffer cmd, Build &build) {
    auto s = std::make_shared<Staging>();
    VkDeviceSize total = 0;
    for (const Geometry &g : build.geometry) {
        const auto &d = g.data;
        const VkDeviceSize count = g.range.primitiveCount;
        if (!count) continue;
        if (d.transformData.deviceAddress)
            want(c, *s, d.transformData.deviceAddress + g.range.transformOffset,
                 sizeof(VkTransformMatrixKHR), total);
        VkDeviceAddress vertices = d.vertexData.deviceAddress;
        VkDeviceSize last = g.range.firstVertex + VkDeviceSize(d.maxVertex);
        if (d.indexType == VK_INDEX_TYPE_NONE_KHR) {
            vertices += g.range.primitiveOffset;
            last = g.range.firstVertex + count * 3 - 1;
        } else {
            const VkDeviceSize size = d.indexType == VK_INDEX_TYPE_UINT32 ? 4 : 2;
            want(c, *s, d.indexData.deviceAddress + g.range.primitiveOffset, count * 3 * size, total);
        }
        want(c, *s, vertices, last * d.vertexStride + 12, total);
    }
    if (build.kind == Build::Scene && build.count && !build.pointers)
        want(c, *s, build.instances,
             build.count * VkDeviceSize(sizeof(VkAccelerationStructureInstanceKHR)), total);
    if (s->ranges.empty()) return;  // the CPU sees everything

    s->device = c.device;
    s->destroy = c.DestroyBuffer;
    s->free = c.FreeMemory;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = total;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (c.CreateBuffer(c.device, &info, nullptr, &s->buffer) != VK_SUCCESS) return;
    VkMemoryRequirements need;
    c.GetBufferMemoryRequirements(c.device, s->buffer, &need);
    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = need.size;
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    int chosen = -1;
    for (uint32_t i = 0; i < c.types.memoryTypeCount; i++) {
        const auto flags = c.types.memoryTypes[i].propertyFlags;
        if (!(need.memoryTypeBits >> i & 1) || (flags & wanted) != wanted) continue;
        const bool cached = flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;  // much faster to read
        if (chosen < 0 || cached) chosen = (int)i;
        if (cached) break;
    }
    if (chosen < 0) return;
    allocate.memoryTypeIndex = (uint32_t)chosen;
    void *p = nullptr;
    if (c.AllocateMemory(c.device, &allocate, nullptr, &s->memory) != VK_SUCCESS ||
        c.BindBufferMemory(c.device, s->buffer, s->memory, 0) != VK_SUCCESS ||
        c.MapMemory(c.device, s->memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
        c.log("object: could not make room to copy from graphics card memory");
        return;
    }
    s->mapped = (char *)p;

    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    c.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         1, &barrier, 0, nullptr, 0, nullptr);
    for (const auto &r : s->ranges) {
        const VkBufferCopy region{r.offset, r.at, r.bytes};
        c.CmdCopyBuffer(cmd, r.source, s->buffer, 1, &region);
    }
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    c.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    if (++c.copies <= 10)
        c.log("object or list: copying %u bytes from graphics card memory", (unsigned)total);
    build.staged = std::move(s);
}

bool gpu_mode() {
    const char *on = std::getenv("GTX16_GPU_BUILD");
    return on && *on == '1';
}

// GTX16_SKIP_DRIVER=1, only with the GPU build: leave out the driver's own builds, which our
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

// Writes the times of one command buffer's last run to the log. The first 20 only.
void log_times(Capture &c, const Times &t) {
    const uint32_t count = (uint32_t)t.pieces.size() * 2;
    std::vector<uint64_t> at(count);
    if (!count || c.times_logged >= 20 ||
        c.GetQueryPoolResults(c.device, t.pool, 0, count, count * 8, at.data(), 8,
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return;
    double ms[kParts] = {};
    for (uint32_t i = 0; i < count; i += 2)
        ms[t.pieces[i / 2]] += double(at[i + 1] - at[i]) * c.tick / 1e6;
    c.times_logged++;
    c.log("build times for %u triangles: driver %.2f ms, copy %.2f ms, place %.2f ms, "
          "sort %.2f ms, boxes %.2f ms",
          t.triangles, ms[kDriver], ms[kKeep], ms[kPlace], ms[kSort], ms[kBoxes]);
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
    if (number < 3)
        c.CmdDispatch(cmd, (items + 63) / 64, 1, 1);
    else  // an earlier step wrote how much work this is
        c.CmdDispatchIndirect(cmd, c.work_buffer, indirect);
    full_barrier(c, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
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

// Sorts up to kMaxTriangles (key, triangle) pairs: blocks of 256 first, then merges them.
void sort_triangles(Capture &c, VkCommandBuffer cmd, BuildPush push) {
    c.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.sorter);
    sort_pass(c, cmd, push, 0, 0);
    for (uint32_t height = 512; height <= kMaxTriangles; height *= 2) {
        sort_pass(c, cmd, push, 1, height);
        for (uint32_t h = height / 2; h > 256; h /= 2) sort_pass(c, cmd, push, 2, h);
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
        if (d.transformData.deviceAddress) why = "geometry transforms are not supported yet";
        if (g.range.primitiveCount > kMaxKept - total) why = "too many triangles";
        if (why) {
            c.log("GPU scene: object not kept: %s", why);
            return;
        }
        total += g.range.primitiveCount;
    }
    if (!total) return;
    if (c.kept.size() >= kMaxObjects || !room(c, total, first)) {
        c.log("GPU scene: object not kept: no room left");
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

// Records the GPU work that places the objects and builds the tree over all their triangles.
void gpu_scene(Capture &c, VkCommandBuffer cmd, const Build &build) {
    if (build.pointers || build.count > kMaxPlaced) {
        if (build.pointers) c.log("GPU scene not built: this kind of list is not supported yet");
        else c.log("GPU scene not built: too many placed objects (%u)", build.count);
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
    push.scene = c.address;
    push.work = c.work;
    push.instances = build.instances;
    push.count = build.count;
    push.objects = (uint32_t)objects.size();
    Times *timed = time_start(c, cmd, kPlace);
    step(c, cmd, push, 1, build.count);  // which object is each
    step(c, cmd, push, 2, 1);            // where its triangles go
    step(c, cmd, push, 6, 0, 0);         // the box around all triangles
    step(c, cmd, push, 7, 0, 0);         // a sort key for every triangle
    time_end(c, cmd, timed);
    const char *unsorted = std::getenv("GTX16_NO_SORT");  // to measure what sorting gives
    if (!unsorted || *unsorted != '1') {
        timed = time_start(c, cmd, kSort);
        sort_triangles(c, cmd, push);
        time_end(c, cmd, timed);
    }
    timed = time_start(c, cmd, kPlace);
    step(c, cmd, push, 3, 0, 0);         // place the triangles, in sorted order
    time_end(c, cmd, timed);
    timed = time_start(c, cmd, kBoxes);
    step(c, cmd, push, 4, 0, 16);        // the nodes, and the boxes of the leaves
    // kMaxTriangles halve 18 times down to a leaf of 4.
    for (int level = 0; level < 18; level++) step(c, cmd, push, 5, 0, 16);
    time_end(c, cmd, timed);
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

void process(Capture &c, const std::vector<Build> &builds) {
    for (const Build &build : builds) {
        if (build.kind == Build::Object) {
            update_object(c, build);
        } else if (build.kind == Build::Scene) {
            update_scene(c, build);
        } else {  // programs often copy an object to make it smaller
            auto mesh = c.meshes.find(build.from);
            if (mesh != c.meshes.end()) {
                const Mesh shared = mesh->second;
                c.meshes[build.to] = shared;
            }
        }
    }
}

// Sends the work to the GPU and reads the triangles. Normally they are read first. If the GPU
// has to copy some out of its own memory, we wait for it and read afterwards, so rays traced
// in the same submission still see the scene from before.
template <typename Send>
VkResult submit(Capture &c, VkQueue queue, const std::vector<VkCommandBuffer> &cmds, Send send) {
    std::vector<Build> builds;
    bool wait = false;
    {
        std::lock_guard<std::mutex> guard(c.lock);
        for (VkCommandBuffer cmd : cmds) {
            auto found = c.builds.find(cmd);
            if (found == c.builds.end()) continue;
            for (const Build &build : found->second) {
                wait |= build.staged != nullptr;
                builds.push_back(build);
            }
        }
        if (!wait) process(c, builds);
    }
    const VkResult r = send();
    if (wait && r == VK_SUCCESS && c.QueueWaitIdle(queue) == VK_SUCCESS) {
        std::lock_guard<std::mutex> guard(c.lock);
        process(c, builds);
    }
    return r;
}

#define HOOK(ret, name) VKAPI_ATTR ret VKAPI_CALL name

HOOK(VkResult, AllocateMemory)(VkDevice device, const VkMemoryAllocateInfo *info,
                               const VkAllocationCallbacks *alloc, VkDeviceMemory *out) {
    Capture &c = of(device);
    const VkResult r = c.AllocateMemory(device, info, alloc, out);
    if (r == VK_SUCCESS) {
        std::lock_guard<std::mutex> guard(c.lock);
        c.memories[*out] = Memory{info->memoryTypeIndex};
    } else {
        c.log("memory allocation FAILED: %d, %u MB, type %u", (int)r,
              (unsigned)(info->allocationSize >> 20), info->memoryTypeIndex);
    }
    return r;
}
HOOK(void, FreeMemory)(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *alloc) {
    Capture &c = of(device);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        c.memories.erase(memory);
    }
    c.FreeMemory(device, memory, alloc);
}
void mapped(Capture &c, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, void *p) {
    std::lock_guard<std::mutex> guard(c.lock);
    Memory &m = c.memories[memory];
    m.mapped = (char *)p - offset;
    m.from = offset;
    m.to = size == VK_WHOLE_SIZE ? VK_WHOLE_SIZE : offset + size;
}
void unmapped(Capture &c, VkDeviceMemory memory) {
    std::lock_guard<std::mutex> guard(c.lock);
    c.memories[memory].mapped = nullptr;
}
HOOK(VkResult, MapMemory)(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                          VkDeviceSize size, VkMemoryMapFlags flags, void **out) {
    Capture &c = of(device);
    const VkResult r = c.MapMemory(device, memory, offset, size, flags, out);
    if (r == VK_SUCCESS) mapped(c, memory, offset, size, *out);
    return r;
}
HOOK(void, UnmapMemory)(VkDevice device, VkDeviceMemory memory) {
    Capture &c = of(device);
    unmapped(c, memory);
    c.UnmapMemory(device, memory);
}
HOOK(VkResult, MapMemory2KHR)(VkDevice device, const VkMemoryMapInfoKHR *info, void **out) {
    Capture &c = of(device);
    const VkResult r = c.MapMemory2KHR(device, info, out);
    if (r == VK_SUCCESS) mapped(c, info->memory, info->offset, info->size, *out);
    return r;
}
HOOK(VkResult, UnmapMemory2KHR)(VkDevice device, const VkMemoryUnmapInfoKHR *info) {
    Capture &c = of(device);
    unmapped(c, info->memory);
    return c.UnmapMemory2KHR(device, info);
}
HOOK(VkResult, CreateBuffer)(VkDevice device, const VkBufferCreateInfo *info,
                             const VkAllocationCallbacks *alloc, VkBuffer *out) {
    Capture &c = of(device);
    // Let us copy from every buffer that has a GPU address.
    VkBufferCreateInfo changed = *info;
    changed.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBufferUsageFlags2CreateInfoKHR *usage2 = nullptr;  // replaces usage, if present
    for (auto *next = (VkBaseOutStructure *)info->pNext; next; next = next->pNext)
        if (next->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR)
            usage2 = (VkBufferUsageFlags2CreateInfoKHR *)next;
    const auto before = usage2 ? usage2->usage : 0;
    if (usage2) usage2->usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VkResult r = c.CreateBuffer(device, &changed, alloc, out);
    if (usage2) usage2->usage = before;
    if (r == VK_SUCCESS) {
        std::lock_guard<std::mutex> guard(c.lock);
        c.buffers[*out] = Buffer{info->size};
    }
    return r;
}
HOOK(void, DestroyBuffer)(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *alloc) {
    Capture &c = of(device);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        c.buffers.erase(buffer);
    }
    c.DestroyBuffer(device, buffer, alloc);
}
void bound(Capture &c, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
    std::lock_guard<std::mutex> guard(c.lock);
    c.buffers[buffer].memory = memory;
    c.buffers[buffer].offset = offset;
}
HOOK(VkResult, BindBufferMemory)(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                                 VkDeviceSize offset) {
    Capture &c = of(device);
    bound(c, buffer, memory, offset);
    return c.BindBufferMemory(device, buffer, memory, offset);
}
HOOK(VkResult, BindBufferMemory2)(VkDevice device, uint32_t count,
                                  const VkBindBufferMemoryInfo *infos) {
    Capture &c = of(device);
    for (uint32_t i = 0; i < count; i++)
        bound(c, infos[i].buffer, infos[i].memory, infos[i].memoryOffset);
    return c.BindBufferMemory2(device, count, infos);
}
HOOK(VkDeviceAddress, GetBufferDeviceAddress)(VkDevice device,
                                              const VkBufferDeviceAddressInfo *info) {
    Capture &c = of(device);
    const VkDeviceAddress address = c.GetBufferDeviceAddress(device, info);
    std::lock_guard<std::mutex> guard(c.lock);
    c.buffers[info->buffer].address = address;
    return address;
}
HOOK(VkResult, BeginCommandBuffer)(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
    Capture &c = of(cmd);
    {
        std::lock_guard<std::mutex> guard(c.lock);
        c.builds.erase(cmd);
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
        c.meshes.erase(object);
        c.kept.erase(object);
        c.unbuilt.erase(object);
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
        Build build{Build::Copy};
        build.from = info->src;
        build.to = info->dst;
        c.builds[cmd].push_back(build);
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
        Build build{top ? Build::Scene : Build::Object};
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
        if (c.builder) {  // the CPU reads nothing in this mode
            if (top)
                gpu_scene(c, cmd, build);
            else
                gpu_object(c, cmd, build);
            // A program that wants to compact an object asks the driver how big it is, so
            // the driver has to build that one.
            if (skip_mode() &&
                !(infos[i].flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)) {
                c.unbuilt.insert(build.to);
                if (!c.skip_said) c.log("the driver's own builds are skipped");
                c.skip_said = true;
            } else {
                c.unbuilt.erase(build.to);
                left.push_back(infos[i]);
                left_ranges.push_back(ranges[i]);
            }
            continue;
        }
        stage(c, cmd, build);
        c.builds[cmd].push_back(std::move(build));
        left.push_back(infos[i]);
        left_ranges.push_back(ranges[i]);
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
HOOK(VkResult, QueueSubmit)(VkQueue queue, uint32_t count, const VkSubmitInfo *submits,
                            VkFence fence) {
    Capture &c = of(queue);
    std::vector<VkCommandBuffer> cmds;
    for (uint32_t i = 0; i < count; i++)
        cmds.insert(cmds.end(), submits[i].pCommandBuffers,
                    submits[i].pCommandBuffers + submits[i].commandBufferCount);
    return submit(c, queue, cmds, [&] { return c.QueueSubmit(queue, count, submits, fence); });
}
HOOK(VkResult, QueueSubmit2)(VkQueue queue, uint32_t count, const VkSubmitInfo2 *submits,
                             VkFence fence) {
    Capture &c = of(queue);
    std::vector<VkCommandBuffer> cmds;
    for (uint32_t i = 0; i < count; i++)
        for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; j++)
            cmds.push_back(submits[i].pCommandBufferInfos[j].commandBuffer);
    return submit(c, queue, cmds, [&] { return c.QueueSubmit2(queue, count, submits, fence); });
}

}  // namespace

PFN_vkVoidFunction capture_hook(const char *name) {
    if (gpu_mode()) {  // to put the program's state back after our own GPU work
        if (!std::strcmp(name, "vkCmdBindPipeline")) return (PFN_vkVoidFunction)CmdBindPipeline;
        if (!std::strcmp(name, "vkCmdPushConstants")) return (PFN_vkVoidFunction)CmdPushConstants;
        if (!std::strcmp(name, "vkCmdPushConstants2") || !std::strcmp(name, "vkCmdPushConstants2KHR"))
            return (PFN_vkVoidFunction)CmdPushConstants2KHR;
    }
#define MATCH(n, fn) \
    if (!std::strcmp(name, "vk" n)) return (PFN_vkVoidFunction)fn;
#define SAME(n) MATCH(#n, n)
    CALLS(SAME)
    MATCH("BindBufferMemory2KHR", BindBufferMemory2)
    MATCH("GetBufferDeviceAddressKHR", GetBufferDeviceAddress)
    MATCH("QueueSubmit2KHR", QueueSubmit2)
    MATCH("MapMemory2", MapMemory2KHR)
    MATCH("UnmapMemory2", UnmapMemory2KHR)
    return nullptr;
}

Capture *capture_create(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                        const VkPhysicalDeviceMemoryProperties &memory, float tick, LogFn log) {
    auto *c = new Capture;
    c->device = device;
    c->log = log;
    c->types = memory;
    c->tick = tick;
#define LOAD(n) c->n = (PFN_vk##n)gdpa(device, "vk" #n);
    CALLS(LOAD)
    LOAD(GetBufferMemoryRequirements) LOAD(CmdCopyBuffer) LOAD(CmdPipelineBarrier)
    LOAD(QueueWaitIdle) LOAD(CreateShaderModule) LOAD(DestroyShaderModule)
    LOAD(CreatePipelineLayout) LOAD(DestroyPipelineLayout) LOAD(CreateComputePipelines)
    LOAD(DestroyPipeline) LOAD(CmdDispatch) LOAD(CmdDispatchIndirect) LOAD(CmdUpdateBuffer)
    LOAD(CmdBindPipeline) LOAD(CmdPushConstants) LOAD(CmdPushConstants2KHR)
    LOAD(CreateQueryPool) LOAD(DestroyQueryPool) LOAD(CmdResetQueryPool)
    LOAD(CmdWriteTimestamp) LOAD(GetQueryPoolResults)
#undef LOAD
    if (!c->CmdPushConstants2KHR)
        c->CmdPushConstants2KHR = (PFN_vkCmdPushConstants2KHR)gdpa(device, "vkCmdPushConstants2");
    if (!c->MapMemory2KHR) c->MapMemory2KHR = (PFN_vkMapMemory2KHR)gdpa(device, "vkMapMemory2");
    if (!c->UnmapMemory2KHR)
        c->UnmapMemory2KHR = (PFN_vkUnmapMemory2KHR)gdpa(device, "vkUnmapMemory2");
    if (!c->BindBufferMemory2)
        c->BindBufferMemory2 = (PFN_vkBindBufferMemory2)gdpa(device, "vkBindBufferMemory2KHR");
    if (!c->GetBufferDeviceAddress)
        c->GetBufferDeviceAddress =
            (PFN_vkGetBufferDeviceAddress)gdpa(device, "vkGetBufferDeviceAddressKHR");
    if (!c->QueueSubmit2) c->QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(device, "vkQueueSubmit2KHR");

    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = kSceneBytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bool ok = c->GetBufferDeviceAddress &&
              c->CreateBuffer(device, &info, nullptr, &c->scene_buffer) == VK_SUCCESS;
    if (ok) {
        VkMemoryRequirements need;
        c->GetBufferMemoryRequirements(device, c->scene_buffer, &need);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
        allocate.allocationSize = need.size;
        const VkMemoryPropertyFlags wanted =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        auto find = [&](VkMemoryPropertyFlags flags_wanted) {
            uint32_t type = 0;
            while (type < memory.memoryTypeCount &&
                   !((need.memoryTypeBits >> type & 1) &&
                     (memory.memoryTypes[type].propertyFlags & flags_wanted) == flags_wanted))
                type++;
            return type;
        };
        void *p = nullptr;
        // Built on the GPU, the scene is much faster in graphics card memory. The CPU still
        // has to see it once, so it needs memory that is both. Fall back if there is none.
        bool allocated = false;
        if (gpu_mode()) {
            allocate.memoryTypeIndex = find(wanted | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            allocated = allocate.memoryTypeIndex < memory.memoryTypeCount &&
                        c->AllocateMemory(device, &allocate, nullptr, &c->scene_memory) == VK_SUCCESS;
            c->log(allocated ? "scene is in graphics card memory"
                             : "scene did NOT fit in graphics card memory: this will be slow");
        }
        if (!allocated) {
            allocate.memoryTypeIndex = find(wanted);
            allocated = c->AllocateMemory(device, &allocate, nullptr, &c->scene_memory) == VK_SUCCESS;
        }
        ok = allocated &&
             c->BindBufferMemory(device, c->scene_buffer, c->scene_memory, 0) == VK_SUCCESS &&
             c->MapMemory(device, c->scene_memory, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS;
        if (ok) {
            const uint32_t type = allocate.memoryTypeIndex;
            c->log("GPU scene buffer: %.1f MiB, memory type %u, heap %u, flags 0x%x",
                   double(need.size) / (1024.0 * 1024.0), type,
                   memory.memoryTypes[type].heapIndex, memory.memoryTypes[type].propertyFlags);
            c->scene = (float *)p;
            c->scene[0] = 0;  // no triangles yet: every ray misses
            VkBufferDeviceAddressInfo where{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            where.buffer = c->scene_buffer;
            c->address = c->GetBufferDeviceAddress(device, &where);
        }
    }
    if (ok && gpu_mode()) {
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
        c->log(c->builder ? "GPU build is on" : "GPU build: could not be set up");
    }
    std::lock_guard<std::mutex> guard(g_lock);
    g_captures[key(device)] = c;
    if (!ok) c->address = 0;  // the caller checks this
    return c;
}

void capture_destroy(Capture *c) {
    if (!c) return;
    report_times(*c);
    c->builds.clear();  // frees the copies
    if (c->work_buffer) c->DestroyBuffer(c->device, c->work_buffer, nullptr);
    if (c->work_memory) c->FreeMemory(c->device, c->work_memory, nullptr);
    if (c->builder) c->DestroyPipeline(c->device, c->builder, nullptr);
    if (c->sorter) c->DestroyPipeline(c->device, c->sorter, nullptr);
    if (c->builder_layout) c->DestroyPipelineLayout(c->device, c->builder_layout, nullptr);
    if (c->scene_buffer) c->DestroyBuffer(c->device, c->scene_buffer, nullptr);
    if (c->scene_memory) c->FreeMemory(c->device, c->scene_memory, nullptr);
    {
        std::lock_guard<std::mutex> guard(g_lock);
        g_captures.erase(key(c->device));
    }
    delete c;
}

uint64_t capture_address(const Capture *c) { return c->address; }
