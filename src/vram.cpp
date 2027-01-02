#include "vram.h"

#include <cstring>
#include <map>
#include <mutex>
#include <utility>

namespace {

// kAll: every allocation. The others are what some of it is used for.
enum Kind { kAll, kTargets, kStorage, kTextures, kScenes, kKinds };

struct Next {
    PFN_vkAllocateMemory allocate;
    PFN_vkFreeMemory free;
    PFN_vkCreateImage create_image;
    PFN_vkDestroyImage destroy_image;
    PFN_vkGetImageMemoryRequirements image_needs;
    PFN_vkCreateAccelerationStructureKHR create_scene;
    PFN_vkDestroyAccelerationStructureKHR destroy_scene;
#ifdef VK_KHR_device_address_commands
    PFN_vkCreateAccelerationStructure2KHR create_scene2;
#endif
};

std::mutex g_lock;
std::map<VkDevice, Next> g_next;
std::map<std::pair<int, uint64_t>, std::pair<Kind, uint64_t>> g_items;  // (object type, handle)
uint64_t g_total[kKinds];
uint64_t g_by_type[VK_MAX_MEMORY_TYPES];

Next next_of(VkDevice device) {
    std::lock_guard<std::mutex> guard(g_lock);
    return g_next[device];
}

// For allocations the "kind" is kAll and `type` their memory type.
void add(int object, uint64_t handle, Kind kind, uint64_t size, uint32_t type = 0) {
    std::lock_guard<std::mutex> guard(g_lock);
    g_items[{object, handle}] = {kind, size};
    g_total[kind] += size;
    if (kind == kAll) {
        g_by_type[type] += size;
        g_items[{object + 100, handle}] = {kAll, type};
    }
}

void remove(int object, uint64_t handle) {
    std::lock_guard<std::mutex> guard(g_lock);
    const auto found = g_items.find({object, handle});
    if (found == g_items.end()) return;
    const Kind kind = found->second.first;
    g_total[kind] -= found->second.second;
    if (kind == kAll) {
        g_by_type[g_items[{object + 100, handle}].second] -= found->second.second;
        g_items.erase({object + 100, handle});
    }
    g_items.erase({object, handle});
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info,
                                              const VkAllocationCallbacks *alloc, VkDeviceMemory *out) {
    const VkResult result = next_of(device).allocate(device, info, alloc, out);
    if (result == VK_SUCCESS) add(0, (uint64_t)*out, kAll, info->allocationSize, info->memoryTypeIndex);
    return result;
}

VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *alloc) {
    remove(0, (uint64_t)memory);
    next_of(device).free(device, memory, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice device, const VkImageCreateInfo *info,
                                           const VkAllocationCallbacks *alloc, VkImage *out) {
    const Next next = next_of(device);
    const VkResult result = next.create_image(device, info, alloc, out);
    // A sparse image's size is only address space, and a disjoint one cannot be asked this way.
    if (result != VK_SUCCESS || (info->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_DISJOINT_BIT)))
        return result;
    VkMemoryRequirements need{};
    next.image_needs(device, *out, &need);
    const Kind kind = info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
                          ? kTargets
                      : info->usage & VK_IMAGE_USAGE_STORAGE_BIT ? kStorage
                                                                 : kTextures;
    add(1, (uint64_t)*out, kind, need.size);
    return result;
}

VKAPI_ATTR void VKAPI_CALL DestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks *alloc) {
    remove(1, (uint64_t)image);
    next_of(device).destroy_image(device, image, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateScene(VkDevice device, const VkAccelerationStructureCreateInfoKHR *info,
                                           const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out) {
    const VkResult result = next_of(device).create_scene(device, info, alloc, out);
    if (result == VK_SUCCESS) add(2, (uint64_t)*out, kScenes, info->size);
    return result;
}

#ifdef VK_KHR_device_address_commands
// The newer call, which vkd3d-proton uses when the driver has it.
VKAPI_ATTR VkResult VKAPI_CALL CreateScene2(VkDevice device, const VkAccelerationStructureCreateInfo2KHR *info,
                                            const VkAllocationCallbacks *alloc, VkAccelerationStructureKHR *out) {
    const VkResult result = next_of(device).create_scene2(device, info, alloc, out);
    if (result == VK_SUCCESS) add(2, (uint64_t)*out, kScenes, info->addressRange.size);
    return result;
}
#endif

VKAPI_ATTR void VKAPI_CALL DestroyScene(VkDevice device, VkAccelerationStructureKHR scene,
                                        const VkAllocationCallbacks *alloc) {
    remove(2, (uint64_t)scene);
    next_of(device).destroy_scene(device, scene, alloc);
}

}  // namespace

PFN_vkVoidFunction vram_hook(VkDevice device, const char *wanted, PFN_vkVoidFunction next,
                             PFN_vkGetDeviceProcAddr gdpa) {
    if (!next) return next;
    std::lock_guard<std::mutex> guard(g_lock);
#define COUNT(name, field, ours)                  \
    if (!std::strcmp(wanted, #name)) {            \
        g_next[device].field = (PFN_##name)next;  \
        return (PFN_vkVoidFunction)ours;          \
    }
    COUNT(vkAllocateMemory, allocate, AllocateMemory)
    COUNT(vkFreeMemory, free, FreeMemory)
    if (!std::strcmp(wanted, "vkCreateImage")) {
        g_next[device].create_image = (PFN_vkCreateImage)next;
        g_next[device].image_needs = (PFN_vkGetImageMemoryRequirements)gdpa(device, "vkGetImageMemoryRequirements");
        return (PFN_vkVoidFunction)CreateImage;
    }
    COUNT(vkDestroyImage, destroy_image, DestroyImage)
    COUNT(vkCreateAccelerationStructureKHR, create_scene, CreateScene)
    COUNT(vkDestroyAccelerationStructureKHR, destroy_scene, DestroyScene)
#ifdef VK_KHR_device_address_commands
    COUNT(vkCreateAccelerationStructure2KHR, create_scene2, CreateScene2)
#endif
#undef COUNT
    return next;
}

void vram_report(void (*log)(const char *, ...), const VkPhysicalDeviceMemoryProperties &memory,
                 uint32_t heap, uint64_t used) {
    uint64_t total[kKinds], video = 0;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        std::memcpy(total, g_total, sizeof total);
        for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
            if (memory.memoryTypes[i].heapIndex == heap) video += g_by_type[i];
    }
    if (!total[kAll]) return;
    auto mb = [](uint64_t bytes) { return (unsigned)(bytes >> 20); };
    log("video memory: game took %u MB, driver and others %u MB | inside it: render targets %u, storage images %u,"
        " textures %u, ray tracing scenes %u MB",
        mb(video), mb(used > video ? used - video : 0), mb(total[kTargets]), mb(total[kStorage]),
        mb(total[kTextures]), mb(total[kScenes]));
}
