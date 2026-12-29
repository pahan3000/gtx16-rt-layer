// Stage 1: a Vulkan layer that changes nothing and only writes a log.
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

const char *const kLayerName = "VK_LAYER_GTX16_rt";

std::mutex g_lock;      // protects the two maps
std::mutex g_log_lock;  // protects the log file

void logf(const char *fmt, ...) {
    std::lock_guard<std::mutex> guard(g_log_lock);
    const char *path = std::getenv("GTX16_LOG");
    FILE *f = std::fopen(path && *path ? path : "gtx16_layer.log", "a");
    if (!f) return;
    va_list args;
    va_start(args, fmt);
    std::vfprintf(f, fmt, args);
    va_end(args);
    std::fputc('\n', f);
    std::fclose(f);
}

struct InstanceData {
    VkInstance instance;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance destroy;
    PFN_vkEnumerateDeviceExtensionProperties enum_ext;
    PFN_vkGetPhysicalDeviceProperties props;
    PFN_vkGetPhysicalDeviceFeatures2 features2;
};

struct DeviceData {
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyDevice destroy;
    PFN_vkCreateShaderModule create_shader;
    unsigned shaders = 0;
    unsigned ray_query_shaders = 0;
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
    GET(features2, vkGetPhysicalDeviceFeatures2);
#undef GET
    if (!data.features2)
        data.features2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*out, "vkGetPhysicalDeviceFeatures2KHR");
    {
        std::lock_guard<std::mutex> guard(g_lock);
        g_instances[key(*out)] = data;
    }
    const VkApplicationInfo *app = info->pApplicationInfo;
    logf("--- layer loaded, instance created ---");
    logf("app: %s", app && app->pApplicationName ? app->pApplicationName : "(none)");
    logf("engine: %s", app && app->pEngineName ? app->pEngineName : "(none)");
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
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = (PFN_vkCreateDevice)gipa(inst.instance, "vkCreateDevice");
    if (!create) return VK_ERROR_INITIALIZATION_FAILED;

    log_gpu(inst, gpu);
    logf("device extensions asked for: %u", info->enabledExtensionCount);
    for (uint32_t i = 0; i < info->enabledExtensionCount; i++)
        logf("  %s", info->ppEnabledExtensionNames[i]);

    VkResult result = create(gpu, info, alloc, out);
    logf("vkCreateDevice result: %d", (int)result);
    if (result != VK_SUCCESS) return result;

    DeviceData data{};
    data.gdpa = gdpa;
    data.destroy = (PFN_vkDestroyDevice)gdpa(*out, "vkDestroyDevice");
    data.create_shader = (PFN_vkCreateShaderModule)gdpa(*out, "vkCreateShaderModule");
    std::lock_guard<std::mutex> guard(g_lock);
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
    logf("device destroyed (shader modules: %u, with ray query: %u)", data.shaders,
         data.ray_query_shaders);
    data.destroy(device, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateShaderModule(VkDevice device,
                                                  const VkShaderModuleCreateInfo *info,
                                                  const VkAllocationCallbacks *alloc,
                                                  VkShaderModule *out) {
    const bool ray = uses_ray_query(info->pCode, info->codeSize);
    PFN_vkCreateShaderModule next;
    unsigned number;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        DeviceData &data = g_devices[key(device)];
        next = data.create_shader;
        number = ++data.shaders;
        if (ray) data.ray_query_shaders++;
    }
    if (ray || number == 1)
        logf("shader module #%u: %u bytes, ray query: %s", number, (unsigned)info->codeSize,
             ray ? "YES" : "no");
    return next(device, info, alloc, out);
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
    PFN_vkEnumerateDeviceExtensionProperties next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_instances[key(gpu)].enum_ext;
    }
    return next(gpu, layer, count, props);
}

// The test program calls this to prove the layer is active.
VKAPI_ATTR uint32_t VKAPI_CALL Gtx16Stage() { return 1; }

#define HOOK(name, fn) \
    if (!std::strcmp(wanted, name)) return (PFN_vkVoidFunction)fn

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char *wanted) {
    PFN_vkGetDeviceProcAddr next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_devices[key(device)].gdpa;
    }
    HOOK("vkGetDeviceProcAddr", GetDeviceProcAddr);
    HOOK("vkDestroyDevice", DestroyDevice);
    HOOK("vkCreateShaderModule", CreateShaderModule);
    return next(device, wanted);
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
    HOOK("vkGtx16Stage", Gtx16Stage);
    PFN_vkGetInstanceProcAddr next;
    {
        std::lock_guard<std::mutex> guard(g_lock);
        next = g_instances[key(instance)].gipa;
    }
    return next ? next(instance, wanted) : nullptr;
}

}  // namespace

EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v) {
    if (!v || v->loaderLayerInterfaceVersion < 2) return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = GetInstanceProcAddr;
    v->pfnGetDeviceProcAddr = GetDeviceProcAddr;
    v->pfnGetPhysicalDeviceProcAddr = nullptr;
    return VK_SUCCESS;
}
