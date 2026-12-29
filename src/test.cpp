// Small test: start Vulkan, make a device and one tiny shader, check the layer saw it.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstdio>
#include <vector>

#ifdef _WIN32
#include <windows.h>
static void *load_vulkan() {
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    return lib ? (void *)GetProcAddress(lib, "vkGetInstanceProcAddr") : nullptr;
}
#else
#include <dlfcn.h>
static void *load_vulkan() {
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
    return lib ? dlsym(lib, "vkGetInstanceProcAddr") : nullptr;
}
#endif

static int fail(const char *why) {
    std::printf("RESULT: FAIL - %s\n", why);
    return 1;
}

int main() {
    auto gipa = (PFN_vkGetInstanceProcAddr)load_vulkan();
    if (!gipa) return fail("Vulkan is not installed");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "gtx16_test";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance;
    auto create_instance = (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
    if (create_instance(&ici, nullptr, &instance) != VK_SUCCESS)
        return fail("could not start Vulkan (is the layer file next to this program?)");

#define I(name) auto name = (PFN_##name)gipa(instance, #name)
    I(vkDestroyInstance);
    I(vkEnumeratePhysicalDevices);
    I(vkGetPhysicalDeviceProperties);
    I(vkGetPhysicalDeviceQueueFamilyProperties);
    I(vkCreateDevice);
    I(vkGetDeviceProcAddr);

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    if (!n) return fail("no GPU found");
    std::vector<VkPhysicalDevice> gpus(n);
    vkEnumeratePhysicalDevices(instance, &n, gpus.data());
    VkPhysicalDevice gpu = gpus[0];
    for (auto g : gpus) {  // prefer NVIDIA on laptops with two GPUs
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(g, &p);
        std::printf("Found GPU: %s\n", p.deviceName);
        if (p.vendorID == 0x10de) gpu = g;
    }
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(gpu, &p);
    std::printf("Using GPU: %s\n", p.deviceName);

    uint32_t q = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &q, nullptr);
    if (!q) return fail("no queue");
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    if (vkCreateDevice(gpu, &dci, nullptr, &device) != VK_SUCCESS)
        return fail("could not create the device");

    auto vkDestroyDevice = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(device, "vkDestroyDevice");
    auto vkCreateShaderModule =
        (PFN_vkCreateShaderModule)vkGetDeviceProcAddr(device, "vkCreateShaderModule");
    auto vkDestroyShaderModule =
        (PFN_vkDestroyShaderModule)vkGetDeviceProcAddr(device, "vkDestroyShaderModule");

    // Ask through the device: the Windows Vulkan loader may hide our own name at instance level.
    const bool layer_active = vkGetDeviceProcAddr(device, "vkGtx16Stage") != nullptr;
    std::printf("Layer active: %s\n", layer_active ? "yes" : "NO");

    // An empty compute shader, written by hand as SPIR-V words.
    const uint32_t code[] = {
        0x07230203, 0x00010000, 0, 5, 0,
        0x00020011, 1,                             // OpCapability Shader
        0x0003000e, 0, 1,                          // OpMemoryModel Logical GLSL450
        0x0005000f, 5, 1, 0x6e69616d, 0,           // OpEntryPoint GLCompute %1 "main"
        0x00060010, 1, 17, 1, 1, 1,                // OpExecutionMode LocalSize 1 1 1
        0x00020013, 2,                             // %2 = OpTypeVoid
        0x00030021, 3, 2,                          // %3 = OpTypeFunction %2
        0x00050036, 2, 1, 0, 3,                    // %1 = OpFunction
        0x000200f8, 4,                             // OpLabel
        0x000100fd,                                // OpReturn
        0x00010038};                               // OpFunctionEnd
    VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sci.codeSize = sizeof(code);
    sci.pCode = code;
    VkShaderModule shader;
    if (vkCreateShaderModule(device, &sci, nullptr, &shader) != VK_SUCCESS)
        return fail("could not create the test shader");

    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    if (!layer_active) return fail("Vulkan works, but the layer was not loaded");
    std::printf("RESULT: PASS\n");
    return 0;
}
