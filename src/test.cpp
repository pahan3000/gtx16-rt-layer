// Small test: start Vulkan, make a device and one tiny shader, check the layer saw it.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "scene.h"
#include "test_shader.h"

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

// The right answer for ray number i, worked out here on the CPU by testing every triangle.
// Ray i starts at (x,y,-1) and goes forward.
static bool expected(int i, float *t, float *u, float *v) {
    const double o[3] = {(i % 16 + 0.37f) / 8.0f - 1.0f, (i / 16 + 0.53f) / 8.0f - 1.0f, -1.0};
    bool hit = false;
    double best = 100.0;
    for (const auto &tri : kScene) {
        const double ax = tri[0], ay = tri[1], az = tri[2];
        const double e1x = tri[3] - ax, e1y = tri[4] - ay, e1z = tri[5] - az;
        const double e2x = tri[6] - ax, e2y = tri[7] - ay, e2z = tri[8] - az;
        const double det = e1y * e2x - e1x * e2y;
        if (std::fabs(det) < 1e-12) continue;
        const double sx = o[0] - ax, sy = o[1] - ay, sz = o[2] - az;
        const double bu = (sy * e2x - sx * e2y) / det;
        const double qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const double bv = qz / det;
        const double d = (e2x * qx + e2y * qy + e2z * qz) / det;
        if (bu < 0 || bv < 0 || bu + bv > 1 || d < 0.001 || d > best) continue;
        best = d;
        *t = (float)d;
        *u = (float)bu;
        *v = (float)bv;
        hit = true;
    }
    return hit;
}

// Runs the 256 rays on the GPU and compares every answer.
static int run_rays(VkInstance instance, VkPhysicalDevice gpu, VkDevice device, VkPipeline pipeline,
                    VkPipelineLayout layout, VkDescriptorSetLayout set_layout, uint32_t family,
                    PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa) {
    auto memory_props = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
        instance, "vkGetPhysicalDeviceMemoryProperties");
#define D(name) auto name = (PFN_##name)gdpa(device, #name)
    D(vkCreateBuffer); D(vkDestroyBuffer); D(vkGetBufferMemoryRequirements); D(vkAllocateMemory);
    D(vkFreeMemory); D(vkBindBufferMemory); D(vkMapMemory); D(vkCreateDescriptorPool);
    D(vkDestroyDescriptorPool); D(vkAllocateDescriptorSets); D(vkUpdateDescriptorSets);
    D(vkCreateCommandPool); D(vkDestroyCommandPool); D(vkAllocateCommandBuffers);
    D(vkBeginCommandBuffer); D(vkEndCommandBuffer); D(vkCmdBindPipeline);
    D(vkCmdBindDescriptorSets); D(vkCmdDispatch); D(vkCmdPipelineBarrier); D(vkGetDeviceQueue);
    D(vkQueueSubmit); D(vkQueueWaitIdle);
#define OK(call) if ((call) != VK_SUCCESS) return fail("BVH test: " #call)

    const VkDeviceSize size = 256 * 4 * sizeof(float);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buffer;
    OK(vkCreateBuffer(device, &bci, nullptr, &buffer));
    VkMemoryRequirements need;
    vkGetBufferMemoryRequirements(device, buffer, &need);
    VkPhysicalDeviceMemoryProperties types;
    memory_props(gpu, &types);
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = need.size;
    while (mai.memoryTypeIndex < types.memoryTypeCount &&
           !((need.memoryTypeBits >> mai.memoryTypeIndex & 1) &&
             (types.memoryTypes[mai.memoryTypeIndex].propertyFlags & wanted) == wanted))
        mai.memoryTypeIndex++;
    VkDeviceMemory memory;
    OK(vkAllocateMemory(device, &mai, nullptr, &memory));
    OK(vkBindBufferMemory(device, buffer, memory, 0));
    float *data = nullptr;
    OK(vkMapMemory(device, memory, 0, size, 0, (void **)&data));
    for (int i = 0; i < 1024; i++) data[i] = -1.0f;

    VkDescriptorPoolSize pool_size[2] = {{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
                                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = pool_size;
    VkDescriptorPool pool;
    OK(vkCreateDescriptorPool(device, &dpci, nullptr, &pool));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &set_layout;
    VkDescriptorSet set;
    OK(vkAllocateDescriptorSets(device, &dsai, &set));
    VkDescriptorBufferInfo info{buffer, 0, size};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 1;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = family;
    VkCommandPool commands;
    OK(vkCreateCommandPool(device, &cpci, nullptr, &commands));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = commands;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    OK(vkAllocateCommandBuffers(device, &cbai, &cmd));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    OK(vkBeginCommandBuffer(cmd, &begin));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cmd, 4, 1, 1);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    OK(vkEndCommandBuffer(cmd));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    OK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    OK(vkQueueWaitIdle(queue));

    int right = 0, hits = 0;
    for (int i = 0; i < 256; i++) {
        float t, u, v;
        const bool hit = expected(i, &t, &u, &v);
        const float *r = data + i * 4;
        if (!hit) t = u = v = 0;
        right += r[3] == (hit ? 1.0f : 0.0f) && std::fabs(r[0] - t) < 0.001f &&
                 std::fabs(r[1] - u) < 0.001f && std::fabs(r[2] - v) < 0.001f;
        hits += r[3] == 1.0f;
    }
    std::printf("BVH test: %d of 256 rays correct (%d hit)\n", right, hits);

    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    return right == 256 ? 0 : fail("the traced rays are wrong");
#undef OK
#undef D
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
    // Ask for ray query if it is offered (our layer offers it on GTX 16 cards).
    auto vkEnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)gipa(
        instance, "vkEnumerateDeviceExtensionProperties");
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(gpu, nullptr, &count, exts.data());
    bool ray_query = false;
    for (const auto &e : exts) ray_query |= !std::strcmp(e.extensionName, "VK_KHR_ray_query");
    std::printf("Ray query offered: %s\n", ray_query ? "yes" : "NO");

    const char *names[] = {"VK_KHR_acceleration_structure", "VK_KHR_ray_tracing_pipeline",
                           "VK_KHR_deferred_host_operations", "VK_KHR_ray_query"};
    VkPhysicalDeviceRayQueryFeaturesKHR rq{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rq.rayQuery = VK_TRUE;
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR, &rq};
    rt.rayTracingPipeline = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &rt};
    as.accelerationStructure = VK_TRUE;
    VkPhysicalDeviceBufferDeviceAddressFeatures address{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &as};
    address.bufferDeviceAddress = VK_TRUE;
    if (ray_query) {
        dci.pNext = &address;
        dci.enabledExtensionCount = 4;
        dci.ppEnabledExtensionNames = names;
    }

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

    // A shader that uses ray query must still be accepted by the driver.
    if (ray_query) {
#define D(name) auto name = (PFN_##name)vkGetDeviceProcAddr(device, #name)
        D(vkCreateDescriptorSetLayout);
        D(vkDestroyDescriptorSetLayout);
        D(vkCreatePipelineLayout);
        D(vkDestroyPipelineLayout);
        D(vkCreateComputePipelines);
        D(vkDestroyPipeline);
        VkDescriptorSetLayoutBinding binding[2] = {
            {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT}};
        VkDescriptorSetLayoutCreateInfo set_info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_info.bindingCount = 2;
        set_info.pBindings = binding;
        VkDescriptorSetLayout set;
        if (vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set) != VK_SUCCESS)
            return fail("could not create the set layout");
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set;
        VkPipelineLayout layout;
        if (vkCreatePipelineLayout(device, &layout_info, nullptr, &layout) != VK_SUCCESS)
            return fail("could not create the pipeline layout");
        sci.codeSize = sizeof(kRayQueryShader);
        sci.pCode = kRayQueryShader;
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.pName = "main";
        pci.layout = layout;
        if (vkCreateShaderModule(device, &sci, nullptr, &pci.stage.module) != VK_SUCCESS)
            return fail("could not create the ray query shader");
        VkPipeline pipeline;
        if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline) !=
            VK_SUCCESS)
            return fail("the driver rejected the ray query shader");
        std::printf("Ray query shader accepted: yes\n");
        if (vkGetDeviceProcAddr(device, "vkGtx16Triangle") &&
            run_rays(instance, gpu, device, pipeline, layout, set, qci.queueFamilyIndex, gipa,
                     vkGetDeviceProcAddr))
            return 1;
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyShaderModule(device, pci.stage.module, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, set, nullptr);
    }
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    if (!layer_active) return fail("Vulkan works, but the layer was not loaded");
    std::printf("RESULT: PASS\n");
    return 0;
}
