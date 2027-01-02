// Small test: start Vulkan, make a device and one tiny shader, check the layer saw it.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "expected.h"
#include "test_address_shader.h"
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

// A buffer the CPU can write, with a GPU address. Freed when the device goes away.
static void *make_input(VkDevice device, PFN_vkGetDeviceProcAddr gdpa,
                        const VkPhysicalDeviceMemoryProperties &types, VkDeviceSize size,
                        VkBufferUsageFlags usage, VkDeviceAddress *address, VkBuffer *buffer,
                        VkDeviceMemory *memory) {
#define D(name) auto name = (PFN_##name)gdpa(device, #name)
    D(vkCreateBuffer); D(vkGetBufferMemoryRequirements); D(vkAllocateMemory);
    D(vkBindBufferMemory); D(vkMapMemory); D(vkGetBufferDeviceAddress);
#undef D
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (vkCreateBuffer(device, &bci, nullptr, buffer) != VK_SUCCESS) return nullptr;
    VkMemoryRequirements need;
    vkGetBufferMemoryRequirements(device, *buffer, &need);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    mai.allocationSize = need.size;
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    while (mai.memoryTypeIndex < types.memoryTypeCount &&
           !((need.memoryTypeBits >> mai.memoryTypeIndex & 1) &&
             (types.memoryTypes[mai.memoryTypeIndex].propertyFlags & wanted) == wanted))
        mai.memoryTypeIndex++;
    void *data = nullptr;
    if (vkAllocateMemory(device, &mai, nullptr, memory) != VK_SUCCESS ||
        vkBindBufferMemory(device, *buffer, *memory, 0) != VK_SUCCESS ||
        vkMapMemory(device, *memory, 0, size, 0, &data) != VK_SUCCESS)
        return nullptr;
    VkBufferDeviceAddressInfo where{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    where.buffer = *buffer;
    *address = vkGetBufferDeviceAddress(device, &where);
    return data;
}

// Runs the 256 rays on the GPU and compares every answer. With `other`, the same scene is
// given in the rarer ways: geometries with their own matrix, and a list of addresses.
// With `two`, there are two scenes (the second is the first, moved), and the shader is told
// which to search by its address.
static int run_rays(VkInstance instance, VkPhysicalDevice gpu, VkDevice device, VkPipeline pipeline,
                    VkPipelineLayout layout, VkDescriptorSetLayout set_layout, uint32_t family,
                    PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa, bool other, bool two) {
    auto memory_props = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
        instance, "vkGetPhysicalDeviceMemoryProperties");
#define D(name) auto name = (PFN_##name)gdpa(device, #name)
    D(vkCreateBuffer); D(vkDestroyBuffer); D(vkGetBufferMemoryRequirements); D(vkAllocateMemory);
    D(vkFreeMemory); D(vkBindBufferMemory); D(vkMapMemory); D(vkCreateDescriptorPool);
    D(vkDestroyDescriptorPool); D(vkAllocateDescriptorSets); D(vkUpdateDescriptorSets);
    D(vkCreateCommandPool); D(vkDestroyCommandPool); D(vkAllocateCommandBuffers);
    D(vkBeginCommandBuffer); D(vkEndCommandBuffer); D(vkCmdBindPipeline);
    D(vkCmdBindDescriptorSets); D(vkCmdDispatch); D(vkCmdPipelineBarrier); D(vkGetDeviceQueue);
    D(vkQueueSubmit); D(vkQueueWaitIdle); D(vkCmdPushConstants);
#define OK(call) if ((call) != VK_SUCCESS) return fail("BVH test: " #call)

    const VkDeviceSize size = 3072 * 4 * sizeof(float);  // twelve results per ray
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
    for (int i = 0; i < 3072 * 4; i++) data[i] = -1.0f;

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
    // Give the triangles to Vulkan like a program does: two objects, each placed in the scene.
    D(vkCreateAccelerationStructureKHR); D(vkDestroyAccelerationStructureKHR);
    D(vkGetAccelerationStructureBuildSizesKHR); D(vkCmdBuildAccelerationStructuresKHR);
    D(vkGetAccelerationStructureDeviceAddressKHR); D(vkUnmapMemory);
    const uint32_t triangles = sizeof(kScene) / sizeof(kScene[0]),
                   half = triangles / 2,
                   cut = 40;  // triangles in the first geometry of object 2
    std::vector<VkBuffer> buffers;
    std::vector<VkDeviceMemory> memories;
    auto input = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, VkDeviceAddress *at) {
        VkBuffer b = VK_NULL_HANDLE;
        VkDeviceMemory m = VK_NULL_HANDLE;
        void *p = make_input(device, gdpa, types, bytes, usage, at, &b, &m);
        buffers.push_back(b);
        memories.push_back(m);
        return p;
    };
    const VkBufferUsageFlags source =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    VkDeviceAddress vertex_at, index_at, instance_at, unused;
    const uint32_t kListed = 20000;  // two real objects; the rest are switched off, as in a game
    float *vertex = (float *)input(triangles * 9 * 4, source, &vertex_at);
    uint32_t *index = (uint32_t *)input(triangles * 3 * 4, source, &index_at);
    auto *object_list = (VkAccelerationStructureInstanceKHR *)input(
        kListed * sizeof(VkAccelerationStructureInstanceKHR), source, &instance_at);
    if (!vertex || !index || !object_list) return fail("BVH test: could not make the input buffers");
    for (uint32_t i = 0; i < triangles * 3; i++) {
        const float *p = kScene[i / 3] + (i % 3) * 3;
        const uint32_t n = i < half * 3 ? half * 3 : (triangles - half) * 3;
        const uint32_t base = i < half * 3 ? 0 : half * 3;
        const uint32_t slot = base + n - 1 - (i - base);  // backwards, so the indices matter
        const float x = -p[0], y = p[1];                  // where it must end up
        const bool first = i < half * 3;
        vertex[slot * 3] = first ? p[0] : y - 0.25f;  // undo the object's own placement
        vertex[slot * 3 + 1] = first ? p[1] : 0.5f - x;
        vertex[slot * 3 + 2] = p[2];
        index[i] = slot - base;
        // Stored so that the geometry's own matrix (below) brings it back.
        float *v = vertex + slot * 3;
        if (other && first) {  // mirrored and moved
            v[0] -= 0.5f;
            v[1] = 0.25f - v[1];
            v[2] += 0.5f;
        } else if (other && i / 3 >= half + cut) {  // twice as large and moved
            v[0] = (v[0] - 1.0f) / 2.0f;
            v[1] = (v[1] + 1.0f) / 2.0f;
            v[2] /= 2.0f;
        }
    }
    const VkTransformMatrixKHR own_matrix[2] = {
        {{{1, 0, 0, 0.5f}, {0, -1, 0, 0.25f}, {0, 0, 1, -0.5f}}},
        {{{2, 0, 0, 1}, {0, 2, 0, -1}, {0, 0, 2, 0}}}};
    VkDeviceAddress matrix_at = 0, pointer_at = 0;
    if (other) {
        void *matrices = input(sizeof(own_matrix), source, &matrix_at);
        uint64_t *pointers = (uint64_t *)input(16 + kListed * 8, source, &pointer_at);
        if (!matrices || !pointers) return fail("BVH test: could not make the input buffers");
        std::memcpy(matrices, own_matrix, sizeof(own_matrix));
        // The records lie backwards, so following the addresses matters.
        for (uint32_t i = 0; i < kListed; i++)
            pointers[2 + i] = instance_at + (kListed - 1 - i) * sizeof(*object_list);
    }
    auto record = [&](uint32_t i) -> VkAccelerationStructureInstanceKHR & {
        return object_list[other ? kListed - 1 - i : i];
    };
    vkUnmapMemory(device, memories[1]);  // the layer must cope with unmapped memory too

    VkAccelerationStructureKHR objects[3];  // two objects, then the scene
    VkAccelerationStructureGeometryKHR geometry[4];  // object 2 has two
    VkAccelerationStructureBuildGeometryInfoKHR builds[3];
    VkAccelerationStructureBuildRangeInfoKHR range[4] = {
        {half, 0, 0, 0}, {cut, 0, 0, 0}, {triangles - half - cut, cut * 12, 0, 0}, {kListed, 0, 0, 0}};
    if (other) {
        range[2].transformOffset = sizeof(own_matrix[0]);
        range[3].primitiveOffset = 16;
    }
    const int object_of[4] = {0, 1, 1, 2};
    for (int g = 0; g < 4; g++) {
        const int i = object_of[g];
        geometry[g] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        if (i < 2) {
            geometry[g].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            auto &mesh = geometry[g].geometry.triangles;
            mesh.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            mesh.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            mesh.vertexData.deviceAddress = vertex_at + i * half * 36;
            mesh.vertexStride = 12;
            mesh.maxVertex = (i ? triangles - half : half) * 3 - 1;
            mesh.indexType = VK_INDEX_TYPE_UINT32;
            mesh.indexData.deviceAddress = index_at + i * half * 12;
            if (other && g != 1) mesh.transformData.deviceAddress = matrix_at;  // not geometry 1
        } else {
            geometry[g].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            auto &list = geometry[g].geometry.instances;
            list.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            list.data.deviceAddress = other ? pointer_at : instance_at;
            list.arrayOfPointers = other;
        }
    }
    geometry[2].flags = VK_GEOMETRY_OPAQUE_BIT_KHR;  // the second part of object 2 is solid
    const int first_geometry[3] = {0, 1, 3};
    for (int i = 0; i < 3; i++) {
        builds[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        builds[i].type = i < 2 ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
                               : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        builds[i].geometryCount = i == 1 ? 2 : 1;
        builds[i].pGeometries = &geometry[first_geometry[i]];
        uint32_t most[2] = {range[first_geometry[i]].primitiveCount, i == 1 ? range[2].primitiveCount : 0};
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(
            device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &builds[i],
            most, &sizes);
        VkDeviceAddress scratch_at;
        if (!input(sizes.accelerationStructureSize,
                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, &unused))
            return fail("BVH test: could not make the build buffers");
        VkAccelerationStructureCreateInfoKHR aci{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        aci.buffer = buffers.back();
        aci.size = sizes.accelerationStructureSize;
        aci.type = builds[i].type;
        OK(vkCreateAccelerationStructureKHR(device, &aci, nullptr, &objects[i]));
        if (!input(sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scratch_at))
            return fail("BVH test: could not make the build buffers");
        builds[i].dstAccelerationStructure = objects[i];
        builds[i].scratchData.deviceAddress = (scratch_at + 255) & ~VkDeviceAddress(255);
    }
    std::memset(object_list, 0, kListed * sizeof(*object_list));
    // Object 1 is mirrored. Object 2 is turned a quarter and moved.
    const VkTransformMatrixKHR place[2] = {{{{-1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}},
                                           {{{0, -1, 0, 0.5f}, {1, 0, 0, 0.25f}, {0, 0, 1, 0}}}};
    for (int i = 0; i < 2; i++) {
        VkAccelerationStructureDeviceAddressInfoKHR where{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        where.accelerationStructure = objects[i];
        record(i) = {};
        record(i).transform = place[i];
        record(i).mask = 0xff;
        record(i).instanceCustomIndex = 100 + i * 7;  // numbers the rays must report
        record(i).instanceShaderBindingTableRecordOffset = 5 + i;
        record(i).accelerationStructureReference =
            vkGetAccelerationStructureDeviceAddressKHR(device, &where);
    }
    VkMemoryBarrier built{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    built.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    built.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    OK(vkBeginCommandBuffer(cmd, &begin));
    {  // bound first, so the layer has to put it back after its build
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }
    for (int i = 0; i < 3; i++) {
        const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range[first_geometry[i]];
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &builds[i], &ranges);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &built, 0, nullptr, 0, nullptr);
    }
    // The second scene: the same objects, all moved. Built last, so finding the first one
    // shows that the address is followed.
    const float moved[3] = {0.1f, -0.2f, 0.3f};
    VkAccelerationStructureKHR second = VK_NULL_HANDLE;
    VkDeviceAddress scene_at[2] = {0, 0};
    VkCommandBuffer trace[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (two) {
        VkDeviceAddress list_at, scratch_at;
        auto *list = (VkAccelerationStructureInstanceKHR *)input(2 * sizeof(*object_list), source,
                                                                 &list_at);
        if (!list) return fail("BVH test: could not make the input buffers");
        for (int i = 0; i < 2; i++) {
            list[i] = record(i);
            for (int k = 0; k < 3; k++) list[i].transform.matrix[k][3] += moved[k];
        }
        VkAccelerationStructureGeometryKHR its = geometry[3];
        its.geometry.instances.data.deviceAddress = list_at;
        VkAccelerationStructureBuildGeometryInfoKHR build = builds[2];
        build.pGeometries = &its;
        const VkAccelerationStructureBuildRangeInfoKHR its_range{2, 0, 0, 0}, *ranges = &its_range;
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &build, &its_range.primitiveCount, &sizes);
        if (!input(sizes.accelerationStructureSize,
                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, &unused))
            return fail("BVH test: could not make the build buffers");
        VkAccelerationStructureCreateInfoKHR aci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        aci.buffer = buffers.back();
        aci.size = sizes.accelerationStructureSize;
        aci.type = build.type;
        OK(vkCreateAccelerationStructureKHR(device, &aci, nullptr, &second));
        if (!input(sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scratch_at))
            return fail("BVH test: could not make the build buffers");
        build.dstAccelerationStructure = second;
        build.scratchData.deviceAddress = (scratch_at + 255) & ~VkDeviceAddress(255);
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &ranges);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &built, 0, nullptr, 0, nullptr);
        for (int i = 0; i < 2; i++) {
            VkAccelerationStructureDeviceAddressInfoKHR where{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            where.accelerationStructure = i ? second : objects[2];
            scene_at[i] = vkGetAccelerationStructureDeviceAddressKHR(device, &where);
        }
    } else {
        vkCmdDispatch(cmd, 4, 1, 1);
    }
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
    OK(vkEndCommandBuffer(cmd));
    for (int i = 0; two && i < 2; i++) {  // one command buffer to search each scene
        OK(vkAllocateCommandBuffers(device, &cbai, &trace[i]));
        OK(vkBeginCommandBuffer(trace[i], &begin));
        vkCmdBindPipeline(trace[i], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(trace[i], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(trace[i], layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &scene_at[i]);
        vkCmdDispatch(trace[i], 4, 1, 1);
        vkCmdPipelineBarrier(trace[i], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        OK(vkEndCommandBuffer(trace[i]));
    }
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    // Run twice. The second time every object has moved, as in the next frame of a game.
    int wrong = 0;
    for (int frame = 0; frame < 2; frame++) {
        const float shift[3] = {0.1f * frame, -0.2f * frame, 0.3f * frame};
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 3; k++)
                record(i).transform.matrix[k][3] = place[i].matrix[k][3] + shift[k];
        if (!two || !frame) {
            OK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
            OK(vkQueueWaitIdle(queue));
        }
        if (two) {
            VkSubmitInfo search = submit;
            search.pCommandBuffers = &trace[frame];
            OK(vkQueueSubmit(queue, 1, &search, VK_NULL_HANDLE));
            OK(vkQueueWaitIdle(queue));
        }
        int right = 0, hits = 0, named = 0, sided = 0, placed = 0, through = 0, culled = 0;
        for (int i = 0; i < 256; i++) {
            float t, u, v;
            int which = 0;
            float det = 0;
            const bool hit = expected(i, shift, &t, &u, &v, &which, &det);
            // Which object, geometry and triangle the program would call this one.
            float want[5] = {0, 0, 0, 0, 0};
            if (hit) {
                const int object = which >= (int)half;
                int triangle = which - object * (int)half;
                const int part = object && triangle >= (int)cut;
                if (part) triangle -= cut;
                want[0] = (float)triangle;
                want[1] = (float)object;
                want[2] = 100.0f + object * 7;
                want[3] = 5.0f + object;
                want[4] = (float)part;
            }
            const float *ids = data + (256 + i) * 4;
            named += !std::memcmp(ids, want, 16) && data[(512 + i) * 4] == want[4];
            // The front side is judged in the object's own space, so mirroring counts.
            const bool front = hit && (which >= (int)half ? det : -det) > 0;
            sided += data[(512 + i) * 4 + 1] == (front ? 1.0f : 0.0f);
            // The matrix must be the object's, and the matrix back must undo it.
            const float *to_world = data + (768 + i * 6) * 4, *back = to_world + 12;
            bool same = true;
            for (int r = 0; r < 3; r++)
                for (int k = 0; k < 4; k++) {
                    const float own = hit ? record(which >= (int)half).transform.matrix[r][k] : 0;
                    same &= std::fabs(to_world[r * 4 + k] - own) < 0.001f;
                    float round = k == 3 ? back[r * 4 + 3] : 0;
                    for (int j = 0; j < 3; j++) round += back[r * 4 + j] * to_world[j * 4 + k];
                    same &= std::fabs(round - (hit && r == k ? 1.0f : 0.0f)) < 0.001f;
                }
            placed += same;
            {
                // See-through: solid triangles and every third other one stop the ray.
                float st = 0, su = 0, sv = 0, sdet = 0;
                int stop = 0;
                const bool found = expected(i, shift, &st, &su, &sv, &stop, &sdet, [&](int n, double) {
                    const int object = n >= (int)half;
                    const int triangle = n - object * (int)half;
                    if (object && triangle >= (int)cut) return true;
                    return triangle % 3 == 0;
                });
                const float *got = data + (2304 + i * 2) * 4;
                float wanted[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (found) {
                    const int object = stop >= (int)half;
                    int triangle = stop - object * (int)half;
                    const int part = object && triangle >= (int)cut;
                    if (part) triangle -= cut;
                    const float all[8] = {st, su, sv, 1, (float)triangle, (float)object, (float)part,
                                          (object ? sdet : -sdet) > 0 ? 1.0f : 0.0f};
                    std::memcpy(wanted, all, sizeof(all));
                }
                bool same = true;
                for (int k = 0; k < 8; k++) same &= std::fabs(got[k] - wanted[k]) < 0.001f;
                through += same;
                // Back sides ignored.
                float ct = 0;
                if (!expected(i, shift, &ct, &su, &sv, &stop, nullptr, [&](int n, double d) {
                        return (n >= (int)half ? d : -d) > 0;
                    }))
                    ct = 0;
                culled += std::fabs(data[(2816 + i) * 4] - ct) < 0.001f;
            }
            const float *r = data + i * 4;
            if (!hit) t = u = v = 0;
            right += r[3] == (hit ? 1.0f : 0.0f) && std::fabs(r[0] - t) < 0.001f &&
                     std::fabs(r[1] - u) < 0.001f && std::fabs(r[2] - v) < 0.001f;
            hits += r[3] == 1.0f;
        }
        std::printf("BVH test %s%s: %d of 256 rays correct (%d hit)\n",
                    two ? (frame ? "of the second scene" : "of the first scene")
                        : frame ? "after moving" : "with 2 objects",
                    other ? ", own matrices and address list" : "", right, hits);
        std::printf("  names the right triangle and object: %d of 256\n", named);
        std::printf("  right side of the triangle: %d of 256, object's position and rotation: %d of 256\n",
                    sided, placed);
        std::printf("  through see-through triangles: %d of 256, back sides ignored: %d of 256\n",
                    through, culled);
        wrong += 1536 - right - named - sided - placed - through - culled;
    }

    vkDestroyCommandPool(device, commands, nullptr);
    for (auto object : objects) vkDestroyAccelerationStructureKHR(device, object, nullptr);
    if (second) vkDestroyAccelerationStructureKHR(device, second, nullptr);
    for (size_t i = 0; i < buffers.size(); i++) {
        vkDestroyBuffer(device, buffers[i], nullptr);
        vkFreeMemory(device, memories[i], nullptr);
    }
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    return wrong == 0 ? 0 : fail("the traced rays are wrong");
#undef OK
#undef D
}

#include "bench.h"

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
            {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
             VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
             VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR}};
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
            (run_rays(instance, gpu, device, pipeline, layout, set, qci.queueFamilyIndex, gipa,
                      vkGetDeviceProcAddr, false, false) ||
             run_rays(instance, gpu, device, pipeline, layout, set, qci.queueFamilyIndex, gipa,
                      vkGetDeviceProcAddr, true, false)))
            return 1;
        if (vkGetDeviceProcAddr(device, "vkGtx16Triangle")) {  // two scenes at once
            const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
            layout_info.pushConstantRangeCount = 1;
            layout_info.pPushConstantRanges = &range;
            VkPipelineLayout two_layout;
            VkShaderModule two_shader;
            VkPipeline two_pipeline;
            sci.codeSize = sizeof(kAddressShader);
            sci.pCode = kAddressShader;
            if (vkCreatePipelineLayout(device, &layout_info, nullptr, &two_layout) != VK_SUCCESS ||
                vkCreateShaderModule(device, &sci, nullptr, &two_shader) != VK_SUCCESS)
                return fail("could not create the two scenes shader");
            VkComputePipelineCreateInfo info = pci;
            info.stage.module = two_shader;
            info.layout = two_layout;
            if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &two_pipeline) !=
                VK_SUCCESS)
                return fail("the driver rejected the two scenes shader");
            if (run_rays(instance, gpu, device, two_pipeline, two_layout, set, qci.queueFamilyIndex,
                         gipa, vkGetDeviceProcAddr, false, true))
                return 1;
            vkDestroyPipeline(device, two_pipeline, nullptr);
            vkDestroyShaderModule(device, two_shader, nullptr);
            vkDestroyPipelineLayout(device, two_layout, nullptr);
        }
        const char *bench = std::getenv("GTX16_BENCH");
        const char *unsorted = std::getenv("GTX16_NO_SORT");
        if (bench && *bench == '1' && vkGetDeviceProcAddr(device, "vkGtx16Triangle")) {
            // 60000 triangles, then about a million. Without sorting, rays through a million
            // take so long that Windows would reset the graphics card, so that one is left out.
            const uint32_t sizes[2][2] = {{50, 100}, {296, 295}};
            const int count = unsorted && *unsorted == '1' ? 1 : 2;
            for (int i = 0; i < count; i++)
                if (run_bench(instance, gpu, device, layout, set, qci.queueFamilyIndex, gipa,
                              vkGetDeviceProcAddr, sizes[i][0], sizes[i][1]))
                    return 1;
            // See-through walls, one behind the other.
            for (uint32_t layers : {1, 4, 16})
                if (count == 2 && run_bench(instance, gpu, device, layout, set, qci.queueFamilyIndex,
                                            gipa, vkGetDeviceProcAddr, 50, 100, layers))
                    return 1;
            // The same again with rays that do not run side by side.
            for (int i = 0; i < count; i++)
                if (run_bench(instance, gpu, device, layout, set, qci.queueFamilyIndex, gipa,
                              vkGetDeviceProcAddr, sizes[i][0], sizes[i][1], 0, true))
                    return 1;
            for (uint32_t layers : {1, 4, 16})
                if (count == 2 && run_bench(instance, gpu, device, layout, set, qci.queueFamilyIndex,
                                            gipa, vkGetDeviceProcAddr, 50, 100, layers, true))
                    return 1;
        }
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
