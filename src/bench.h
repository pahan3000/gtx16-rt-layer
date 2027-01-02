// Speed test, run with GTX16_BENCH=1: a wavy wall in 6 objects, of wide x high squares (two
// triangles each) per object, and 262144 rays. With layers, the wall is placed that many times,
// one behind the other, and rays have to go through see-through triangles to the last one. Included by test.cpp, which has make_input and fail.
#pragma once
#include "bench_driver.h"
#include "bench_shader.h"
#include "leaves_shader.h"
#include "messy_leaves_shader.h"
#include "messy_shader.h"


static int run_bench(VkInstance instance, VkPhysicalDevice gpu, VkDevice device,
                     VkPipelineLayout layout, VkDescriptorSetLayout set_layout, uint32_t family,
                     PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                     uint32_t kWide, uint32_t kHigh, uint32_t layers = 0, bool messy = false) {
    auto memory_props = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
        instance, "vkGetPhysicalDeviceMemoryProperties");
    auto properties =
        (PFN_vkGetPhysicalDeviceProperties)gipa(instance, "vkGetPhysicalDeviceProperties");
#define D(name) auto name = (PFN_##name)gdpa(device, #name)
    D(vkCreateShaderModule); D(vkDestroyShaderModule); D(vkCreateComputePipelines);
    D(vkDestroyPipeline); D(vkDestroyBuffer); D(vkFreeMemory); D(vkCreateDescriptorPool);
    D(vkDestroyDescriptorPool); D(vkAllocateDescriptorSets); D(vkUpdateDescriptorSets);
    D(vkCreateCommandPool); D(vkDestroyCommandPool); D(vkAllocateCommandBuffers);
    D(vkBeginCommandBuffer); D(vkEndCommandBuffer); D(vkCmdBindPipeline);
    D(vkCmdBindDescriptorSets); D(vkCmdDispatch); D(vkCmdPipelineBarrier); D(vkGetDeviceQueue);
    D(vkQueueSubmit); D(vkQueueWaitIdle); D(vkCreateQueryPool); D(vkDestroyQueryPool);
    D(vkCmdResetQueryPool); D(vkCmdWriteTimestamp); D(vkGetQueryPoolResults);
    D(vkCreateAccelerationStructureKHR); D(vkDestroyAccelerationStructureKHR);
    D(vkGetAccelerationStructureBuildSizesKHR); D(vkCmdBuildAccelerationStructuresKHR);
    D(vkGetAccelerationStructureDeviceAddressKHR);
#define OK(call) if ((call) != VK_SUCCESS) return fail("speed test: " #call)
    const uint32_t kObjects = 6, kEach = kWide * kHigh * 2;
    const uint32_t kRays = 512 * 512;
    const uint32_t kPlaced = kObjects * (layers ? layers : 1);

    VkPhysicalDeviceMemoryProperties types;
    memory_props(gpu, &types);
    VkPhysicalDeviceProperties props;
    properties(gpu, &props);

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
    VkDeviceAddress vertex_at, instance_at, unused;
    float *vertex = (float *)input(kObjects * kEach * 36, source, &vertex_at);
    auto *list = (VkAccelerationStructureInstanceKHR *)input(
        kPlaced * sizeof(VkAccelerationStructureInstanceKHR), source, &instance_at);
    float *result = (float *)input(kRays * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &unused);
    const VkBuffer result_buffer = buffers.back();
    if (!vertex || !list || !result) return fail("speed test: could not make the buffers");

    // Each object is one wavy tile of 2/3 x 1; together they fill the square.
    float *out = vertex;
    for (uint32_t o = 0; o < kObjects; o++)
        for (uint32_t y = 0; y < kHigh; y++)
            for (uint32_t x = 0; x < kWide; x++) {
                const int corners[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
                for (const auto &c : corners) {
                    const float u = float(x + c[0]) / kWide, v = float(y + c[1]) / kHigh;
                    *out++ = u * (2.0f / 3.0f);
                    *out++ = v;
                    *out++ = 0.1f * std::sin(u * 12.0f) * std::cos(v * 12.0f);
                }
            }

    // Mix up the order of each object's triangles: games do not give them neatly in rows.
    uint32_t random = 16;
    for (uint32_t o = 0; o < kObjects; o++)
        for (uint32_t i = kEach - 1; i > 0; i--) {
            random = random * 1664525u + 1013904223u;
            const uint32_t j = (random >> 8) % (i + 1);
            float *a = vertex + (o * kEach + i) * 9, *b = vertex + (o * kEach + j) * 9;
            for (int k = 0; k < 9; k++) std::swap(a[k], b[k]);
        }

    VkAccelerationStructureKHR objects[kObjects + 1];
    VkAccelerationStructureGeometryKHR geometry[kObjects + 1];
    VkAccelerationStructureBuildGeometryInfoKHR builds[kObjects + 1];
    VkAccelerationStructureBuildRangeInfoKHR range[kObjects + 1];
    for (uint32_t i = 0; i <= kObjects; i++) {
        const bool top = i == kObjects;
        range[i] = {top ? kPlaced : kEach, 0, 0, 0};
        geometry[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        if (!top) {
            geometry[i].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            auto &mesh = geometry[i].geometry.triangles;
            mesh.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            mesh.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            mesh.vertexData.deviceAddress = vertex_at + i * kEach * 36;
            mesh.vertexStride = 12;
            mesh.maxVertex = kEach * 3 - 1;
            mesh.indexType = VK_INDEX_TYPE_NONE_KHR;
        } else {
            geometry[i].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            auto &in = geometry[i].geometry.instances;
            in.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            in.data.deviceAddress = instance_at;
        }
        builds[i] = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        builds[i].type = top ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                             : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        builds[i].geometryCount = 1;
        builds[i].pGeometries = &geometry[i];
        VkAccelerationStructureBuildSizesInfoKHR sizes{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        vkGetAccelerationStructureBuildSizesKHR(
            device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &builds[i],
            &range[i].primitiveCount, &sizes);
        VkDeviceAddress scratch;
        if (!input(sizes.accelerationStructureSize,
                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, &unused))
            return fail("speed test: could not make the build buffers");
        VkAccelerationStructureCreateInfoKHR create{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        create.buffer = buffers.back();
        create.size = sizes.accelerationStructureSize;
        create.type = builds[i].type;
        OK(vkCreateAccelerationStructureKHR(device, &create, nullptr, &objects[i]));
        if (!input(sizes.buildScratchSize + 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &scratch))
            return fail("speed test: could not make the build buffers");
        builds[i].dstAccelerationStructure = objects[i];
        builds[i].scratchData.deviceAddress = (scratch + 255) & ~VkDeviceAddress(255);
    }
    for (uint32_t i = 0; i < kPlaced; i++) {
        VkAccelerationStructureDeviceAddressInfoKHR where{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        where.accelerationStructure = objects[i % kObjects];
        list[i] = {};
        list[i].transform = {{{1, 0, 0, -1.0f + (i % 3) * (2.0f / 3.0f)},
                              {0, 1, 0, -1.0f + float(i % kObjects / 3)},
                              {0, 0, 1, 0.25f * float(i / kObjects)}}};
        list[i].instanceCustomIndex = i / kObjects + 1 == layers;  // the last wall
        list[i].mask = 0xff;
        list[i].accelerationStructureReference =
            vkGetAccelerationStructureDeviceAddressKHR(device, &where);
    }

    VkShaderModuleCreateInfo code{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    code.codeSize = messy ? (layers ? sizeof(kMessyLeavesShader) : sizeof(kMessyShader))
                          : (layers ? sizeof(kLeavesShader) : sizeof(kBenchShader));
    code.pCode = messy ? (layers ? kMessyLeavesShader : kMessyShader)
                       : (layers ? kLeavesShader : kBenchShader);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.pName = "main";
    info.layout = layout;
    OK(vkCreateShaderModule(device, &code, nullptr, &info.stage.module));
    VkPipeline pipeline;
    OK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline));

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
    VkDescriptorBufferInfo buffer_info{result_buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 1;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer_info;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    // The scene itself too: our search does not need it, the driver's does.
    VkWriteDescriptorSetAccelerationStructureKHR scene_info{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    scene_info.accelerationStructureCount = 1;
    scene_info.pAccelerationStructures = &objects[kObjects];
    VkWriteDescriptorSet scene_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &scene_info};
    scene_write.dstSet = set;
    scene_write.descriptorCount = 1;
    scene_write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(device, 1, &scene_write, 0, nullptr);

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 4;  // around the builds, around the rays
    VkQueryPool times;
    OK(vkCreateQueryPool(device, &qpci, nullptr, &times));
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = family;
    VkCommandPool commands;
    OK(vkCreateCommandPool(device, &cpci, nullptr, &commands));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = commands;
    cbai.commandBufferCount = 2;
    VkCommandBuffer cmd[2];
    OK(vkAllocateCommandBuffers(device, &cbai, cmd));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    auto wait = [&](VkCommandBuffer c) {
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, nullptr, 0,
                             nullptr);
    };
    auto stamp = [&](VkCommandBuffer c, uint32_t n) {
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times, n);
    };

    OK(vkBeginCommandBuffer(cmd[0], &begin));  // the builds
    vkCmdResetQueryPool(cmd[0], times, 0, 4);
    stamp(cmd[0], 0);
    for (uint32_t i = 0; i <= kObjects; i++) {
        const VkAccelerationStructureBuildRangeInfoKHR *ranges = &range[i];
        vkCmdBuildAccelerationStructuresKHR(cmd[0], 1, &builds[i], &ranges);
        wait(cmd[0]);
    }
    stamp(cmd[0], 1);
    OK(vkEndCommandBuffer(cmd[0]));
    OK(vkBeginCommandBuffer(cmd[1], &begin));  // the rays
    wait(cmd[1]);
    vkCmdBindPipeline(cmd[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd[1], VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    stamp(cmd[1], 2);
    vkCmdDispatch(cmd[1], 64, 64, 1);
    wait(cmd[1]);
    stamp(cmd[1], 3);
    OK(vkEndCommandBuffer(cmd[1]));

    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    double best_build = 1e30, best_rays = 1e30;
    uint32_t hits = 0;
    for (int frame = 0; frame < 10; frame++) {
        for (uint32_t i = 0; i < kRays; i++) result[i] = -1.0f;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd[0];
        OK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        OK(vkQueueWaitIdle(queue));
        submit.pCommandBuffers = &cmd[1];
        OK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        OK(vkQueueWaitIdle(queue));
        uint64_t at[4];
        OK(vkGetQueryPoolResults(device, times, 0, 4, sizeof(at), at, 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        const double ms = props.limits.timestampPeriod / 1e6;
        const double build = double(at[1] - at[0]) * ms;
        const double rays = double(at[3] - at[2]) * ms;
        if (build < best_build) best_build = build;
        if (rays < best_rays) best_rays = rays;
        hits = 0;
        for (uint32_t i = 0; i < kRays; i++) hits += result[i] > (layers ? 0.85f + 0.25f * (layers - 1) : 0.0f);
    }
    if (messy) std::printf("Messy rays. ");
    if (layers)
        std::printf("See-through speed test, %u layers (%u triangles, %u rays), build on the graphics card:\n",
                    layers, kPlaced * kEach, kRays);
    else
        std::printf("Speed test (%u triangles, %u rays), build on the graphics card:\n", kObjects * kEach,
                    kRays);
    std::printf("  build: %.2f ms\n  rays:  %.2f ms (%.1f million rays per second)\n", best_build,
                best_rays, kRays / best_rays / 1000.0);
    std::printf("  rays that hit: %u of %u\n", hits, kRays);

    if (!layers) {
        uint32_t driver_hits = 0;
        const double driver = run_driver_rays(device, gpu, layout, set, family, instance, gipa, gdpa,
                                              times, props.limits.timestampPeriod / 1e6, result,
                                              input, driver_hits, messy);
        if (driver > 0) {
            std::printf("  driver's own ray tracing: %.2f ms (%.1f million rays per second, %u hit)\n",
                        driver, kRays / driver / 1000.0, driver_hits);
            std::printf("  our search takes %.1f times as long\n", best_rays / driver);
        } else {
            std::printf("  driver's own ray tracing: not available\n");
        }
    }

    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyQueryPool(device, times, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, info.stage.module, nullptr);
    for (auto object : objects) vkDestroyAccelerationStructureKHR(device, object, nullptr);
    for (size_t i = 0; i < buffers.size(); i++) {
        vkDestroyBuffer(device, buffers[i], nullptr);
        vkFreeMemory(device, memories[i], nullptr);
    }
    // Every ray points at the wall, so nearly all must hit.
    return hits >= kRays - kRays / 1000 ? 0 : fail("speed test: rays missed the wall");
#undef OK
#undef D
}
