// The address of our scene buffer is written into every rewritten shader. If it changes, the
// driver cannot reuse what it compiled in an earlier run, so ask for the same one again.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vulkan/vulkan.h>

inline bool g_stable = false;  // the device has bufferDeviceAddressCaptureReplay turned on

struct Stable {
    uint64_t buffer = 0, memory = 0;  // last run's, or 0. Some drivers always give 0 for buffer
    uint64_t address = 0;           // last run's device address
    std::string file;

    explicit Stable(const char *name) {
        const char *dir = std::getenv("LOCALAPPDATA");
        if (!dir) dir = std::getenv("TMPDIR");
        file = std::string(dir ? dir : ".") + "/gtx16_address_" + name + ".txt";
        if (!g_stable) return;
        if (FILE *f = std::fopen(file.c_str(), "r")) {
            unsigned long long b = 0, m = 0, a = 0;
            const int got = std::fscanf(f, "%llx %llx %llx", &b, &m, &a);
            if (got >= 2) buffer = b, memory = m;
            if (got == 3) address = a;
            std::fclose(f);
        }
    }

    VkResult create(PFN_vkCreateBuffer call, VkDevice device, VkBufferCreateInfo info, VkBuffer *out) {
        if (!g_stable) return call(device, &info, nullptr, out);
        info.flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        VkBufferOpaqueCaptureAddressCreateInfo at{VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO,
                                                  info.pNext, buffer};
        info.pNext = &at;
        VkResult result = call(device, &info, nullptr, out);
        if (result != VK_SUCCESS && buffer) {  // taken by something else: any address then
            at.opaqueCaptureAddress = buffer = memory = 0;
            result = call(device, &info, nullptr, out);
        }
        return result;
    }

    // flags: the structure chained to allocate, which asks for a device address.
    VkResult allocate(PFN_vkAllocateMemory call, VkDevice device, VkMemoryAllocateInfo info,
                      VkMemoryAllocateFlagsInfo flags, VkDeviceMemory *out) {
        VkMemoryOpaqueCaptureAddressAllocateInfo at{
            VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO, nullptr, memory};
        if (g_stable) {
            flags.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
            flags.pNext = &at;
        }
        info.pNext = &flags;
        VkResult result = call(device, &info, nullptr, out);
        if (result != VK_SUCCESS && at.opaqueCaptureAddress) {
            at.opaqueCaptureAddress = 0;
            result = call(device, &info, nullptr, out);
        }
        return result;
    }

    // After binding: keeps the addresses for the next run and says if they were reused.
    template <class Log>
    void save(PFN_vkGetDeviceProcAddr gdpa, VkDevice device, VkBuffer b, VkDeviceMemory m, Log log) {
        if (!g_stable) {
            log("shader address: cannot be kept, shaders are built again every run");
            return;
        }
        auto of_buffer = (PFN_vkGetBufferOpaqueCaptureAddress)gdpa(device, "vkGetBufferOpaqueCaptureAddress");
        if (!of_buffer)
            of_buffer = (PFN_vkGetBufferOpaqueCaptureAddress)gdpa(device, "vkGetBufferOpaqueCaptureAddressKHR");
        auto of_memory = (PFN_vkGetDeviceMemoryOpaqueCaptureAddress)gdpa(
            device, "vkGetDeviceMemoryOpaqueCaptureAddress");
        if (!of_memory)
            of_memory = (PFN_vkGetDeviceMemoryOpaqueCaptureAddress)gdpa(
                device, "vkGetDeviceMemoryOpaqueCaptureAddressKHR");
        auto real = (PFN_vkGetBufferDeviceAddress)gdpa(device, "vkGetBufferDeviceAddress");
        if (!real) real = (PFN_vkGetBufferDeviceAddress)gdpa(device, "vkGetBufferDeviceAddressKHR");
        if (!of_buffer || !of_memory || !real) return;
        const VkBufferDeviceAddressInfo one{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
        const VkDeviceMemoryOpaqueCaptureAddressInfo two{
            VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, m};
        const unsigned long long now = of_buffer(device, &one), mem = of_memory(device, &two);
        const unsigned long long at = real(device, &one);
        log("shader address: %llx, %s", at, !address ? "nothing saved to compare with"
                                           : at == address ? "same as last run" : "CHANGED");
        if (FILE *f = std::fopen(file.c_str(), "w")) {
            std::fprintf(f, "%llx %llx %llx\n", now, mem, at);
            std::fclose(f);
        }
    }
};
