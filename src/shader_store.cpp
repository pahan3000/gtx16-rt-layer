#include "shader_store.h"

#ifdef VK_KHR_pipeline_binary
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace {
const uint32_t kMagic = 0x31425847, kMost = 64;  // "GXB1"; binaries in one pipeline
const uint64_t kBiggest = 64ull << 20;

struct Saved {
    VkPipelineBinaryKeyKHR key;
    std::vector<char> bytes;
};

bool same(const VkPipelineBinaryKeyKHR &a, const VkPipelineBinaryKeyKHR &b) {
    return a.keySize == b.keySize && a.keySize <= sizeof(a.key) && !std::memcmp(a.key, b.key, a.keySize);
}

bool read(const std::string &file, const VkPipelineBinaryKeyKHR &driver, std::vector<Saved> &all) {
    FILE *f = std::fopen(file.c_str(), "rb");
    if (!f) return false;
    auto get = [f](void *to, size_t n) { return std::fread(to, 1, n, f) == n; };
    uint32_t magic = 0, count = 0;
    VkPipelineBinaryKeyKHR made_by{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    bool ok = get(&magic, 4) && magic == kMagic && get(&made_by.keySize, 4) && get(made_by.key, sizeof(made_by.key)) &&
              same(made_by, driver) && get(&count, 4) && count && count <= kMost;
    for (uint32_t i = 0; ok && i < count; i++) {
        Saved one{{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR}, {}};
        uint64_t size = 0;
        ok = get(&one.key.keySize, 4) && get(one.key.key, sizeof(one.key.key)) && get(&size, 8) && size && size <= kBiggest;
        if (ok) {
            one.bytes.resize(size_t(size));
            ok = get(one.bytes.data(), one.bytes.size());
        }
        if (ok) all.push_back(std::move(one));
    }
    std::fclose(f);
    return ok;
}

// Written beside the final name first: the game is often force closed.
void write(const std::string &file, const VkPipelineBinaryKeyKHR &driver, const std::vector<Saved> &all) {
    const std::string next = file + ".new";
    FILE *f = std::fopen(next.c_str(), "wb");
    if (!f) return;
    bool ok = true;
    auto put = [f, &ok](const void *from, size_t n) { ok &= std::fwrite(from, 1, n, f) == n; };
    const uint32_t count = uint32_t(all.size());
    put(&kMagic, 4), put(&driver.keySize, 4), put(driver.key, sizeof(driver.key)), put(&count, 4);
    for (const Saved &one : all) {
        const uint64_t size = one.bytes.size();
        put(&one.key.keySize, 4), put(one.key.key, sizeof(one.key.key)), put(&size, 8);
        put(one.bytes.data(), one.bytes.size());
    }
    ok &= std::fclose(f) == 0;
    std::remove(file.c_str());
    if (!ok || std::rename(next.c_str(), file.c_str())) std::remove(next.c_str());
}
}  // namespace

bool store_open(ShaderStore &s, VkDevice device, PFN_vkGetDeviceProcAddr gdpa, const std::string &folder) {
    s.device = device;
    s.folder = folder;
#define LOAD(field, n) s.field = (PFN_vk##n)gdpa(device, "vk" #n)
    LOAD(key, GetPipelineKeyKHR);
    LOAD(create, CreatePipelineBinariesKHR);
    LOAD(data, GetPipelineBinaryDataKHR);
    LOAD(destroy, DestroyPipelineBinaryKHR);
    LOAD(release, ReleaseCapturedPipelineDataKHR);
    LOAD(pipelines, CreateRayTracingPipelinesKHR);
#undef LOAD
    s.driver = {VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
    const bool ok = s.key && s.create && s.data && s.destroy && s.release && s.pipelines &&
                    s.key(device, nullptr, &s.driver) == VK_SUCCESS;
#ifdef _WIN32
    if (ok) _mkdir(folder.c_str());
#else
    if (ok) mkdir(folder.c_str(), 0755);
#endif
    return ok;
}

bool store_pipeline(const ShaderStore &s, uint64_t name, const VkRayTracingPipelineCreateInfoKHR &info,
                    VkPipeline &out, bool &loaded, std::string &why) {
    loaded = false;
    why.clear();
    VkRayTracingPipelineCreateInfoKHR copy = info;
    char hex[24];
    std::snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)name);
    const std::string file = s.folder + "/" + hex;

    std::vector<Saved> saved;
    if (read(file, s.driver, saved)) {
        std::vector<VkPipelineBinaryKeyKHR> keys;
        std::vector<VkPipelineBinaryDataKHR> parts;
        for (Saved &one : saved) {
            keys.push_back(one.key);
            parts.push_back({one.bytes.size(), one.bytes.data()});
        }
        const uint32_t count = uint32_t(saved.size());
        VkPipelineBinaryKeysAndDataKHR both{count, keys.data(), parts.data()};
        VkPipelineBinaryCreateInfoKHR from{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR, nullptr, &both};
        std::vector<VkPipelineBinaryKHR> binaries(count);
        VkPipelineBinaryHandlesInfoKHR handles{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR, nullptr, count,
                                               binaries.data()};
        const VkResult made = s.create(s.device, &from, nullptr, &handles);
        VkResult built = VK_SUCCESS;
        if (made == VK_SUCCESS) {
            VkPipelineBinaryInfoKHR use{VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR, info.pNext, count, binaries.data()};
            // Only the flags go along: creation feedback and the like are left out.
            VkPipelineCreateFlags2CreateInfo only{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
            const auto *given = static_cast<const VkPipelineCreateFlags2CreateInfo *>(info.pNext);
            if (given && given->sType == only.sType) {
                only.flags = given->flags;
                use.pNext = &only;
            }
            copy.pNext = &use;
            built = s.pipelines(s.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &copy, nullptr, &out);
            loaded = built == VK_SUCCESS;
            copy.pNext = info.pNext;
        }
        for (VkPipelineBinaryKHR b : binaries)
            if (b) s.destroy(s.device, b, nullptr);
        if (loaded) return true;
        why = "load: binaries " + std::to_string(int(made)) + ", pipeline " + std::to_string(int(built)) + ", parts " +
              std::to_string(count);
        out = VK_NULL_HANDLE;
        std::remove(file.c_str());  // the driver did not take it: make it again
    }

    // Compile, asking the driver to hand over the result. No pipeline cache is allowed here.
    VkPipelineCreateFlags2CreateInfo flags{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
    const auto *first = static_cast<const VkPipelineCreateFlags2CreateInfo *>(info.pNext);
    if (first && first->sType == flags.sType) flags = *first;
    else flags.pNext = info.pNext;
    flags.flags |= VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
    copy.pNext = &flags;
    if (s.pipelines(s.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &copy, nullptr, &out) != VK_SUCCESS) {
        out = VK_NULL_HANDLE;
        return false;
    }
    VkPipelineBinaryCreateInfoKHR from{VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR, nullptr, nullptr, out};
    VkPipelineBinaryHandlesInfoKHR handles{VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR};
    std::vector<VkPipelineBinaryKHR> binaries;
    if (s.create(s.device, &from, nullptr, &handles) == VK_SUCCESS && handles.pipelineBinaryCount &&
        handles.pipelineBinaryCount <= kMost) {
        binaries.resize(handles.pipelineBinaryCount);
        handles.pPipelineBinaries = binaries.data();
        bool ok = s.create(s.device, &from, nullptr, &handles) == VK_SUCCESS;
        std::vector<Saved> all;
        for (size_t i = 0; ok && i < binaries.size(); i++) {
            VkPipelineBinaryDataInfoKHR which{VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR, nullptr, binaries[i]};
            Saved one{{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR}, {}};
            size_t size = 0;
            ok = s.data(s.device, &which, &one.key, &size, nullptr) == VK_SUCCESS && size && size <= kBiggest;
            if (ok) {
                one.bytes.resize(size);
                ok = s.data(s.device, &which, &one.key, &size, one.bytes.data()) == VK_SUCCESS;
            }
            if (ok) all.push_back(std::move(one));
        }
        if (ok) write(file, s.driver, all);
        for (VkPipelineBinaryKHR b : binaries)
            if (b) s.destroy(s.device, b, nullptr);
    }
    VkReleaseCapturedPipelineDataInfoKHR done{VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR, nullptr, out};
    s.release(s.device, &done, nullptr);
    return true;
}
#endif
