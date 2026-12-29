#include "rayquery.h"

#include <cstring>
#include <string>
#include <unordered_map>

namespace {
enum : uint32_t {
    OpExtension = 10, OpCapability = 17, OpTypeStruct = 30, OpConstantNull = 46,
    OpFunction = 54, OpCopyObject = 83,
    OpTypeRayQuery = 4472, OpInitialize = 4473, OpTerminate = 4474, OpGenerate = 4475,
    OpConfirm = 4476, OpProceed = 4477, OpGetType = 4479, OpGetVertexPositions = 5340,
    OpGetFirst = 6016, OpGetLast = 6032,
    CapRayQuery = 4472, CapRayTracing = 4479, CapRayQueryPositionFetch = 5391,
};

// Instructions that return a value about the ray query.
bool is_getter(uint32_t op) {
    return op == OpProceed || op == OpGetType || op == OpGetVertexPositions ||
           (op >= OpGetFirst && op <= OpGetLast);
}

std::string text_of(const uint32_t *words, uint32_t count) {
    const char *s = reinterpret_cast<const char *>(words);
    size_t n = 0;
    while (n < count * 4 && s[n]) n++;
    return std::string(s, n);
}
}  // namespace

bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out) {
    const size_t words = bytes / 4;
    if (!code || words < 5 || code[0] != 0x07230203u) return false;

    // First pass: is it needed, and what is already declared?
    bool uses = false, has_tracing_cap = false, has_tracing_ext = false;
    for (size_t i = 5; i < words;) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        if (!count || i + count > words) return false;  // broken shader: leave it alone
        if (op == OpCapability && count == 2) {
            uses |= code[i + 1] == CapRayQuery;
            has_tracing_cap |= code[i + 1] == CapRayTracing;
        } else if (op == OpExtension) {
            has_tracing_ext |= text_of(code + i + 1, count - 1) == "SPV_KHR_ray_tracing";
        } else if (op == OpFunction) {
            break;
        }
        i += count;
    }
    if (!uses) return false;

    std::vector<uint32_t> result(code, code + 5), constants, body;
    std::unordered_map<uint32_t, uint32_t> zero_of;  // type id -> "all zero" constant id
    uint32_t bound = code[3];
    bool in_functions = false, extension_added = false;

    auto copy = [&](std::vector<uint32_t> &to, size_t i, uint32_t count) {
        to.insert(to.end(), code + i, code + i + count);
    };

    // Acceleration structures stay, so the shader needs the ray tracing capability instead.
    if (!has_tracing_cap) {
        result.push_back(2u << 16 | OpCapability);
        result.push_back(CapRayTracing);
    }

    for (size_t i = 5; i < words;) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        if (!count || i + count > words) return false;
        if (op == OpFunction) in_functions = true;
        std::vector<uint32_t> &to = in_functions ? body : result;

        // The new extension goes right after the last capability.
        if (op != OpCapability && !has_tracing_ext && !extension_added) {
            uint32_t name[5] = {};
            std::memcpy(name, "SPV_KHR_ray_tracing", 20);
            result.push_back(6u << 16 | OpExtension);
            result.insert(result.end(), name, name + 5);
            extension_added = true;
        }

        if (op == OpCapability && count == 2 &&
            (code[i + 1] == CapRayQuery || code[i + 1] == CapRayQueryPositionFetch)) {
            // dropped
        } else if (op == OpExtension && text_of(code + i + 1, count - 1) == "SPV_KHR_ray_query") {
            // dropped
        } else if (op == OpTypeRayQuery && count == 2) {
            to.push_back(2u << 16 | OpTypeStruct);  // an empty struct keeps variables valid
            to.push_back(code[i + 1]);
        } else if (op == OpInitialize || op == OpTerminate || op == OpGenerate || op == OpConfirm) {
            // nothing to do without a real search
        } else if (is_getter(op) && count >= 4) {
            const uint32_t type = code[i + 1], id = code[i + 2];
            uint32_t &zero = zero_of[type];
            if (!zero) {
                zero = bound++;
                constants.insert(constants.end(), {3u << 16 | OpConstantNull, type, zero});
            }
            to.insert(to.end(), {4u << 16 | OpCopyObject, type, id, zero});
        } else {
            copy(to, i, count);
        }
        i += count;
    }
    result[3] = bound;
    result.insert(result.end(), constants.begin(), constants.end());
    result.insert(result.end(), body.begin(), body.end());
    out = std::move(result);
    return true;
}
