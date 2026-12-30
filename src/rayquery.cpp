#include "rayquery.h"

#include "rt_lib.h"
#include "trace_lib.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unordered_map>

namespace {
enum : uint32_t {
    OpExtension = 10, OpExtInstImport = 11, OpCapability = 17, OpTypeVoid = 19, OpTypeInt = 21,
    OpTypeVector = 23, OpTypeMatrix = 24, OpTypeStruct = 30, OpTypeFunction = 33, OpConstant = 43, OpConstantNull = 46,
    OpFunction = 54, OpFunctionCall = 57, OpVariable = 59, OpLoad = 61, OpStore = 62,
    OpDecorate = 71, OpCompositeConstruct = 80, OpCompositeExtract = 81, OpCopyObject = 83,
    OpIAdd = 128, OpBitcast = 124,
    OpConvertFToU = 109, OpConvertFToS = 110, OpLabel = 248, OpConvertToScene = 4447,
    OpTraceRay = 4445, OpTypeAccelerationStructure = 5341,
    OpTypeRayQuery = 4472, OpInitialize = 4473, OpTerminate = 4474, OpGenerate = 4475,
    OpConfirm = 4476, OpProceed = 4477, OpGetType = 4479, OpGetVertexPositions = 5340,
    OpGetFirst = 6016, OpGetT = 6018,
    OpGetRayTMin = 6016, OpGetRayFlags = 6017, OpGetRayDirection = 6029, OpGetRayOrigin = 6030,
    OpGetFrontFace = 6025, OpGetObjectToWorld = 6031, OpGetWorldToObject = 6032,
    OpFOrdNotEqual = 182,
    OpGetCustomIndex = 6019, OpGetInstanceId = 6020, OpGetShaderOffset = 6021,
    OpGetGeometry = 6022, OpGetPrimitive = 6023, OpGetBarycentrics = 6024, OpGetLast = 6032,
    CapRayQuery = 4472, CapRayTracing = 4479, CapRayQueryPositionFetch = 5391,
};

// Instructions that return a value about the ray query.
bool is_getter(uint32_t op) {
    return op == OpProceed || op == OpGetType || op == OpGetVertexPositions ||
           (op >= OpGetFirst && op <= OpGetLast);
}

// Types that may only be declared once in a shader.
bool is_unique_type(uint32_t op) {
    return (op >= OpTypeVoid && op <= OpTypeVector) || op == OpTypeFunction ||
           op == OpTypeAccelerationStructure;
}

// The code that is added to the shader: our own search (trace.comp) or the driver's (rt/query.comp).
struct Library {
    uint32_t bound, ext, start, proceed, confirm, end, query_type;
    const uint32_t *params, *notes, *globals, *body;
    size_t notes_size, globals_size, body_size;
};
#define LIBRARY(p) {p##Bound, p##Ext, p##Start, p##Proceed, p##Confirm, p##End, p##QueryType, \
    p##Params, p##Notes, p##Globals, p##Body, sizeof(p##Notes) / 4, sizeof(p##Globals) / 4, sizeof(p##Body) / 4}
const Library kOwnSearch = LIBRARY(kLib), kDriverSearch = LIBRARY(kRt);

std::string text_of(const uint32_t *words, uint32_t count) {
    const char *s = reinterpret_cast<const char *>(words);
    size_t n = 0;
    while (n < count * 4 && s[n]) n++;
    return std::string(s, n);
}

using Words = std::vector<uint32_t>;

// Byte offset of the descriptor heap's address in the first scene buffer: the entry after the
// table of scenes (kTable and kScenes in src/trace.comp).
const uint64_t kHeapEntry = (1u + 1572864u * 6u + 65536u * 6u + 1u + 4u) * 16ull;

void emit(Words &to, uint32_t op, std::initializer_list<uint32_t> args) {
    to.push_back(uint32_t(args.size() + 1) << 16 | op);
    to.insert(to.end(), args);
}

void emit_text(Words &to, uint32_t op, const uint32_t *id, const char *text) {
    Words name(std::strlen(text) / 4 + 1, 0);
    std::memcpy(name.data(), text, std::strlen(text));
    to.push_back(uint32_t(1 + (id ? 1 : 0) + name.size()) << 16 | op);
    if (id) to.push_back(*id);
    to.insert(to.end(), name.begin(), name.end());
}
}  // namespace

bool remove_ray_query(const uint32_t *code, size_t bytes, std::vector<uint32_t> &out,
                      uint64_t scene, const std::vector<PushScene> &pushed, bool driver) {
    const Library &lib = driver ? kDriverSearch : kOwnSearch;
    const bool triangle = scene != 0;
    const size_t words = bytes / 4;
    if (!code || words < 5 || code[0] != 0x07230203u) return false;

    // First pass: is it needed, and what is already there?
    uint32_t query_id = 0;
    bool uses = false, has_tracing_cap = false, has_tracing_ext = false;
    bool has_address_cap = false, has_address_ext = false;
    uint32_t ext_id = 0;
    std::map<Words, uint32_t> types;                  // unique types: {op, operands} -> id
    std::unordered_map<uint32_t, uint32_t> numbers;   // constant id -> value
    std::unordered_map<uint32_t, bool> int_signed;    // int type id -> signed
    std::unordered_map<uint32_t, uint32_t> columns;   // matrix type id -> column type
    std::set<uint32_t> scenes, still_needed;          // acceleration structures
    std::unordered_map<uint32_t, uint32_t> address_of;  // scene made from an address -> that value
    std::unordered_map<uint32_t, uint32_t> copy_of;     // OpCopyObject
    // For scenes that come from a binding: what was loaded from where, and the push block.
    std::unordered_map<uint32_t, uint32_t> loaded, sets, bindings;  // id -> pointer, set, binding
    std::unordered_map<uint32_t, uint32_t> pointee;                 // pointer type -> type
    std::unordered_map<uint32_t, Words> members;                    // struct -> member types
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> offsets;      // {struct, offset} -> member
    uint32_t push_var = 0, push_pointer = 0;
    for (size_t i = 5; i < words;) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        if (!count || i + count > words) return false;  // broken shader: leave it alone
        const uint32_t *w = code + i;
        if (op == OpLoad && count >= 4) loaded[code[i + 2]] = code[i + 3];
        if (op == OpDecorate && count == 4 && w[2] == 34 /* DescriptorSet */) sets[w[1]] = w[3];
        if (op == OpDecorate && count == 4 && w[2] == 33 /* Binding */) bindings[w[1]] = w[3];
        if (op == 32 /* OpTypePointer */ && count == 4) pointee[w[1]] = w[3];
        if (op == 30 /* OpTypeStruct */) members[w[1]] = Words(w + 2, w + count);
        if (op == 72 /* OpMemberDecorate */ && count == 5 && w[3] == 35 /* Offset */)
            offsets[{w[1], w[4]}] = w[2];
        if (op == OpVariable && count >= 4 && w[3] == 9 /* PushConstant */) {
            push_pointer = w[1];
            push_var = w[2];
        }
        if (op == OpCapability && count == 2) {
            uses |= w[1] == CapRayQuery;
            has_tracing_cap |= w[1] == CapRayTracing;
            has_address_cap |= w[1] == 5347 /* PhysicalStorageBufferAddresses */;
        } else if (op == OpExtension) {
            has_tracing_ext |= text_of(w + 1, count - 1) == "SPV_KHR_ray_tracing";
            has_address_ext |= text_of(w + 1, count - 1) == "SPV_KHR_physical_storage_buffer";
        } else if (op == OpExtInstImport && count > 2) {
            if (text_of(w + 2, count - 2) == "GLSL.std.450") ext_id = w[1];
        } else if (is_unique_type(op) && count >= 2) {
            Words k{op};
            k.insert(k.end(), w + 2, w + count);
            types[k] = w[1];
            if (op == OpTypeInt && count == 4) int_signed[w[1]] = w[3] != 0;
        } else if (op == OpTypeRayQuery && count == 2) {
            query_id = w[1];
        } else if (op == OpTypeMatrix && count == 4) {
            columns[w[1]] = w[2];
        } else if (op == OpConstant && count == 4) {
            numbers[w[2]] = w[3];
        } else if (op == OpInitialize && count >= 3) {
            scenes.insert(w[2]);
        } else if (op == OpConvertToScene && count == 4) {
            address_of[w[2]] = w[3];
        } else if (op == OpCopyObject && count == 4) {
            copy_of[w[2]] = w[3];
        } else if (op == OpTraceRay && count >= 2) {
            still_needed.insert(w[1]);
        }
        i += count;
    }
    if (!uses) return false;
    for (uint32_t id : still_needed) scenes.erase(id);

    uint32_t bound = code[3];

    // Is each of those address values a 64 bit number or a pair of 32 bit numbers?
    std::unordered_map<uint32_t, bool> is_long;  // value id -> 64 bit number
    {
        uint32_t long_type = 0, pair_type = 0;
        auto found = types.find({OpTypeInt, 64, 0});
        if (found != types.end()) long_type = found->second;
        auto narrow = types.find({OpTypeInt, 32, 0});
        if (narrow != types.end()) {
            auto pair = types.find({OpTypeVector, narrow->second, 2});
            if (pair != types.end()) pair_type = pair->second;
        }
        std::set<uint32_t> wanted;
        for (const auto &a : address_of) wanted.insert(a.second);
        for (size_t i = 5; i < words; i += code[i] >> 16)
            if ((code[i] >> 16) >= 3 && wanted.count(code[i + 2]) && code[i + 1] &&
                (code[i + 1] == long_type || code[i + 1] == pair_type))
                is_long[code[i + 2]] = code[i + 1] == long_type;
    }

    // Add our tracing code (src/trace.comp), with its ids moved out of the way.
    Words lib_notes, lib_types, lib_globals, lib_body;
    std::unordered_map<uint32_t, uint32_t> moved;  // id in the library -> id here
    uint32_t lib_base = 0, float_type = 0, vec2_type = 0, vec4_type = 0;
    uint32_t float_zero = 0, uint_zero = 0, uint_type = 0, void_type = 0, bool_type = 0, pair_type = 0;
    uint32_t no_address = 0;
    const bool new_ext = triangle && !ext_id;
    if (triangle) {
        lib_base = bound;
        bound += lib.bound;
        auto id = [&](uint32_t lib_id) {
            auto found = moved.find(lib_id);
            return found != moved.end() ? found->second : lib_base + lib_id;
        };
        if (ext_id) moved[lib.ext] = ext_id;
        if (query_id) moved[lib.query_type] = query_id;  // the program's query is our struct
        auto copy_lib = [&](const uint32_t *table, size_t size, bool globals) {
            for (size_t i = 0; i + 1 < size;) {
                const uint32_t mask = table[i++], count = table[i] >> 16, op = table[i] & 0xffff;
                Words w(table + i, table + i + count);
                i += count;
                for (uint32_t k = 1; k < count; k++)
                    if (op == 44 /* OpConstantComposite: all ids */ || mask >> k & 1) w[k] = id(w[k]);
                if (globals && is_unique_type(op)) {
                    Words key{op};
                    key.insert(key.end(), w.begin() + 2, w.end());
                    auto found = types.find(key);
                    if (found != types.end()) {
                        moved[table[i - count + 1]] = found->second;
                        continue;
                    }
                    types[key] = w[1];
                    Words &to = op == OpTypeFunction ? lib_globals : lib_types;
                    to.insert(to.end(), w.begin(), w.end());
                } else {
                    // The placeholder numbers in trace.comp become the address of the scene.
                    if (op == OpConstant && count == 4 && w[3] == 0x11111111u) w[3] = uint32_t(scene);
                    else if (op == OpConstant && count == 4 && w[3] == 0x22222222u)
                        w[3] = uint32_t(scene >> 32);
                    Words &to = globals ? lib_globals : lib_body;
                    to.insert(to.end(), w.begin(), w.end());
                }
            }
        };
        copy_lib(lib.notes, lib.notes_size, false);
        lib_notes.swap(lib_body);
        copy_lib(lib.globals, lib.globals_size, true);
        copy_lib(lib.body, lib.body_size, false);
        auto type_of = [&](Words key) {
            uint32_t &found = types[key];
            if (!found) {
                found = bound++;
                lib_types.push_back(uint32_t(key.size() + 1) << 16 | key[0]);
                lib_types.push_back(found);
                lib_types.insert(lib_types.end(), key.begin() + 1, key.end());
            }
            return found;
        };
        float_type = type_of({22, 32});
        vec2_type = type_of({OpTypeVector, float_type, 2});
        vec4_type = type_of({OpTypeVector, float_type, 4});
        uint_type = type_of({OpTypeInt, 32, 0});
        void_type = type_of({OpTypeVoid});
        bool_type = type_of({20 /* OpTypeBool */});
        pair_type = type_of({OpTypeVector, uint_type, 2});
    }

    Words head(code, code + 5), hoisted, rest, constants, body;
    std::unordered_map<uint32_t, uint32_t> zero_of;  // type id -> "all zero" constant id
    std::set<uint32_t> dropped;
    uint32_t query_type = 0, vars[8] = {};  // [0]: a copy of the query
    bool in_functions = false, extension_added = false, import_added = false, types_started = false;
    bool need_vars = false;

    // Acceleration structures stay declared, so the shader needs this capability instead.
    if (!has_tracing_cap) emit(head, OpCapability, {CapRayTracing});
    if (triangle && !has_address_cap) emit(head, OpCapability, {5347});
    bool address_ext_added = false;

    for (size_t i = 5; i < words;) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        const uint32_t *w = code + i;
        i += count;

        // New extensions go right after the last capability.
        if (triangle && op != OpCapability && !has_address_ext && !address_ext_added) {
            emit_text(head, OpExtension, nullptr, "SPV_KHR_physical_storage_buffer");
            address_ext_added = true;
        }
        if (op != OpCapability && !has_tracing_ext && !extension_added) {
            emit_text(head, OpExtension, nullptr, "SPV_KHR_ray_tracing");
            extension_added = true;
        }
        if (new_ext && !import_added && op != OpCapability && op != OpExtension &&
            op != OpExtInstImport) {
            const uint32_t id = lib_base + lib.ext;
            emit_text(head, OpExtInstImport, &id, "GLSL.std.450");
            import_added = true;
        }
        if (op == OpFunction) in_functions = true;
        types_started |= (op >= OpTypeVoid && op <= 52) || op == OpTypeRayQuery ||
                         op == OpTypeAccelerationStructure || in_functions;

        std::vector<uint32_t> &to = in_functions ? body : types_started ? rest : head;
        auto keep = [&] { to.insert(to.end(), w, w + count); };

        if (op == OpCapability && count == 2 &&
            (w[1] == CapRayQuery || w[1] == CapRayQueryPositionFetch)) {
            // dropped
        } else if (op == OpExtension && text_of(w + 1, count - 1) == "SPV_KHR_ray_query") {
            // dropped
        } else if (triangle && op == 14 /* OpMemoryModel */ && count == 3) {
            emit(to, op, {5348 /* PhysicalStorageBuffer64 */, w[2]});
        } else if (op >= OpTypeVoid && op <= OpTypeVector) {
            hoisted.insert(hoisted.end(), w, w + count);  // declared first, so our code can use them
        } else if (op == OpTypeRayQuery && count == 2) {
            query_type = w[1];
            if (!triangle) emit(to, OpTypeStruct, {w[1]});  // an empty struct keeps variables valid
        } else if (op == OpFunction) {
            need_vars = triangle;
            keep();
        } else if (op == OpLabel && need_vars) {
            keep();
            for (int k = 0; k < 8; k++) {
                vars[k] = bound++;
                emit(to, OpVariable, {lib_base + lib.params[k], vars[k], 7 /* Function */});
            }
            need_vars = false;
        } else if (op == OpLoad && count >= 4 && scenes.count(w[2])) {
            dropped.insert(w[2]);  // the scene is not read any more
        } else if (triangle && op == OpInitialize && count == 9) {
            // Our functions work on a copy, as the program may keep its query anywhere.
            for (int k = 1; k < 7; k++) {
                uint32_t value = w[k + 2];
                if (k < 3) {  // flags and mask may be signed numbers
                    if (!uint_zero) {
                        uint_zero = bound++;
                        emit(constants, OpConstant, {uint_type, uint_zero, 0});
                    }
                    value = bound++;
                    emit(to, OpIAdd, {uint_type, value, w[k + 2], uint_zero});
                }
                emit(to, OpStore, {vars[k], value});
            }
            // Which scene the program means, if it was made from an address.
            uint32_t from = w[2];
            while (copy_of.count(from)) from = copy_of[from];
            uint32_t member = 0;
            int part = -1;                     // table: which half of a pair holds the index
            const PushScene *source = nullptr;
            auto pushed_member = [&]() -> bool {
                           // From a binding that the pipeline fills from the push data?
                           auto load = loaded.find(from);
                           if (load == loaded.end() || !push_var) return false;
                           const auto set = sets.find(load->second), at = bindings.find(load->second);
                           if (set == sets.end() || at == bindings.end()) return false;
                           for (const PushScene &p : pushed) {
                               if (p.set != set->second || p.binding != at->second) continue;
                               const uint32_t block = pointee[push_pointer];
                               const Words &kinds = members[block];
                               // An address is a pair. A table index is one number, which
                               // may also be half of a pair.
                               for (uint32_t back = 0; back <= (p.stride ? 4u : 0u); back += 4) {
                                   const auto it = offsets.find({block, p.offset - back});
                                   if (it == offsets.end() || it->second >= kinds.size()) continue;
                                   const uint32_t kind = kinds[it->second];
                                   if (kind == pair_type) part = p.stride ? int(back / 4) : -1;
                                   else if (!p.stride || back || kind != uint_type) continue;
                                   member = it->second;
                                   source = &p;
                                   return true;
                               }
                               return false;
                           }
                           return false;
                       };
            uint32_t value = 0;
            auto made = address_of.find(from);
            if (made != address_of.end() && is_long.count(made->second)) {
                value = made->second;
                if (is_long[value]) {
                    value = bound++;
                    emit(to, OpBitcast, {pair_type, value, made->second});
                }
            } else if (pushed_member() && source->stride) {
                auto number = [&](uint32_t n) {
                    const uint32_t id = bound++;
                    emit(constants, OpConstant, {uint_type, id, n});
                    return id;
                };
                auto op2 = [&](uint32_t code, uint32_t type, uint32_t a, uint32_t b) {
                    const uint32_t id = bound++;
                    emit(to, code, {type, id, a, b});
                    return id;
                };
                auto op1 = [&](uint32_t code, uint32_t type, uint32_t a) {
                    const uint32_t id = bound++;
                    emit(to, code, {type, id, a});
                    return id;
                };
                // The index, from the push data.
                const uint32_t push_type = bound++, far_type = bound++;
                emit(constants, 32 /* OpTypePointer */,
                     {push_type, 9, part < 0 ? uint_type : pair_type});
                emit(constants, 32, {far_type, 5349 /* PhysicalStorageBuffer */, pair_type});
                uint32_t index = op2(65 /* OpAccessChain */, push_type, push_var, number(member));
                index = op1(OpLoad, part < 0 ? uint_type : pair_type, index);
                if (part >= 0) index = op2(OpCompositeExtract, uint_type, index, uint32_t(part));
                const uint32_t offset = op2(OpIAdd, uint_type,
                    op2(132 /* OpIMul */, uint_type, index, number(source->stride)),
                    number(source->heap_offset));
                // The heap's address, which the layer wrote after the table of scenes.
                const uint64_t heap_at = scene + kHeapEntry;
                const uint32_t low = number(uint32_t(heap_at)), high = number(uint32_t(heap_at >> 32)),
                               where = bound++;
                emit(constants, 44 /* OpConstantComposite */, {pair_type, where, low, high});
                auto read = [&](uint32_t address) {
                    const uint32_t pointer = op1(OpBitcast, far_type, address), id = bound++;
                    emit(to, OpLoad, {pair_type, id, pointer, 2 /* Aligned */, 8});
                    return id;
                };
                const uint32_t heap = read(where);
                // 64 bit addition with two 32 bit numbers
                const uint32_t lo = op2(OpCompositeExtract, uint_type, heap, 0),
                               hi = op2(OpCompositeExtract, uint_type, heap, 1),
                               sum = op2(OpIAdd, uint_type, lo, offset),
                               over = op2(176 /* OpULessThan */, bool_type, sum, lo), carry = bound++;
                emit(to, 169 /* OpSelect */, {uint_type, carry, over, number(1), number(0)});
                const uint32_t top = op2(OpIAdd, uint_type, hi, carry);
                value = read(op2(OpCompositeConstruct, pair_type, sum, top));
            } else if (source) {
                const uint32_t pointer_type = bound++, index = bound++, pointer = bound++;
                value = bound++;
                emit(constants, 32 /* OpTypePointer */, {pointer_type, 9, pair_type});
                emit(constants, OpConstant, {uint_type, index, member});
                emit(to, 65 /* OpAccessChain */, {pointer_type, pointer, push_var, index});
                emit(to, OpLoad, {pair_type, value, pointer});
            } else {
                if (!no_address) {
                    no_address = bound++;
                    emit(constants, OpConstantNull, {pair_type, no_address});
                }
                value = no_address;
            }
            emit(to, OpStore, {vars[7], value});
            const uint32_t none = bound++, state = bound++;
            emit(to, OpFunctionCall, {void_type, none, lib_base + lib.start, vars[0], vars[1],
                                      vars[2], vars[3], vars[4], vars[5], vars[6], vars[7]});
            emit(to, OpLoad, {query_type, state, vars[0]});
            emit(to, OpStore, {w[1], state});
        } else if (triangle && (op == OpProceed || op == OpConfirm || op == OpTerminate)) {
            const bool proceed = op == OpProceed;
            const uint32_t query = proceed ? w[3] : w[1];
            const uint32_t before = bound++, state = bound++, result = proceed ? w[2] : bound++;
            emit(to, OpLoad, {query_type, before, query});
            emit(to, OpStore, {vars[0], before});
            const uint32_t function = proceed ? lib.proceed : op == OpConfirm ? lib.confirm : lib.end;
            emit(to, OpFunctionCall,
                 {proceed ? bool_type : void_type, result, lib_base + function, vars[0]});
            emit(to, OpLoad, {query_type, state, vars[0]});
            emit(to, OpStore, {query, state});
        } else if (op == OpInitialize || op == OpTerminate || op == OpGenerate || op == OpConfirm) {
            // nothing to do without a real search (and no boxes of the program's own yet)
        } else if (is_getter(op) && count >= 4) {
            const uint32_t type = w[1], id = w[2];
            const bool committed = count >= 5 && numbers.count(w[4]) && numbers[w[4]] == 1;
            const uint32_t which = committed ? 6 : 7;  // the hit in the query (trace.comp)
            // Where in the hit the value is: {which member, which part}.
            uint32_t member = 0, part_of = 0;
            bool known = true;
            switch (op) {
            case OpGetType: part_of = 3; break;
            case OpGetT: case OpGetBarycentrics: break;
            case OpGetPrimitive: member = 1; part_of = 0; break;
            case OpGetInstanceId: member = 1; part_of = 1; break;
            case OpGetCustomIndex: member = 1; part_of = 2; break;
            case OpGetShaderOffset: member = 1; part_of = 3; break;
            case OpGetGeometry: member = 2; break;
            case OpGetFrontFace: member = 2; part_of = 1; break;
            case OpGetObjectToWorld: case OpGetWorldToObject: member = 3; break;
            default: known = false;
            }
            const bool of_ray = op == OpGetRayTMin || op == OpGetRayFlags ||
                                op == OpGetRayDirection || op == OpGetRayOrigin;
            if (triangle && (known || of_ray)) {
                const uint32_t state = bound++;
                emit(to, OpLoad, {query_type, state, w[3]});
                auto part = [&](uint32_t result, uint32_t index) {
                    emit(to, OpCompositeExtract, {float_type, result, state, which, member, index});
                };
                if (op == OpGetRayFlags) {
                    const uint32_t flags = bound++;
                    emit(to, OpCompositeExtract, {uint_type, flags, state, 2, 0});
                    emit(to, int_signed[type] ? OpBitcast : OpCopyObject, {type, id, flags});
                } else if (op == OpGetRayTMin) {
                    emit(to, OpCompositeExtract, {float_type, id, state, 0, 3});
                } else if (op == OpGetRayOrigin || op == OpGetRayDirection) {
                    uint32_t value[3];
                    for (uint32_t k = 0; k < 3; k++) {
                        value[k] = bound++;
                        emit(to, OpCompositeExtract,
                             {float_type, value[k], state, op == OpGetRayOrigin ? 0u : 1u, k});
                    }
                    emit(to, OpCompositeConstruct, {type, id, value[0], value[1], value[2]});
                } else if (op == OpGetT) {
                    part(id, 0);
                } else if (op == OpGetBarycentrics) {
                    const uint32_t u = bound++, v = bound++;
                    part(u, 1);
                    part(v, 2);
                    emit(to, OpCompositeConstruct, {type, id, u, v});
                } else if (op == OpGetFrontFace) {
                    if (!float_zero) {
                        float_zero = bound++;
                        emit(constants, OpConstant, {float_type, float_zero, 0});
                    }
                    const uint32_t number = bound++;
                    part(number, part_of);
                    emit(to, OpFOrdNotEqual, {type, id, number, float_zero});
                } else if (op == OpGetObjectToWorld || op == OpGetWorldToObject) {
                    // Kept as rows, but a matrix is made of its 4 columns.
                    const uint32_t first = op == OpGetObjectToWorld ? 0 : 3;
                    uint32_t column[4];
                    for (uint32_t c = 0; c < 4; c++) {
                        uint32_t value[3];
                        for (uint32_t row = 0; row < 3; row++) {
                            value[row] = bound++;
                            emit(to, OpCompositeExtract,
                                 {float_type, value[row], state, which, member, first + row, c});
                        }
                        column[c] = bound++;
                        emit(to, OpCompositeConstruct,
                             {columns[type], column[c], value[0], value[1], value[2]});
                    }
                    emit(to, OpCompositeConstruct,
                         {type, id, column[0], column[1], column[2], column[3]});
                } else {  // a whole number, kept as a float
                    const uint32_t number = bound++;
                    part(number, part_of);
                    emit(to, int_signed[type] ? OpConvertFToS : OpConvertFToU, {type, id, number});
                }
            } else {
                uint32_t &zero = zero_of[type];
                if (!zero) {
                    zero = bound++;
                    emit(constants, OpConstantNull, {type, zero});
                }
                emit(to, OpCopyObject, {type, id, zero});
            }
        } else {
            keep();
        }
    }

    // Remove notes about the values we no longer make.
    Words notes(head.begin(), head.begin() + 5);
    for (size_t i = 5; i < head.size(); i += head[i] >> 16) {
        if (((head[i] & 0xffff) == OpDecorate || (head[i] & 0xffff) == 5 /* OpName */) && dropped.count(head[i + 1])) continue;
        notes.insert(notes.end(), head.begin() + i, head.begin() + i + (head[i] >> 16));
    }
    notes.insert(notes.end(), lib_notes.begin(), lib_notes.end());
    notes[3] = bound;
    for (const Words *part : {&hoisted, &lib_types, &lib_globals, &rest, &constants, &body, &lib_body})
        notes.insert(notes.end(), part->begin(), part->end());
    out = std::move(notes);
    return true;
}

bool make_raygen(std::vector<uint32_t> &code, uint32_t size[3]) {
    enum : uint32_t { OpEntryPoint = 15, OpExecutionMode = 16, OpTypePointer = 32, OpExecutionModeId = 331,
                      Input = 1, Private = 6, Payload = 5338, BuiltIn = 11,
                      NumGroups = 24, GroupSize = 25, GroupId = 26, LocalId = 27, GlobalId = 28,
                      LocalIndex = 29, LaunchId = 5319, LaunchSize = 5320 };
    if (code.size() < 5) return false;
    std::unordered_map<uint32_t, uint32_t> builtins, numbers, pointee;  // variable -> built-in
    std::unordered_map<uint32_t, Words> composites;
    std::vector<uint32_t> inputs, payloads;
    std::map<Words, uint32_t> types;
    uint32_t entries = 0, entry = 0, size_constant = 0, ids[3] = {};
    size_t first_function = 0;
    size[0] = size[1] = size[2] = 0;
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        if (!count || i + count > code.size()) return false;
        const uint32_t *w = code.data() + i;
        if (op == OpEntryPoint) entries++, entry = w[2];
        if (op == OpExecutionMode && count == 6 && w[2] == 17 /* LocalSize */) std::copy(w + 3, w + 6, size);
        if (op == OpExecutionModeId && count == 6 && w[2] == 38 /* LocalSizeId */) std::copy(w + 3, w + 6, ids);
        if (op == OpDecorate && count == 4 && w[2] == BuiltIn) {
            if (w[3] == GroupSize) size_constant = w[1];
            else builtins[w[1]] = w[3];
        }
        if (op == OpConstant && count == 4) numbers[w[2]] = w[3];
        if (op == 44 /* OpConstantComposite */ && count == 6) composites[w[2]] = Words(w + 3, w + 6);
        if (is_unique_type(op)) {
            Words k{op};
            k.insert(k.end(), w + 2, w + count);
            types[k] = w[1];
        }
        if (op == OpTypePointer) pointee[w[1]] = w[3];
        if (op == OpVariable && !first_function) {
            if (w[3] == Input) inputs.push_back(w[2]);
            if (w[3] == Payload) payloads.push_back(w[2]);
        }
        if (op == OpFunction && !first_function) first_function = i;
    }
    if (entries != 1 || !first_function) return false;
    // A size given as constants. Specialisation constants are not supported.
    if (ids[0])
        for (int k = 0; k < 3; k++) size[k] = numbers[ids[k]];
    if (size_constant)
        for (int k = 0; k < 3; k++) size[k] = composites[size_constant].size() ? numbers[composites[size_constant][k]] : 0;
    if (!size[0] || !size[1] || !size[2]) return false;
    // Ray generation shaders only know their own number; the others are worked out from it.
    for (uint32_t id : inputs) {
        const auto b = builtins.find(id);
        if (b == builtins.end() || (b->second != NumGroups && (b->second < GroupId || b->second > LocalIndex)))
            return false;
    }

    uint32_t bound = code[3];
    Words types_added, start;
    auto type = [&](Words key) {
        uint32_t &found = types[key];
        if (!found) {
            found = bound++;
            types_added.push_back(uint32_t(key.size() + 1) << 16 | key[0]);
            types_added.push_back(found);
            types_added.insert(types_added.end(), key.begin() + 1, key.end());
        }
        return found;
    };
    auto value = [&](uint32_t op, uint32_t type_id, std::initializer_list<uint32_t> args) {
        const uint32_t id = bound++;
        start.push_back(uint32_t(args.size() + 3) << 16 | op);
        start.insert(start.end(), {type_id, id});
        start.insert(start.end(), args);
        return id;
    };
    const uint32_t u32 = type({OpTypeInt, 32, 0}), uvec3 = type({OpTypeVector, u32, 3});
    uint32_t launch_id = 0, launch_size = 0, local_size = 0;
    Words new_inputs, new_notes, loads;
    if (!inputs.empty()) {
        const uint32_t pointer = bound++;
        emit(types_added, OpTypePointer, {pointer, Input, uvec3});
        launch_id = bound++;
        launch_size = bound++;
        emit(types_added, OpVariable, {pointer, launch_id, Input});
        emit(types_added, OpVariable, {pointer, launch_size, Input});
        emit(new_notes, OpDecorate, {launch_id, BuiltIn, LaunchId});
        emit(new_notes, OpDecorate, {launch_size, BuiltIn, LaunchSize});
        uint32_t parts[3];
        for (int k = 0; k < 3; k++) {
            parts[k] = bound++;
            emit(types_added, OpConstant, {u32, parts[k], size[k]});
        }
        local_size = bound++;
        emit(types_added, 44, {uvec3, local_size, parts[0], parts[1], parts[2]});
        const uint32_t at = value(OpLoad, uvec3, {launch_id}), all = value(OpLoad, uvec3, {launch_size});
        const uint32_t local = value(137 /* OpUMod */, uvec3, {at, local_size});
        for (uint32_t id : inputs) {
            uint32_t result = 0;
            switch (builtins[id]) {
            case GlobalId: result = at; break;
            case LocalId: result = local; break;
            case GroupId: result = value(134 /* OpUDiv */, uvec3, {at, local_size}); break;
            case NumGroups: result = value(134, uvec3, {all, local_size}); break;
            case LocalIndex: {
                const uint32_t x = value(OpCompositeExtract, u32, {local, 0}),
                               y = value(OpCompositeExtract, u32, {local, 1}),
                               z = value(OpCompositeExtract, u32, {local, 2});
                const uint32_t plane = value(132 /* OpIMul */, u32, {z, parts[1]});
                const uint32_t rows = value(OpIAdd, u32, {y, plane});
                const uint32_t wide = value(132, u32, {rows, parts[0]});
                result = value(OpIAdd, u32, {x, wide});
                break;
            }
            }
            emit(start, OpStore, {id, result});
        }
    }

    Words out(code.begin(), code.begin() + 5);
    bool in_entry = false, waiting = false, noted = false, filled = false;
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        Words w(code.begin() + i, code.begin() + i + count);
        if (i == first_function) out.insert(out.end(), types_added.begin(), types_added.end());
        if (!noted && (op == OpDecorate || op == 72 || (op >= OpTypeVoid && op <= 52))) {
            out.insert(out.end(), new_notes.begin(), new_notes.end());
            noted = true;
        }
        // No group size. Other modes (how numbers are rounded) stay.
        if ((op == OpExecutionMode && w[2] == 17) || (op == OpExecutionModeId && w[2] == 38)) continue;
        if (op == OpDecorate && count == 4 && w[2] == BuiltIn) continue;  // ordinary variables now
        if (op == OpEntryPoint) {
            w[1] = 5313;  // RayGenerationKHR
            for (uint32_t id : payloads)
                if (std::find(w.begin() + 3, w.end(), id) == w.end()) w.push_back(id);
            if (launch_id) w.insert(w.end(), {launch_id, launch_size});
            w[0] = uint32_t(w.size()) << 16 | op;
        }
        // The old inputs become private variables. Every input pointer pointed at one of them.
        if (op == OpTypePointer && w[2] == Input) w[2] = Private;
        if (op == OpVariable && count >= 4 && w[3] == Input) w[3] = Private;
        if (op == OpFunction) in_entry = w[2] == entry;
        if (in_entry && op == OpLabel && !filled) waiting = true;
        // Fill them in after the entry function's variables.
        if (waiting && op != OpLabel && op != OpVariable) {
            out.insert(out.end(), start.begin(), start.end());
            waiting = false;
            filled = true;
        }
        out.insert(out.end(), w.begin(), w.end());
    }
    out[3] = bound;
    code = std::move(out);
    return true;
}

uint32_t ray_query_traits(const uint32_t *code, size_t bytes) {
    const size_t words = bytes / 4;
    if (!code || words < 5 || code[0] != 0x07230203u) return 0;
    uint32_t traits = 0;
    bool used = false;
    for (size_t i = 5; i < words;) {
        const uint32_t count = code[i] >> 16, op = code[i] & 0xffff;
        if (!count || i + count > words) return 0;
        const uint32_t *w = code + i;
        if (op == OpCapability && count == 2) {
            used |= w[1] == CapRayQuery;
            if (w[1] >= 61 && w[1] <= 68) traits |= kWaveOps;  // GroupNonUniform...
            if (w[1] == 4423 /* SubgroupBallotKHR */) traits |= kWaveOps;
        }
        if (op == 15 /* OpEntryPoint */ && count > 2 && w[1] != 5 /* GLCompute */) traits |= kNotCompute;
        if (op == OpVariable && count >= 4 && w[3] == 4 /* Workgroup */) traits |= kSharedMemory;
        if (op == 224 /* OpControlBarrier */) traits |= kGroupBarrier;
        if (op == OpConfirm || op == OpGenerate) traits |= kDecidesHits;
        i += count;
    }
    return used ? traits | kRayQueryUsed : 0;
}
