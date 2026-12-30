// Starts DirectX 12 through the d3d12.dll next to this program (vkd3d-proton), builds two
// placed objects, traces 256 rays with ray query and compares every answer with the CPU.
// Then it builds a second scene and searches both, each by its own address.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include "dx12_shader.h"
#include "expected.h"

#include <cstdio>
#include <cstring>
#include <string>

static int fail(const char *why, long code = 0) {
    std::printf("RESULT: FAIL - %s (code 0x%08lx)\n", why, static_cast<unsigned long>(code));
    return 1;
}

// A buffer in the given kind of memory.
static ID3D12Resource *make_buffer(ID3D12Device *device, D3D12_HEAP_TYPE heap, UINT64 size,
                                   D3D12_RESOURCE_STATES state,
                                   D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    D3D12_HEAP_PROPERTIES where = {};
    where.Type = heap;
    D3D12_RESOURCE_DESC desc = {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = size;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ID3D12Resource *buffer = nullptr;
    device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                    IID_PPV_ARGS(&buffer));
    return buffer;
}

static void barrier(ID3D12GraphicsCommandList *list, ID3D12Resource *buffer) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = buffer;
    list->ResourceBarrier(1, &b);
}

// Builds the scene, traces the rays twice (the objects move in between) and checks them.
// Then the same with two scenes that exist at once, first given to the shader directly and
// then through a descriptor table, as games often do.
static int run_rays(ID3D12Device5 *device, PFN_D3D12_SERIALIZE_ROOT_SIGNATURE serialize) {
#define OK(call) \
    if (HRESULT r = (call); FAILED(r)) return fail(#call, r)
    D3D12_ROOT_PARAMETER params[2] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    D3D12_ROOT_SIGNATURE_DESC root_desc = {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ID3DBlob *blob = nullptr;
    OK(serialize(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr));
    ID3D12RootSignature *root = nullptr;
    OK(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                   IID_PPV_ARGS(&root)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc = {};
    pipeline_desc.pRootSignature = root;
    pipeline_desc.CS = {kRayShader, sizeof(kRayShader)};
    ID3D12PipelineState *pipeline = nullptr;
    OK(device->CreateComputePipelineState(&pipeline_desc, IID_PPV_ARGS(&pipeline)));
    std::printf("Ray query shader accepted: yes\n");

    const UINT triangles = sizeof(kScene) / sizeof(kScene[0]),
               half = triangles / 2;
    const auto read = D3D12_RESOURCE_STATE_GENERIC_READ;
    ID3D12Resource *vertices = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, triangles * 36, read);
    ID3D12Resource *indices = make_buffer(device, D3D12_HEAP_TYPE_UPLOAD, triangles * 12, read);
    ID3D12Resource *instances = make_buffer(
        device, D3D12_HEAP_TYPE_UPLOAD, 2 * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), read);
    const UINT64 size = 256 * 4 * sizeof(float);
    ID3D12Resource *results =
        make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ID3D12Resource *readback = make_buffer(device, D3D12_HEAP_TYPE_READBACK, size,
                                           D3D12_RESOURCE_STATE_COPY_DEST);
    // Games keep triangles in graphics card memory: the CPU fills the buffers above,
    // the GPU copies them into these, and the builds use these.
    const auto common = D3D12_RESOURCE_STATE_COMMON;
    ID3D12Resource *gpu_vertices =
        make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, triangles * 36, common);
    ID3D12Resource *gpu_indices =
        make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, triangles * 12, common);
    if (!gpu_vertices || !gpu_indices ||
        !vertices || !indices || !instances || !results || !readback)
        return fail("could not make the buffers");
    float *vertex = nullptr;
    UINT *index = nullptr;
    D3D12_RAYTRACING_INSTANCE_DESC *object = nullptr;
    OK(vertices->Map(0, nullptr, (void **)&vertex));
    OK(indices->Map(0, nullptr, (void **)&index));
    OK(instances->Map(0, nullptr, (void **)&object));
    for (UINT i = 0; i < triangles * 3; i++) {  // the same two objects as the Vulkan test
        const float *p = kScene[i / 3] + (i % 3) * 3;
        const bool first = i < half * 3;
        const UINT base = first ? 0 : half * 3;
        const UINT n = first ? half * 3 : (triangles - half) * 3;
        const UINT slot = base + n - 1 - (i - base);
        const float x = -p[0], y = p[1];
        vertex[slot * 3] = first ? p[0] : y - 0.25f;
        vertex[slot * 3 + 1] = first ? p[1] : 0.5f - x;
        vertex[slot * 3 + 2] = p[2];
        index[i] = slot - base;
    }

    D3D12_RAYTRACING_GEOMETRY_DESC geometry[2] = {};
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC builds[3] = {};
    ID3D12Resource *built[3] = {};
    for (int i = 0; i < 3; i++) {
        auto &in = builds[i].Inputs;
        in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        if (i < 2) {
            auto &mesh = geometry[i].Triangles;
            geometry[i].Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            geometry[i].Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
            mesh.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            mesh.IndexFormat = DXGI_FORMAT_R32_UINT;
            mesh.VertexCount = mesh.IndexCount = (i ? triangles - half : half) * 3;
            mesh.VertexBuffer = {gpu_vertices->GetGPUVirtualAddress() + i * half * 36, 12};
            mesh.IndexBuffer = gpu_indices->GetGPUVirtualAddress() + i * half * 12;
            in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
            in.NumDescs = 1;
            in.pGeometryDescs = &geometry[i];
        } else {
            in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
            in.NumDescs = 2;
            in.InstanceDescs = instances->GetGPUVirtualAddress();
        }
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO need = {};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&in, &need);
        built[i] = make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, need.ResultDataMaxSizeInBytes,
                               D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        ID3D12Resource *scratch = make_buffer(
            device, D3D12_HEAP_TYPE_DEFAULT, need.ScratchDataSizeInBytes,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (!built[i] || !scratch) return fail("could not make the build buffers");
        builds[i].DestAccelerationStructureData = built[i]->GetGPUVirtualAddress();
        builds[i].ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
    }
    // Object 1 is mirrored. Object 2 is turned a quarter and moved.
    const float place[2][3][4] = {{{-1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}},
                                  {{0, -1, 0, 0.5f}, {1, 0, 0, 0.25f}, {0, 0, 1, 0}}};
    for (int i = 0; i < 2; i++) {
        object[i] = {};
        std::memcpy(object[i].Transform, place[i], sizeof(place[i]));
        object[i].InstanceMask = 0xff;
        object[i].AccelerationStructure = builds[i].DestAccelerationStructureData;
    }

    D3D12_COMMAND_QUEUE_DESC queue_desc = {};
    ID3D12CommandQueue *queue = nullptr;
    OK(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)));
    ID3D12CommandAllocator *memory = nullptr;
    OK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&memory)));
    ID3D12GraphicsCommandList4 *list = nullptr;
    OK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, memory, nullptr,
                                 IID_PPV_ARGS(&list)));
    list->CopyBufferRegion(gpu_vertices, 0, vertices, 0, triangles * 36);
    list->CopyBufferRegion(gpu_indices, 0, indices, 0, triangles * 12);
    for (ID3D12Resource *buffer : {gpu_vertices, gpu_indices}) {
        D3D12_RESOURCE_BARRIER ready = {};
        ready.Transition = {buffer, 0, D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        list->ResourceBarrier(1, &ready);
    }
    for (int i = 0; i < 3; i++) {
        list->BuildRaytracingAccelerationStructure(&builds[i], 0, nullptr);
        barrier(list, built[i]);
    }
    auto trace = [&](D3D12_GPU_VIRTUAL_ADDRESS scene,
                     const D3D12_GPU_DESCRIPTOR_HANDLE *table = nullptr,
                     const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC *between = nullptr) {
        list->SetComputeRootSignature(root);
        list->SetPipelineState(pipeline);
        if (table) list->SetComputeRootDescriptorTable(0, *table);
        else list->SetComputeRootShaderResourceView(0, scene);
        list->SetComputeRootUnorderedAccessView(1, results->GetGPUVirtualAddress());
        list->Dispatch(4, 1, 1);
        if (between) {  // build, then search again without setting anything a second time
            barrier(list, results);
            list->BuildRaytracingAccelerationStructure(between, 0, nullptr);
            barrier(list, built[2]);
            list->Dispatch(4, 1, 1);
        }
        D3D12_RESOURCE_BARRIER to_copy = {};
        to_copy.Transition = {results, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_COPY_SOURCE};
        list->ResourceBarrier(1, &to_copy);
        list->CopyBufferRegion(readback, 0, results, 0, size);
        std::swap(to_copy.Transition.StateBefore, to_copy.Transition.StateAfter);
        list->ResourceBarrier(1, &to_copy);
    };
    trace(builds[2].DestAccelerationStructureData);
    OK(list->Close());

    ID3D12Fence *fence = nullptr;
    OK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    int wrong = 0;
    // Reads the 256 answers back and compares them; `shift` is how far the objects were moved.
    auto check = [&](const char *name, const float shift[3]) -> HRESULT {
        float *data = nullptr;
        if (HRESULT r = readback->Map(0, nullptr, (void **)&data); FAILED(r)) return r;
        int right = 0, hits = 0;
        for (int i = 0; i < 256; i++) {
            float t, u, v;
            int which = 0;  // not checked here
            const bool hit = expected(i, shift, &t, &u, &v, &which);
            const float *r = data + i * 4;
            if (!hit) t = u = v = 0;
            right += r[3] == (hit ? 1.0f : 0.0f) && std::fabs(r[0] - t) < 0.001f &&
                     std::fabs(r[1] - u) < 0.001f && std::fabs(r[2] - v) < 0.001f;
            hits += r[3] == 1.0f;
        }
        readback->Unmap(0, nullptr);
        std::printf("BVH test %s: %d of 256 rays correct (%d hit)\n", name, right, hits);
        wrong += 256 - right;
        return S_OK;
    };
    for (int frame = 0; frame < 2; frame++) {
        const float shift[3] = {0.1f * frame, -0.2f * frame, 0.3f * frame};
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 3; k++) object[i].Transform[k][3] = place[i][k][3] + shift[k];
        ID3D12CommandList *const lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        OK(queue->Signal(fence, frame + 1));
        OK(fence->SetEventOnCompletion(frame + 1, nullptr));  // waits here
        OK(check(frame ? "after moving" : "with 2 objects", shift));
    }

    // Two scenes: the second is the first, moved. It is built last, so finding the first one
    // shows that the address is followed.
    const float none[3] = {0, 0, 0}, moved[3] = {0.1f, -0.2f, 0.3f};
    ID3D12Resource *moved_instances = make_buffer(
        device, D3D12_HEAP_TYPE_UPLOAD, 2 * sizeof(D3D12_RAYTRACING_INSTANCE_DESC), read);
    D3D12_RAYTRACING_INSTANCE_DESC *moved_object = nullptr;
    if (!moved_instances) return fail("could not make the buffers");
    OK(moved_instances->Map(0, nullptr, (void **)&moved_object));
    for (int i = 0; i < 2; i++) {
        for (int k = 0; k < 3; k++) object[i].Transform[k][3] = place[i][k][3];
        moved_object[i] = object[i];
        for (int k = 0; k < 3; k++) moved_object[i].Transform[k][3] += moved[k];
    }
    auto second = builds[2];
    second.Inputs.InstanceDescs = moved_instances->GetGPUVirtualAddress();
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO need = {};
    device->GetRaytracingAccelerationStructurePrebuildInfo(&second.Inputs, &need);
    ID3D12Resource *second_built =
        make_buffer(device, D3D12_HEAP_TYPE_DEFAULT, need.ResultDataMaxSizeInBytes,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ID3D12Resource *second_scratch = make_buffer(
        device, D3D12_HEAP_TYPE_DEFAULT, need.ScratchDataSizeInBytes,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (!second_built || !second_scratch) return fail("could not make the build buffers");
    second.DestAccelerationStructureData = second_built->GetGPUVirtualAddress();
    second.ScratchAccelerationStructureData = second_scratch->GetGPUVirtualAddress();

    for (int which = 0; which < 2; which++) {
        OK(list->Reset(memory, pipeline));  // the GPU is idle: every run was waited for
        if (!which) {
            list->BuildRaytracingAccelerationStructure(&builds[2], 0, nullptr);
            barrier(list, built[2]);
            list->BuildRaytracingAccelerationStructure(&second, 0, nullptr);
            barrier(list, second_built);
        }
        trace((which ? second : builds[2]).DestAccelerationStructureData);
        OK(list->Close());
        ID3D12CommandList *const lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        OK(queue->Signal(fence, which + 3));
        OK(fence->SetEventOnCompletion(which + 3, nullptr));
        OK(check(which ? "of the second scene" : "of the first scene", which ? moved : none));
    }
    ID3D12RootSignature *const direct_root = root;
    ID3D12PipelineState *const direct_pipeline = pipeline;

    // The same two scenes through a descriptor table. The shader is the same; only the way the
    // program hands it the scene differs.
    D3D12_DESCRIPTOR_RANGE range = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
    params[0] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable = {1, &range};
    OK(serialize(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr));
    OK(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                   IID_PPV_ARGS(&root)));
    pipeline_desc.pRootSignature = root;
    OK(device->CreateComputePipelineState(&pipeline_desc, IID_PPV_ARGS(&pipeline)));
    D3D12_DESCRIPTOR_HEAP_DESC heap_desc = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2,
                                            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ID3D12DescriptorHeap *heap = nullptr;
    OK(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)));
    const UINT step = device->GetDescriptorHandleIncrementSize(heap_desc.Type);
    D3D12_CPU_DESCRIPTOR_HANDLE write = heap->GetCPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE first = heap->GetGPUDescriptorHandleForHeapStart();
    for (int which = 0; which < 2; which++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC view = {};
        view.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        view.RaytracingAccelerationStructure.Location =
            (which ? second : builds[2]).DestAccelerationStructureData;
        device->CreateShaderResourceView(nullptr, &view, write);
        write.ptr += step;
    }
    for (int which = 0; which < 2; which++) {
        OK(list->Reset(memory, pipeline));
        list->SetDescriptorHeaps(1, &heap);
        const D3D12_GPU_DESCRIPTOR_HANDLE at = {first.ptr + which * step};
        trace(0, &at);
        OK(list->Close());
        ID3D12CommandList *const lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        OK(queue->Signal(fence, which + 5));
        OK(fence->SetEventOnCompletion(which + 5, nullptr));
        OK(check(which ? "of the second scene, through a table" : "of the first scene, through a table",
                 which ? moved : none));
    }
    // Games build scenes between two searches and expect their settings to still be there.
    // The first scene is rebuilt each time with the objects elsewhere, so old answers fail.
    ID3D12RootSignature *const table_root = root;
    ID3D12PipelineState *const table_pipeline = pipeline;
    auto rebuilt = builds[2];
    rebuilt.Inputs.InstanceDescs = moved_instances->GetGPUVirtualAddress();
    for (int which = 0; which < 2; which++) {
        root = which ? table_root : direct_root;  // trace() uses these two
        pipeline = which ? table_pipeline : direct_pipeline;
        OK(list->Reset(memory, pipeline));
        if (which) list->SetDescriptorHeaps(1, &heap);
        trace(builds[2].DestAccelerationStructureData, which ? &first : nullptr,
              which ? &builds[2] : &rebuilt);
        OK(list->Close());
        ID3D12CommandList *const lists[] = {list};
        queue->ExecuteCommandLists(1, lists);
        OK(queue->Signal(fence, which + 7));
        OK(fence->SetEventOnCompletion(which + 7, nullptr));
        OK(check(which ? "after a build in between, through a table" : "after a build in between",
                 which ? none : moved));
    }
    return wrong == 0 ? 0 : fail("the traced rays are wrong");  // the process ends next
#undef OK
}

int wmain() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep the text if something crashes
    wchar_t exe[MAX_PATH];
    const DWORD length = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (!length || length >= MAX_PATH) return fail("folder path is too long");
    std::wstring folder(exe, length);
    folder.erase(folder.find_last_of(L'\\') + 1);

    HMODULE lib = LoadLibraryW((folder + L"d3d12.dll").c_str());
    if (!lib) return fail("could not load vkd3d-proton d3d12.dll", GetLastError());
    auto create = reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(
        reinterpret_cast<void *>(GetProcAddress(lib, "D3D12CreateDevice")));
    if (!create) return fail("d3d12.dll has no D3D12CreateDevice");

    IDXGIFactory1 *factory = nullptr;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) return fail("no DXGI", hr);

    IDXGIAdapter1 *adapter = nullptr, *current = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &current) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 desc;
        current->GetDesc1(&desc);
        std::printf("Found GPU: %ls\n", desc.Description);
        if (!adapter && (desc.VendorId == 0x10de || GetEnvironmentVariableW(L"GTX16_ANY_GPU", nullptr, 0)))
            adapter = current;  // NVIDIA (any GPU for testing without one)
        else current->Release();
    }
    if (!adapter) return fail("no NVIDIA GPU found");

    ID3D12Device *device = nullptr;
    hr = create(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
    if (FAILED(hr)) return fail("could not create the DirectX 12 device", hr);

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options = {};
    hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options));
    if (FAILED(hr)) return fail("could not read ray tracing level", hr);
    const int tier = static_cast<int>(options.RaytracingTier);
    if (tier)
        std::printf("Ray tracing: DXR %d.%d\n", tier / 10, tier % 10);
    else
        std::printf("Ray tracing: none\n");

    auto serialize = reinterpret_cast<PFN_D3D12_SERIALIZE_ROOT_SIGNATURE>(
        reinterpret_cast<void *>(GetProcAddress(lib, "D3D12SerializeRootSignature")));
    ID3D12Device5 *device5 = nullptr;
    if (tier >= 11 && serialize && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&device5)))) {
        if (run_rays(device5, serialize)) return 1;
        device5->Release();
    } else {
        return fail("no ray query (DXR 1.1) to test with");
    }

    device->Release();
    adapter->Release();
    factory->Release();
    std::printf("RESULT: PASS\n");
    return 0;
}
