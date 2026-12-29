// Stage 2: start DirectX 12 through the d3d12.dll next to this program (vkd3d-proton)
// and print which ray tracing level it offers.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <cstdio>
#include <string>

static int fail(const char *why, long code = 0) {
    std::printf("RESULT: FAIL - %s (code 0x%08lx)\n", why, static_cast<unsigned long>(code));
    return 1;
}

int wmain() {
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
        if (!adapter && desc.VendorId == 0x10de) adapter = current;  // NVIDIA
        else current->Release();
    }
    if (!adapter) return fail("no NVIDIA GPU found");

    ID3D12Device *device = nullptr;
    hr = create(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device));
    if (FAILED(hr)) return fail("could not create the DirectX 12 device", hr);

    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options = {};
    hr = device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof(options));
    if (FAILED(hr)) return fail("could not read ray tracing level", hr);
    const int tier = static_cast<int>(options.RaytracingTier);
    if (tier)
        std::printf("Ray tracing: DXR %d.%d\n", tier / 10, tier % 10);
    else
        std::printf("Ray tracing: none\n");

    device->Release();
    adapter->Release();
    factory->Release();
    std::printf("RESULT: PASS\n");
    return 0;
}
