// Runs the layer's shader rewriter on a .spv file: rewrite in.spv out.spv miss|trace|raygen
#include "../src/rayquery.h"
#include <cstdio>
#include <cstring>
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    FILE *f = std::fopen(argv[1], "rb");
    if (!f) return 2;
    std::vector<uint32_t> in, out;
    for (uint32_t w; std::fread(&w, 4, 1, f) == 1;) in.push_back(w);
    std::fclose(f);
    const uint64_t scene = std::strcmp(argv[3], "miss") ? 0x123456780ull : 0;
    const bool driver = !std::strcmp(argv[3], "raygen");
    if (!remove_ray_query(in.data(), in.size() * 4, out, scene, {}, driver)) return 3;
    uint32_t size[3];
    if (driver && !make_raygen(out, size)) return 4;
    f = std::fopen(argv[2], "wb");
    if (!f) return 2;
    std::fwrite(out.data(), 4, out.size(), f);
    std::fclose(f);
    return 0;
}
