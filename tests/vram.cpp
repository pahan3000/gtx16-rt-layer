#include "../src/vram.h"
#include <cstdio>

static int bad = 0;
static void check(const char *what, uint64_t got, uint64_t want) {
    if (got == want) return;
    std::printf("FAIL %s: %llu, expected %llu\n", what, (unsigned long long)got, (unsigned long long)want);
    bad = 1;
}

int main() {
    const uint64_t M = 1 << 20;
    VramAsk a;
    check("under the limit", a.told(4608 * M, 5198 * M, 4000 * M, 0), 4608 * M);
    check("Windows gives less", a.told(4608 * M, 4000 * M, 3000 * M, 1), 4000 * M);
    check("500 MB over", a.told(4608 * M, 5198 * M, 5108 * M, 2), 4108 * M);
    check("back under: slowly", a.told(4608 * M, 5198 * M, 4000 * M, 12), 4268 * M);
    check("all given back", a.told(4608 * M, 5198 * M, 4000 * M, 100), 4608 * M);
    check("never below two thirds", a.told(4608 * M, 5198 * M, 9000 * M, 101), 3072 * M);
    if (!bad) std::printf("vram: PASS\n");
    return bad;
}
