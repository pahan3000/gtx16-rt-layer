// Checks which scene a shader ends up searching. The choice is a copy of gtx16_scene.
#include "../src/scenes.h"
#include <cstdio>

static uint64_t search(const SceneList &list, uint64_t wanted) {
    uint32_t w[SceneList::kWords];
    list.table(w);
    uint64_t found = 0;
    for (int k = 1; k <= SceneList::kSlots; k++) {
        const uint32_t *e = w + 4 * k;
        const uint64_t a = e[0] | uint64_t(e[1]) << 32;
        if (!a) continue;
        if (a == wanted) return wanted;
        if (e[2] == w[0]) found = a;
    }
    return found;
}

static int bad = 0;
static void check(const char *what, uint64_t got, uint64_t expected) {
    if (got != expected) std::printf("FAIL %s\n", what), bad = 1;
}

int main() {
    const uint64_t a = 0x100000000ull, b = 0x200, c = 0x300, d = 0x400, e = 0x500;
    SceneList list;
    check("nothing built", search(list, a), 0);
    list.add(a, 1000);
    list.add(b, 1000);
    check("first of two", search(list, a), a);
    check("second of two", search(list, b), b);
    check("unknown takes the main one", search(list, 0), b);
    list.add(c, 3);
    check("small scene by address", search(list, c), c);
    check("small scene is not main", search(list, 0), b);
    list.add(d, 2);
    list.add(a, 1000);
    list.add(e, 1);  // full: b is the oldest and a is main
    check("new scene when full", search(list, e), e);
    check("oldest left", search(list, b), a);
    check("main stays", search(list, 0), a);
    std::printf(bad ? "scene list: FAILED\n" : "scene list: ok\n");
    return bad;
}
