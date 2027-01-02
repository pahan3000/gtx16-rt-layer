// The top level structures (scenes) the program built, for the table that NVIDIA's ray tracing
// version of a shader reads (gtx16_scene in src/rt/query.comp).
#pragma once
#include <cstdint>

struct SceneList {
    static const int kSlots = 4;  // as kScenes in the shader
    static const int kWords = (1 + kSlots) * 4;
    uint64_t address[kSlots] = {};
    uint64_t built[kSlots] = {};  // when it was built last
    uint64_t builds = 0;
    uint32_t most = 0;  // objects in the biggest scene so far
    int main = -1;      // searched when a shader does not know which scene it means

    // Remembers a scene that is built now. True: it took a slot that was never used.
    bool add(uint64_t scene, uint32_t objects) {
        int slot = -1;
        for (int k = 0; k < kSlots && slot < 0; k++)
            if (address[k] == scene) slot = k;
        const bool fresh = slot < 0;
        bool unused = false;
        for (int k = 0; k < kSlots && slot < 0; k++)
            if (!address[k]) slot = k, unused = true;
        // All full: the one built longest ago goes, but never the main one.
        for (int k = 0; k < kSlots && fresh && !unused; k++)
            if (k != main && (slot < 0 || built[k] < built[slot])) slot = k;
        address[slot] = scene;
        built[slot] = ++builds;
        // Small extra scenes do not become the main one.
        if (objects && objects >= most / 2) {
            main = slot;
            if (objects > most) most = objects;
        }
        return unused;
    }

    // The mark of the main scene, then (address, mark) for each scene.
    void table(uint32_t (&words)[kWords]) const {
        for (uint32_t &word : words) word = 0;
        words[0] = uint32_t(main + 1);
        for (int k = 0; k < kSlots; k++) {
            if (!address[k]) continue;
            uint32_t *entry = words + 4 * (k + 1);
            entry[0] = uint32_t(address[k]);
            entry[1] = uint32_t(address[k] >> 32);
            entry[2] = uint32_t(k + 1);
        }
    }

    int count() const {
        int n = 0;
        for (const uint64_t a : address) n += a != 0;
        return n;
    }
};
