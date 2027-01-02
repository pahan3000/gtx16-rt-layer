# Changelog

## Unreleased

- The log shows what fills video memory (`video memory:` lines).
- The log shows the stack size of each ray tracing shader. Fixed: ray tracing scenes were counted as 0.
- The log shows once a second what keeps the PC busy (`load:` lines): processor, free RAM, reading, and
  the game's own shader building.
- The layer now keeps the compiled ray tracing shaders itself (folder `gtx16_shaders`), if the driver supports it.
- Quake II RTX: in the normal mode the layer now steps aside and the game uses its own ray tracing.

## 0.2.0

Early test: expect bugs and crashes. Offline only. It does not bypass anti-cheat.

### New
- **PLAY.bat**: one click to play. It finds the Steam copy of Gears of War: E-Day or asks once for
  the game, hides its window while you play, and closes after you quit.
- Easy Anti-Cheat question: `A` means do not ask again for that game.
- **F8** turns ray tracing off and on while playing.
- **run_vulkan.bat** starts a Vulkan game with the layer only.
- A native Vulkan game's ray shaders can run on the NVIDIA driver's ray tracing.

### Video memory
- The log says when a game uses more video memory than Windows allows.
- The log shows how much RAM + page file the game uses.

### Changes
- Faster search tree (2 triangles per leaf).
- The log shows shader build time, and the boxes and triangles each ray checks.
