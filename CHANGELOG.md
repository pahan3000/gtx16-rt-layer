# Changelog

## Unreleased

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
- A VRAM limit (`GTX16_VRAM_MB`). A game over it is asked to use less. A game may ignore this
  (Gears of War: E-Day does).
- Two short beeps when a game uses more video memory than Windows allows.
- The log shows what the game was told and how much RAM + page file it uses.

### Changes
- Faster search tree (2 triangles per leaf).
- The log shows shader build time, and the boxes and triangles each ray checks.
