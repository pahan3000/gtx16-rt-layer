# GTX 16 ray tracing layer

**Work in progress. This may never be finished or released.**
There is nothing here that makes a game run yet. No promises and no support.

## Idea

    game -> vkd3d-proton (DX12 to Vulkan) -> this Vulkan layer -> NVIDIA driver

The goal is to emulate `VK_KHR_ray_query` in shader code on GTX 16 cards
(tested hardware target: GTX 1660 Ti 6 GB laptop, Windows).

## Stages

1. **(now)** A layer that only logs, and a small test program.
2. Check that a DirectX 12 demo loads vkd3d-proton and the layer.
3. Report ray query and always answer "no hit".
4. Real BVH and traversal, tested on one triangle.
5. Use it with a real program.
6. Less memory, more speed.

## Limits

- Offline use only. **Do not use it with games that have anti-cheat.**
  Nothing here bypasses anti-cheat and nothing will.
- Gears of War: E-Day was the first idea, but it uses Easy Anti-Cheat,
  so it is not expected to work.
- Software ray tracing will probably be slow.

## Test stage 1 (Windows)

1. On GitHub open **Actions**, click the newest green run, and download
   **gtx16-windows** at the bottom of the page.
2. Unzip it into a new folder.
3. Double-click **run_test.bat**. Do not "Run as administrator"
   (Vulkan then ignores the layer settings).
4. You should see `RESULT: PASS`.
5. Send back `gtx16_test.txt` and `gtx16_layer.log` from the same folder.

Nothing is installed. The layer is only active for programs started by the
`.bat` file.
