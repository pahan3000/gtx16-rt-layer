# GTX 16 ray tracing layer

**Work in progress. This may never be finished or released.**
There is nothing here that makes a game run yet. No promises and no support.

## Idea

    game -> vkd3d-proton (DX12 to Vulkan) -> this Vulkan layer -> NVIDIA driver

The goal is to emulate `VK_KHR_ray_query` in shader code on GTX 16 cards
(tested hardware target: GTX 1660 Ti 6 GB laptop, Windows).

## Stages

1. A layer that only logs, and a small test program.
2. **(now)** Check that a DirectX 12 test program loads vkd3d-proton and the layer.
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

## Build on your own PC (Windows)

Needs Git and the Visual Studio C++ build tools (`build.bat` shows the install
command if they are missing). Double-click **build.bat**. The files to test are
then in the `out` folder. You can use that instead of the GitHub download.

### Build automatically after a patch

Double-click **auto_build_on.bat** once. After that, `git am` in the same folder
runs `build.bat` by itself. To turn it off, delete `.git\hooks\post-applypatch`.

## Test (Windows)

1. On GitHub open **Actions**, click the newest green run, and download
   **gtx16-windows** at the bottom of the page.
2. Unzip it into a new folder.
3. Double-click **run_test.bat**.
4. You should see `RESULT: PASS`.
5. Send back `gtx16_test.txt` and `gtx16_layer.log` from the same folder.

6. Then double-click **run_dx12_test.bat**. It runs a DirectX 12 program
   through vkd3d-proton 3.2 and our layer. Send back `gtx16_dx12test.txt`,
   `gtx16_dx12_layer.log` and `vkd3d.log`.

Nothing is installed. If your programs run with admin rights, the `.bat` files
add the layer to the registry and remove it again after the test.
 The layer is only active for programs started by the
`.bat` files.
