# GTX 16 ray tracing layer

**Work in progress. This may never be finished or released.**
There is nothing here that makes a game run yet. No promises and no support.

## Idea

    game -> vkd3d-proton (DX12 to Vulkan) -> this Vulkan layer -> NVIDIA driver

The goal is to emulate `VK_KHR_ray_query` in shader code on GTX 16 cards
(tested hardware target: GTX 1660 Ti 6 GB laptop, Windows).

## Stages

1. A layer that only logs, and a small test program.
2. Check that a DirectX 12 test program loads vkd3d-proton and the layer.
3. Report ray query and always answer "no hit".
4. **(now)** Real BVH and traversal. The program's own triangles are traced, with many placed and moving
   objects. Triangles in graphics card memory are copied out; rays see them from the next submission on.
   Both a Vulkan and a DirectX 12 test trace rays and check the answers.
   Experiment: `GTX16_GPU_BUILD=1` builds the tree on the graphics card, so rays see it at once. It handles
   up to 65536 placed objects and about a million triangles. The test `.bat` files run it too.
   `GTX16_SKIP_DRIVER=1` with it also skips the driver's own build. Only for programs that trace with ray
   queries alone: with ray tracing pipelines it can crash.
5. Use it with a real program.
6. Less memory, more speed.

## Limits

- Experimental. You use it at your own risk. The author takes no responsibility for crashes,
  lost saves, account bans or any other damage.
- Offline use only. **Do not use it while anti-cheat is running.**
  Nothing here bypasses anti-cheat and nothing will.
- Gears of War: E-Day was the first idea, but it uses Easy Anti-Cheat,
  so it is not expected to work.
- Software ray tracing will probably be slow.

## Try a game (experimental)

Expect crashes, a black screen or wrong lighting. Only offline DirectX 12 games
**without anti-cheat** that use ray query (DXR 1.1). The one exception is an
Easy Anti-Cheat game whose maker officially allows offline play without it: the script asks you to
confirm, and closes the game if Easy Anti-Cheat starts. It does not turn anti-cheat off.
BattlEye games are never started.

1. In the `out` folder, double-click **run_game.bat** and pick the game `.exe`.
   For Unreal games pick the one in `Binaries\Win64`, not the small one on top.
2. Close the game, then press Enter in the black window.
3. Send back `logs.zip`.

While the game runs, `d3d12.dll`, `d3d12core.dll` (vkd3d-proton) and `dxgi.dll` (DXVK) are put next to its `.exe`.
They are removed afterwards. If the window was closed early, run it again.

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
5. The logs are saved in the `logs` folder and packed into `logs.zip`.

6. Then double-click **run_dx12_test.bat**. It runs a DirectX 12 program
   through vkd3d-proton 3.2 and our layer. Then send back `logs.zip`
   (it holds the logs of both tests).

Nothing is installed. If your programs run with admin rights, the `.bat` files
add the layer to the registry and remove it again after the test.
 The layer is only active for programs started by the
`.bat` files.
