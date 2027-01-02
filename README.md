# GTX 16 ray tracing layer

**Work in progress. This may never be finished or released.**
An early test: expect bugs and crashes. No promises and no support.

## Idea

    game -> vkd3d-proton (DX12 to Vulkan) -> this Vulkan layer -> NVIDIA driver

The goal is to emulate `VK_KHR_ray_query` in shader code on GTX 16 cards
(tested hardware target: GTX 1660 Ti 6 GB laptop, Windows).

## Saved shaders test

Double-click **run_saved_test.bat** in the `out` folder. It runs the small DirectX 12 test twice
and shows whether the second run needed no compiling (`without compiling: yes`). It does not touch the game's saved
file. Then send back `logs.zip`.

## F8 key

In the game, **F8** turns ray tracing off (low beep) and on again (high beep). It is for finding
out whether a picture bug comes from the ray tracing.

## Video memory warning

Two short beeps (once per start) mean the game uses more video memory than Windows allows.

With a VRAM limit set (`GTX16_VRAM_MB`), a game that goes over it is now told a smaller budget
(never below two thirds of it) until it comes back under. A game may still ignore it.
The log shows both numbers: the real Windows budget and what the game was told.

## Stages

1. A layer that only logs, and a small test program.
2. Check that a DirectX 12 test program loads vkd3d-proton and the layer.
3. Report ray query and always answer "no hit".
4. **(now)** Real BVH and traversal. The program's own triangles are traced, with many placed and moving
   objects. The search
   tree is built on the graphics card only (there is no processor version). Both a Vulkan and a DirectX 12 test trace rays and check the answers.
   It handles up to 65536 placed objects and about 1.5 million triangles.
   `GTX16_SKIP_DRIVER=1` also skips the driver's own build. Only for programs that trace with ray
   queries alone: with ray tracing pipelines it can crash.
5. Use it with a real program.
6. Less memory, more speed.

## Current state

- Gears of War: E-Day runs into gameplay on a GTX 1660 Ti 6 GB laptop (about 43 FPS average in one test).
- The first launch is slow while shaders build. Saving them for later launches is not confirmed yet.
- Some ray traced lighting may be missing or look wrong.
- Offline mode only.


While the game runs, `d3d12.dll`, `d3d12core.dll` (vkd3d-proton) and `dxgi.dll` (DXVK) are put next to its `.exe`.
They are removed afterwards. If the window was closed early, run it again.

## Vulkan games

Double-click **run_vulkan.bat** and pick the game's `.exe`. It starts the game with
the layer only: no files are put into the game folder. For DirectX 12 games use
**run_game.bat**.

## Play (easy way)

1. On GitHub open **Releases**, open the newest version, and download the `.zip`.
2. Unzip it into a new folder.
3. Double-click **PLAY.bat**.

It finds the Steam copy of Gears of War: E-Day by itself (or asks once for the game's `.exe`).
If Windows shows "Windows protected your PC", that is because the file came from the internet.
A game with Easy Anti-Cheat asks first: `Y` goes on, `A` also stops asking for that game. Offline mode only.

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
